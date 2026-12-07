# -*- coding: utf-8 -*-
"""Deteccao honesta de hardware AMP, contadores reais de I/O do SO e classificacao de disco.

Resolve tres armadilhas reais de benchmark em GPUs consumidoras/nuvem e armazenamento:
  1. **GTX 16xx (TU116/TU117 — 1630/1650/1660)**: reporta Compute Capability 7.5 no CUDA,
     MAS nao possui Tensor Cores -> `torch.float16` roda ~4,3x MAIS LENTO que `float32`!
     `optimal_amp_dtype` protege automaticamente contra essa regressao.
  2. **Leitura `mmap` em cache de pagina vs disco real**: `read_process_io_read_bytes()`
     consulta `GetProcessIoCounters` (Windows) ou `/proc/self/io` (Linux) para relatar
     com honestidade quantos bytes reais o processo leu do subsistema de I/O.
  3. **NVMe vs HDD/USB/FUSE**: `classify_storage_path()` avisa explicitamente quando
     um arquivo `mmap` reside em HDD externo/NAS/removivel ou montagem
     FUSE remota em vez de SSD/NVMe local.
"""
from __future__ import annotations

import ctypes
import os
import re
import sys
from pathlib import Path

import torch

# Turing TU116/TU117 sem Tensor Cores (reporta CC 7.5, mas fp16 emulado e muito mais lento)
_NO_TENSOR_CORE_TURING_RE = re.compile(
    r"(?:\bgtx\s*16(?:30|50|60)\b|\b16(?:30|50|60)\b|\btu11[67]\b)",
    re.IGNORECASE,
)

# Arquiteturas CC >= 8.0 (Ampere, Ada Lovelace, Hopper, Blackwell) com bf16 nativo
_BF16_GPU_RE = re.compile(
    r"\b(?:"
    r"a100|a800|a40|a30|a16|a10g?|a6000|a5500|a5000|a4500|a4000|a2000|"
    r"rtx\s*[345]\d{3}|rtx\s*pro\s*\d+|"
    r"l40s?|l4|h100|h200|h800|b100|b200|gb200|gh200|"
    r"ampere|ada|hopper|blackwell"
    r")\b",
    re.IGNORECASE,
)

# Arquiteturas CC 7.0-7.5 com Tensor Cores fp16 (Volta / Turing com Tensor Cores)
_FP16_TC_GPU_RE = re.compile(
    r"\b(?:"
    r"tesla\s*t4|t4|rtx\s*20\d{2}|titan\s*rtx|quadro\s*rtx\s*[34568]000|"
    r"v100|tesla\s*v100|volta|turing"
    r")\b",
    re.IGNORECASE,
)


def optimal_amp_dtype(
    device: torch.device | str,
    gpu_name_override: str | None = None,
    capability_override: tuple[int, int] | None = None,
) -> tuple[torch.dtype, bool]:
    """Escolhe `(dtype, amp_enabled)` seguro e otimo para o dispositivo atual.

    Regras:
      - CPU (ou CUDA indisponivel sem override): `(torch.float32, False)`
      - GTX 1630 / 1650 / 1660 (Turing TU116/TU117 sem Tensor Cores): `(torch.float32, False)`
      - CC >= 8.0 (Ampere / Ada / Hopper / Blackwell): `(torch.bfloat16, True)`
      - T4 / RTX 20xx / V100 (CC 7.0-7.5 com Tensor Cores): `(torch.float16, True)`
      - GPUs antigas (CC < 7.0 sem Tensor Cores): `(torch.float32, False)`
    """
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type != "cuda":
        return torch.float32, False

    if gpu_name_override is not None:
        name = str(gpu_name_override)
        # Primeiro checa explicitamente Turing TU116/TU117 sem Tensor Cores
        if _NO_TENSOR_CORE_TURING_RE.search(name):
            return torch.float32, False
        if capability_override is not None:
            major, minor = int(capability_override[0]), int(capability_override[1])
            if major >= 8:
                return torch.bfloat16, True
            if (major, minor) >= (7, 0):
                return torch.float16, True
            return torch.float32, False
        if _BF16_GPU_RE.search(name):
            return torch.bfloat16, True
        if _FP16_TC_GPU_RE.search(name):
            return torch.float16, True
        return torch.float32, False

    if capability_override is not None:
        major, minor = int(capability_override[0]), int(capability_override[1])
        if major >= 8:
            return torch.bfloat16, True
        if (major, minor) >= (7, 0):
            return torch.float16, True
        return torch.float32, False

    if not torch.cuda.is_available():
        return torch.float32, False

    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    name = torch.cuda.get_device_name(idx)
    if _NO_TENSOR_CORE_TURING_RE.search(name):
        return torch.float32, False

    major, minor = torch.cuda.get_device_capability(idx)
    if major >= 8:
        return torch.bfloat16, True
    if (major, minor) >= (7, 0):
        return torch.float16, True
    return torch.float32, False


class _WinIoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


def read_process_io_read_bytes() -> int:
    """Retorna bytes lidos pelo processo segundo o SO (ou `-1` se indisponivel).

    - Windows: `GetProcessIoCounters` (`ReadTransferCount`) via `ctypes.windll.kernel32`
    - Linux: campo `read_bytes` em `/proc/self/io`
    - Outros sistemas ou erro de permissao: `-1`
    """
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.windll.kernel32
            get_proc = kernel32.GetCurrentProcess
            get_proc.restype = ctypes.c_void_p
            get_io = kernel32.GetProcessIoCounters
            get_io.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WinIoCounters)]
            get_io.restype = ctypes.c_int

            counters = _WinIoCounters()
            ok = get_io(get_proc(), ctypes.byref(counters))
            if ok:
                return int(counters.ReadTransferCount)
        except Exception:
            return -1
        return -1

    proc_io = Path("/proc/self/io")
    if proc_io.is_file():
        try:
            for line in proc_io.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("read_bytes:"):
                    return int(line.split(":", 1)[1].strip())
        except Exception:
            return -1
    return -1


def _win_drive_type(drive_root: str) -> int:
    """Consulta `GetDriveTypeW` no Windows (2=removable, 3=fixed, 4=remote, 6=ramdisk)."""
    if sys.platform != "win32":
        return 0
    try:
        kernel32 = ctypes.windll.kernel32
        get_dt = kernel32.GetDriveTypeW
        get_dt.argtypes = [ctypes.c_wchar_p]
        get_dt.restype = ctypes.c_uint
        return int(get_dt(drive_root))
    except Exception:
        return 0


def classify_storage_path(path: str | Path) -> dict:
    """Classifica honestamente o tipo de armazenamento do caminho (NVMe/SSD vs HDD/USB/FUSE).

    No Windows, identifica drives removiveis/remotos/nao verificados vs drive de sistema/RAMDisk
    (com override opcional via `PROMETHEUS_SLOW_DRIVES`, ex.: "D:,Z:").
    No Linux/POSIX, distingue montagens FUSE remotas de SSD/tmpfs local.
    """
    raw_str = str(path)
    p = Path(path)
    try:
        resolved = p.resolve()
    except Exception:
        resolved = p
    res_str = str(resolved)

    # Detecta letra de drive Windows mesmo ao avaliar caminhos Windows sinteticos em testes cross-platform
    win_drive_match = re.match(r"^([A-Za-z]:)", raw_str) or re.match(r"^([A-Za-z]:)", res_str)
    if sys.platform == "win32" or win_drive_match is not None:
        drive = (win_drive_match.group(1) if win_drive_match else resolved.drive).upper()
        drive_root = f"{drive}\\" if drive else ""
        dt_code = _win_drive_type(drive_root) if (sys.platform == "win32" and drive_root) else 0
        dt_labels = {
            0: "unknown",
            1: "no_root_dir",
            2: "removable",
            3: "fixed",
            4: "remote",
            5: "cdrom",
            6: "ramdisk",
        }
        dt_label = dt_labels.get(dt_code, "unknown")

        slow_drives_env = os.environ.get("PROMETHEUS_SLOW_DRIVES", "")
        configured_slow = {
            item.strip().upper().rstrip("\\/")
            for item in slow_drives_env.split(",")
            if item.strip()
        }
        if drive and drive in configured_slow:
            return {
                "path": res_str,
                "platform": sys.platform,
                "mount_or_drive": drive,
                "os_drive_type": dt_label,
                "storage_tier": "configured_slow_hdd",
                "is_nvme_or_ssd_likely": False,
                "warning": (
                    f"Caminho em {drive} marcado como armazenamento lento/NAS em PROMETHEUS_SLOW_DRIVES: "
                    "use SSD/NVMe local para medicoes reais de mmap VCM."
                ),
            }
        if dt_code in (2, 4, 5):
            return {
                "path": res_str,
                "platform": sys.platform,
                "mount_or_drive": drive,
                "os_drive_type": dt_label,
                "storage_tier": f"slow_{dt_label}",
                "is_nvme_or_ssd_likely": False,
                "warning": (
                    f"Drive {drive} reportado como '{dt_label}' pelo Windows (nao-NVMe); "
                    "resultados de latencia mmap podem refletir gargalo de barramento/HDD."
                ),
            }
        if drive == "C:" or dt_code == 6:
            return {
                "path": res_str,
                "platform": sys.platform,
                "mount_or_drive": drive,
                "os_drive_type": dt_label,
                "storage_tier": "ramdisk" if dt_code == 6 else "local_nvme",
                "is_nvme_or_ssd_likely": True,
                "warning": None,
            }
        return {
            "path": res_str,
            "platform": sys.platform,
            "mount_or_drive": drive or "unknown",
            "os_drive_type": dt_label,
            "storage_tier": "fixed_unverified",
            "is_nvme_or_ssd_likely": False,
            "warning": f"Drive {drive or 'desconhecido'} nao verificado como NVMe; confirme midia fisica.",
        }

    # Linux / POSIX (servidores locais, containers e instancias NVMe)
    posix_str = res_str.replace("\\", "/")
    if posix_str.startswith("/content/drive"):
        return {
            "path": res_str,
            "platform": sys.platform,
            "mount_or_drive": "/content/drive",
            "os_drive_type": "fuse_remote",
            "storage_tier": "remote_fuse",
            "is_nvme_or_ssd_likely": False,
            "warning": (
                "Caminho em montagem FUSE remota: copie o arquivo .bin "
                "para armazenamento SSD/NVMe local antes de medir mmap."
            ),
        }
    if posix_str.startswith("/content") or posix_str.startswith("/dev/shm") or posix_str.startswith("/tmp"):
        mount = "/dev/shm" if posix_str.startswith("/dev/shm") else ("/content" if posix_str.startswith("/content") else "/tmp")
        return {
            "path": res_str,
            "platform": sys.platform,
            "mount_or_drive": mount,
            "os_drive_type": "local_ssd_or_tmpfs",
            "storage_tier": "local_ssd",
            "is_nvme_or_ssd_likely": True,
            "warning": None,
        }

    return {
        "path": res_str,
        "platform": sys.platform,
        "mount_or_drive": os.path.splitdrive(res_str)[0] or "/",
        "os_drive_type": "posix_fs",
        "storage_tier": "posix_unverified",
        "is_nvme_or_ssd_likely": True,
        "warning": "Verifique se a montagem Linux e NVMe/SSD local (rotational=0) antes de citar latencia de disco.",
    }
