# -*- coding: utf-8 -*-
r"""export_pt_to_ecbtq4.py - Clean-room exporter from PyTorch `a10-Fast` `.pt` to `ECBTQ4` binary (with SHA-256)
and deterministic PyTorch-vs-Rust forward parity fixture generator (`mini_a10_parity.json`).

Supports:
  1. `--export-fixture tests/fixtures/mini_a10_parity.json`: builds a tiny deterministic `ECBTForCausalLM`
     using the bundled portable forward-only `a10_reference.py` module, verifies PyTorch prefill ==
     PyTorch KV-cached decode, and writes `mini_a10_parity.json` (zero trained weights, zero binaries by default).
  2. `--pt <ckpt.pt> --expected-sha256 <hex64> --out <out.ecbtq4> [--quant q4|f32]`:
     reads the checkpoint ONCE into memory (`raw_bytes = pt_path.read_bytes()`), verifies its SHA-256
     in constant time (`hmac.compare_digest`), and loads exclusively from `io.BytesIO(raw_bytes)` with
     `weights_only=True` (eliminating TOCTOU and arbitrary pickle execution).
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

torch.set_num_threads(2)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
ECBTQ4_MAGIC = b"ECBTQ4\x00\x01"
Q4_BLOCK_SIZE = 32
Q4_BLOCK_BYTES = 18


def resolve_a10_code_dir(cli_code_dir: Path | None = None) -> Path | None:
    """Resolve optional external `a10_code` override directory from CLI flag or environment."""
    if cli_code_dir is not None:
        return cli_code_dir.expanduser().resolve()
    env_dir = os.environ.get("PROMETHEUS_A10_CODE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return None


def load_ecbt_model_classes(code_dir: Path | None = None) -> tuple[Any, Any]:
    """Import `ECBTConfig` and `ECBTForCausalLM` from bundled `a10_reference` (or optional `--code-dir` override)."""
    resolved = resolve_a10_code_dir(code_dir)
    if resolved is not None:
        if str(resolved) not in sys.path:
            sys.path.insert(0, str(resolved))
        from ecbt.config import ECBTConfig
        from ecbt.models.ecbt_model import ECBTForCausalLM
        return ECBTConfig, ECBTForCausalLM

    local_dir = str(Path(__file__).resolve().parent)
    if local_dir not in sys.path:
        sys.path.insert(0, local_dir)
    from a10_reference import ECBTConfig, ECBTForCausalLM
    return ECBTConfig, ECBTForCausalLM


def validate_expected_sha256(expected_sha256: str | None) -> str:
    """Require a valid 64-character lowercase hex SHA-256 digest (fail-closed)."""
    if expected_sha256 is None:
        raise ValueError(
            "Security error (#12): --expected-sha256 is mandatory when loading a .pt checkpoint."
        )
    exp = expected_sha256.strip().lower()
    if not HEX64_RE.fullmatch(exp):
        raise ValueError(
            f"Security error (#12): --expected-sha256 must be a 64-char hex digest, got {expected_sha256!r}."
        )
    return exp


def quantize_q4_0_matrix(weight_2d: np.ndarray) -> bytes:
    """Vectorized symmetric group-32 Q4_0 quantization matching Rust `quant_q4.rs` bit-for-bit."""
    w = np.ascontiguousarray(weight_2d, dtype=np.float32)
    rows, cols = w.shape
    blocks_per_row = (cols + Q4_BLOCK_SIZE - 1) // Q4_BLOCK_SIZE
    pad_cols = blocks_per_row * Q4_BLOCK_SIZE - cols
    if pad_cols > 0:
        w = np.pad(w, ((0, 0), (0, pad_cols)), mode="constant", constant_values=0.0)

    blk = w.reshape(rows, blocks_per_row, Q4_BLOCK_SIZE)
    max_abs = np.max(np.abs(blk), axis=-1)
    scales_f16 = (max_abs / 7.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv_scale = np.where(scales_f32 == 0.0, 0.0, 1.0 / scales_f32)[..., None]

    q = np.clip(np.rint(blk * inv_scale), -7.0, 7.0).astype(np.int16)
    u = (q + 8).astype(np.uint8)
    low = u[..., 0::2] & 0x0F
    high = (u[..., 1::2] & 0x0F) << 4
    packed = (low | high).astype(np.uint8)

    scales_bytes = np.ascontiguousarray(scales_f16, dtype="<f2").view(np.uint8).reshape(rows, blocks_per_row, 2)
    out = np.concatenate([scales_bytes, packed], axis=-1)
    return out.tobytes()


def config_to_ecbtq4_dict(cfg: Any) -> dict[str, Any]:
    return {
        "vocab_size": int(cfg.vocab_size),
        "hidden_size": int(cfg.hidden_size),
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "max_position_embeddings": int(cfg.max_position_embeddings),
        "rms_norm_eps": float(cfg.rms_norm_eps),
        "tie_word_embeddings": bool(cfg.tie_word_embeddings),
        "num_attention_heads": int(cfg.attention.num_attention_heads),
        "q_lora_rank": int(cfg.attention.q_lora_rank),
        "kv_lora_rank": int(cfg.attention.kv_lora_rank),
        "qk_nope_head_dim": int(cfg.attention.qk_nope_head_dim),
        "qk_rope_head_dim": int(cfg.attention.qk_rope_head_dim),
        "v_head_dim": int(cfg.attention.v_head_dim),
        "qk_norm": bool(cfg.attention.qk_norm),
        "n_routed_experts": int(cfg.moe.n_routed_experts),
        "num_experts_per_tok": int(cfg.moe.num_experts_per_tok),
        "moe_intermediate_size": int(cfg.moe.moe_intermediate_size),
        "routed_expert_hidden_size": (
            int(cfg.moe.routed_expert_hidden_size) if cfg.moe.routed_expert_hidden_size is not None else None
        ),
        "latent_moe_use_norm": bool(cfg.moe.latent_moe_use_norm),
        "norm_topk_prob": bool(cfg.moe.norm_topk_prob),
        "routed_scaling_factor": float(cfg.moe.routed_scaling_factor),
        "rope_theta": float(cfg.rope.rope_theta),
        "rope_type": str(cfg.rope.rope_type),
        "rope_factor": float(cfg.rope.factor),
        "rope_orig_max_pos": int(cfg.rope.original_max_position_embeddings),
        "rope_beta_fast": float(cfg.rope.beta_fast),
        "rope_beta_slow": float(cfg.rope.beta_slow),
        "rope_mscale": float(cfg.rope.mscale),
        "rope_mscale_all_dim": float(cfg.rope.mscale_all_dim),
    }


def required_tensor_names(cfg: Any) -> list[tuple[str, bool]]:
    """Return ordered list of `(tensor_name, quantize_if_q4)` for `a10-Fast`."""
    specs: list[tuple[str, bool]] = [("model.embed_tokens.weight", True)]
    if not cfg.tie_word_embeddings:
        specs.append(("lm_head.weight", True))
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        specs.extend([
            (f"{p}.attn_norm.weight", False),
            (f"{p}.attention.q_a_proj.weight", True),
            (f"{p}.attention.q_a_layernorm.weight", False),
            (f"{p}.attention.q_b_proj.weight", True),
            (f"{p}.attention.kv_a_proj_with_mqa.weight", True),
            (f"{p}.attention.kv_a_layernorm.weight", False),
            (f"{p}.attention.kv_b_proj.weight", True),
            (f"{p}.attention.o_proj.weight", True),
            (f"{p}.attention.g_proj.weight", True),
            (f"{p}.attention.g_norm.weight", False),
            (f"{p}.block_residual.gates.0", False),
            (f"{p}.block_residual.gates.1", False),
            (f"{p}.block_residual.gates.2", False),
            (f"{p}.moe_norm.weight", False),
            (f"{p}.moe.router.weight", False),
        ])
        for e in range(cfg.moe.n_routed_experts):
            specs.extend([
                (f"{p}.moe.experts.{e}.gate_proj.weight", True),
                (f"{p}.moe.experts.{e}.up_proj.weight", True),
                (f"{p}.moe.experts.{e}.down_proj.weight", True),
            ])
        if cfg.moe.routed_expert_hidden_size is not None:
            specs.append((f"{p}.moe.routed_expert_down_proj.weight", True))
            specs.append((f"{p}.moe.routed_expert_up_proj.weight", True))
            if cfg.moe.latent_moe_use_norm:
                specs.append((f"{p}.moe.routed_expert_norm.weight", False))
    specs.append(("model.norm.weight", False))
    return specs


def write_ecbtq4(state_dict: dict[str, torch.Tensor], cfg: Any, out_path: Path, quant: str = "q4") -> dict[str, Any]:
    t0 = time.perf_counter()
    use_q4 = quant.lower() == "q4"
    payload = bytearray()
    tensor_metas: list[dict[str, Any]] = []
    total_params = 0

    for name, allow_q4 in required_tensor_names(cfg):
        if name not in state_dict:
            raise KeyError(f"Missing required tensor '{name}' in checkpoint state_dict")
        rem = len(payload) % 32
        if rem:
            payload.extend(b"\x00" * (32 - rem))
        offset = len(payload)

        arr = state_dict[name].detach().to("cpu", dtype=torch.float32).numpy()
        total_params += int(arr.size)

        if use_q4 and allow_q4 and arr.ndim == 2:
            raw = quantize_q4_0_matrix(arr)
            dtype_str = "Q4_0"
        else:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            dtype_str = "F32"

        payload.extend(raw)
        tensor_metas.append({
            "name": name,
            "dtype": dtype_str,
            "shape": [int(d) for d in arr.shape],
            "offset": offset,
            "nbytes": len(raw),
        })

    header_obj = {
        "format": "ECBTQ4",
        "version": 1,
        "config": config_to_ecbtq4_dict(cfg),
        "tensors": tensor_metas,
    }
    header_json = json.dumps(header_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    flags = (1 if use_q4 else 0) | (2 if cfg.tie_word_embeddings else 0)

    h = hashlib.sha256()
    h.update(header_json)
    h.update(payload)
    digest = h.digest()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(ECBTQ4_MAGIC)
        f.write(struct.pack("<IQIQ", len(header_json), len(payload), flags, 0))
        f.write(digest)
        f.write(header_json)
        f.write(payload)

    elapsed_s = round(time.perf_counter() - t0, 3)
    size_mb = round(out_path.stat().st_size / (1024 * 1024), 3)
    fp32_mb = round((total_params * 4) / (1024 * 1024), 3)
    return {
        "out_path": str(out_path),
        "quant": quant,
        "tensors": len(tensor_metas),
        "total_params": total_params,
        "size_mb": size_mb,
        "fp32_equiv_mb": fp32_mb,
        "compression_vs_fp32_x": round(fp32_mb / max(size_mb, 1e-6), 2),
        "sha256": digest.hex(),
        "elapsed_s": elapsed_s,
    }


def make_mini_a10_config(code_dir: Path | None = None) -> Any:
    ecbt_config_cls, _ = load_ecbt_model_classes(code_dir)
    cfg = ecbt_config_cls.student_a10_dense()
    cfg.vocab_size = 64
    cfg.hidden_size = 64
    cfg.intermediate_size = 96
    cfg.num_hidden_layers = 2
    cfg.max_position_embeddings = 128
    cfg.attention.num_attention_heads = 4
    cfg.attention.q_lora_rank = 32
    cfg.attention.kv_lora_rank = 16
    cfg.attention.qk_nope_head_dim = 8
    cfg.attention.qk_rope_head_dim = 8
    cfg.attention.v_head_dim = 8
    cfg.moe.moe_intermediate_size = 96
    cfg.moe.routed_expert_hidden_size = 32
    cfg.moe.latent_moe_use_norm = True
    cfg.block.full_attention_layers_per_group = 2
    cfg.block.linear_attention_layers_per_group = 0
    cfg.block.recurrent_attention_layers_per_group = 0
    return cfg


def _f32_json_list(t: torch.Tensor) -> list[float]:
    """Serialize float32 tensor with exact 9-sig-digit round-trip representation (compact JSON, zero f32 loss)."""
    return [float(f"{v:.9g}") for v in t.detach().to("cpu", dtype=torch.float32).reshape(-1).tolist()]


def export_parity_fixture(
    out_json: Path,
    code_dir: Path | None = None,
    emit_binaries: bool = False,
) -> dict[str, Any]:
    torch.manual_seed(20261125)
    _, ecbt_causal_lm_cls = load_ecbt_model_classes(code_dir)
    cfg = make_mini_a10_config(code_dir=code_dir)
    model = ecbt_causal_lm_cls(cfg).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            for g in layer.block_residual.gates:
                g.normal_(mean=0.0, std=0.4)

    ids = [1, 7, 13, 42, 5]
    inp = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        hidden = model.model(inp, use_cache=False)
        logits = model.lm_head(hidden)
        h_pref, pkv = model.model(inp[:, :-1], use_cache=True)
        h_step, _ = model.model(inp[:, -1:], past_key_values=pkv, use_cache=True)
        pt_kv_diff = float((h_step[:, 0] - hidden[:, -1]).abs().max().item())
        assert pt_kv_diff < 1e-5, f"PyTorch internal KV cache mismatch: {pt_kv_diff}"

    sd = model.state_dict()
    weights_flat: dict[str, list[float]] = {}
    for name, _ in required_tensor_names(cfg):
        weights_flat[name] = _f32_json_list(sd[name])

    fixture = {
        "schema": "ecbt.mini_a10_parity_fixture/1.0.0",
        "synthetic_untrained_fixture": True,
        "seed": 20261125,
        "pytorch_kv_internal_diff": pt_kv_diff,
        "config": config_to_ecbtq4_dict(cfg),
        "input_ids": ids,
        "expected_hidden": _f32_json_list(hidden.squeeze(0)),
        "expected_logits": _f32_json_list(logits.squeeze(0)),
        "weights": weights_flat,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_bytes = (json.dumps(fixture, separators=(",", ":")) + "\n").encode("utf-8")
    out_json.write_bytes(out_bytes)

    summary: dict[str, Any] = {
        "fixture_path": str(out_json),
        "fixture_bytes": len(out_bytes),
        "fixture_sha256": hashlib.sha256(out_bytes).hexdigest(),
        "pytorch_kv_internal_diff": pt_kv_diff,
    }
    if emit_binaries:
        summary["mini_a10_f32"] = write_ecbtq4(sd, cfg, out_json.parent / "mini_a10_f32.ecbtq4", quant="f32")
        summary["mini_a10_q4"] = write_ecbtq4(sd, cfg, out_json.parent / "mini_a10_q4.ecbtq4", quant="q4")
    print(json.dumps(summary, indent=2))
    return summary


def export_pt_checkpoint(
    pt_path: Path,
    out_path: Path,
    quant: str,
    code_dir: Path | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    exp = validate_expected_sha256(expected_sha256)
    if not pt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {pt_path}")

    # Security invariant (#12): single atomic memory read + constant-time SHA-256 verification
    # BEFORE deserializing from io.BytesIO with weights_only=True (zero TOCTOU, zero pickle execution).
    raw_bytes = pt_path.read_bytes()
    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if not hmac.compare_digest(source_sha256, exp):
        raise ValueError(
            f"SHA-256 verification failed before torch.load: expected={exp}, actual={source_sha256}"
        )

    ck = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
    if not isinstance(ck, dict):
        raise ValueError(f"Unsupported checkpoint container type: {type(ck)}")
    sd = ck.get("model_state_dict") or ck.get("model") or ck.get("state_dict") or ck

    ecbt_config_cls, _ = load_ecbt_model_classes(code_dir)
    ck_cfg = ck.get("config")
    if isinstance(ck_cfg, dict) and hasattr(ecbt_config_cls, "from_ecbtq4_dict"):
        cfg = ecbt_config_cls.from_ecbtq4_dict(ck_cfg)
    else:
        cfg = ecbt_config_cls.student_a10_dense()

    meta = write_ecbtq4(sd, cfg, out_path, quant=quant)
    meta["source_pt_sha256"] = source_sha256
    meta["weights_only_enforced"] = True
    meta["toctou_free_bytesio"] = True
    print(json.dumps(meta, indent=2))
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Export ECBT a10-Fast PyTorch checkpoint or synthetic parity fixture to ECBTQ4"
    )
    ap.add_argument(
        "--code-dir",
        type=Path,
        help="Optional override directory containing external `ecbt` model package (default: bundled a10_reference.py)",
    )
    ap.add_argument(
        "--export-fixture",
        type=Path,
        help="Write synthetic deterministic mini_a10_parity.json fixture (zero trained weights)",
    )
    ap.add_argument(
        "--emit-binaries",
        action="store_true",
        help="When used with --export-fixture, also write mini_a10_{f32,q4}.ecbtq4 beside the JSON",
    )
    ap.add_argument("--pt", type=Path, help="Input a10-Fast .pt checkpoint path")
    ap.add_argument(
        "--expected-sha256",
        type=str,
        help="Mandatory 64-char hex SHA-256 digest verified in constant time before torch.load (required with --pt)",
    )
    ap.add_argument("--out", type=Path, help="Output .ecbtq4 path")
    ap.add_argument("--quant", choices=["q4", "f32"], default="q4", help="Quantization mode (default: q4)")
    args = ap.parse_args()

    try:
        if args.export_fixture:
            export_parity_fixture(args.export_fixture, code_dir=args.code_dir, emit_binaries=args.emit_binaries)
            return 0
        if args.pt:
            if not args.out:
                ap.error("--out is required when --pt is specified")
            export_pt_checkpoint(
                args.pt,
                args.out,
                args.quant,
                code_dir=args.code_dir,
                expected_sha256=args.expected_sha256,
            )
            return 0
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
