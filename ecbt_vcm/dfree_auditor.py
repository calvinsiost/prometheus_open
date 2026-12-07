# -*- coding: utf-8 -*-
r"""Auditor Estrutural de Nao-Interferencia `DFree(D)` para o `VCM-M0` (`pequalnp.com/papers/note-1`).

Derivado de `Lemma 3.1 (Support / Cnt)` e `DFree(D)` de `pequalnp.com/papers/note-1` (24/11/2026):
Substitui metricas literais fixas (`collateral_damage = 0.0` hardcoded) por um certificado
estrutural verificavel em runtime (< 2 ms em CPU) provando que:
1. Em inferencia (`certify_vcm_dfree_inference` e `certify_multi_partition_dfree`): nenhuma fatia
   da tabela VCM, mascara `slot_active`, filtro `Bloom-Gate`, `partition_adapters` ou modulo
   auxiliar anexado (ex.: `p3_revocable_head`) pertencente as particoes revogadas `D` contem
   pesos nao-nulos alcancaveis na saida -> `support(logits) intersection D = empty` (`DFree(D)`),
   E todas as particoes retidas fora de `D` preservam digest SHA-256 bit-identico (`drift == 0.0`).
2. Em modo congelado (`certify_stage2_grad_dfree`): o tronco esta 100% congelado, o hook de
   mascara `_plugin_grad_hook` esta ativo e nenhum grupo de parametros congelados ou da tabela
   compartilhada possui `weight_decay != 0.0`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import time
from typing import Any, Iterable, Literal

import torch
import torch.nn as nn


@dataclass(frozen=True)
class DFreeCertificate:
    mode: Literal["inference_isolation", "stage2_grad_isolation"]
    verified: bool
    forbidden_tags: tuple[str, ...]
    output_support: tuple[str, ...]
    violated_wires: tuple[str, ...]
    max_forbidden_abs: float
    slices_disjoint: bool
    checked_at_utc: str
    elapsed_ms: float
    cert_sha256: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cert_sha16"] = self.cert_sha256[:16]
        return d


def _digest_payload(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _check_slices_disjoint(router: Any) -> tuple[bool, list[str]]:
    spans: list[tuple[int, int, int]] = []
    for pid in sorted(router.specs.keys()):
        sl = router.partition_slice(pid)
        spans.append((int(sl.start), int(sl.stop), int(pid)))
    spans.sort()
    violations: list[str] = []
    for i in range(1, len(spans)):
        prev_s, prev_e, prev_p = spans[i - 1]
        cur_s, cur_e, cur_p = spans[i]
        if cur_s < prev_e:
            violations.append(f"slice_overlap:P{prev_p}[{prev_s}:{prev_e}]_vs_P{cur_p}[{cur_s}:{cur_e}]")
    return len(violations) == 0, violations


@torch.no_grad()
def compute_partition_digest(model: nn.Module, partition_id: int) -> str:
    """Hash SHA-256 exato dos bytes da fatia `partition_id` (tabela + slot_active + bloom) para provar 0 colateral."""
    vcm = getattr(model, "vcm", None)
    if vcm is None:
        return ""
    sl = vcm.router.partition_slice(int(partition_id))
    h = hashlib.sha256()
    h.update(vcm.table.weight[sl].detach().to("cpu", dtype=torch.float32).contiguous().numpy().tobytes())
    h.update(vcm.slot_active[sl].detach().to("cpu").contiguous().numpy().tobytes())
    if hasattr(vcm.router, "bloom") and int(partition_id) in getattr(vcm.router.bloom, "_bits", {}):
        h.update(bytes(vcm.router.bloom._bits[int(partition_id)]))
    return h.hexdigest()


@torch.no_grad()
def snapshot_all_partition_digests(model: nn.Module) -> dict[int, str]:
    """Tira snapshot SHA-256 de TODAS as particoes existentes no roteador VCM (sem assumir 0..3)."""
    vcm = getattr(model, "vcm", None)
    if vcm is None:
        return {}
    return {int(pid): compute_partition_digest(model, int(pid)) for pid in sorted(vcm.router.specs.keys())}


@torch.no_grad()
def certify_vcm_dfree_inference(
    model: nn.Module,
    forbidden_partitions: Iterable[int] = (3,),
    query_partition: int = 0,
    p0_ref_digest: str | None = None,
    retained_digests_before: dict[int, str] | None = None,
    retained_digests_after: dict[int, str] | None = None,
) -> DFreeCertificate:
    """Certifica estruturalmente `support(out) intersection D = empty` e 0.0 drift nas particoes retidas."""
    t0 = time.perf_counter()
    forb = sorted({int(p) for p in forbidden_partitions})
    forb_set_int = set(forb)
    forbidden_tags = tuple(f"P{p}" for p in forb)
    violations: list[str] = []
    support: set[str] = {"backbone"}
    max_forb_abs = 0.0

    vcm = getattr(model, "vcm", None)
    if vcm is None:
        violations.append("missing_vcm_module")
        slices_ok = False
    else:
        slices_ok, slice_viols = _check_slices_disjoint(vcm.router)
        violations.extend(slice_viols)
        support.add(f"P{int(query_partition)}")

        for pid in forb:
            if pid not in vcm.router.specs:
                continue
            sl = vcm.router.partition_slice(pid)
            # 1) Bloom-Gate revogado
            if hasattr(vcm.router, "bloom") and not vcm.router.bloom.is_revoked(pid):
                violations.append(f"bloom_not_revoked:P{pid}")
                support.add(f"P{pid}")
            # 2) Mascara slot_active zerada na fatia
            sa_max = float(vcm.slot_active[sl].detach().abs().max().item()) if vcm.slot_active[sl].numel() else 0.0
            if sa_max > 0.0:
                max_forb_abs = max(max_forb_abs, sa_max)
                violations.append(f"slot_active_nonzero:P{pid}:max={sa_max:.3e}")
                support.add(f"P{pid}")
            # 3) Tabela de pesos VCM zerada na fatia
            tw_max = float(vcm.table.weight[sl].detach().abs().max().item()) if vcm.table.weight[sl].numel() else 0.0
            if tw_max > 0.0:
                max_forb_abs = max(max_forb_abs, tw_max)
                violations.append(f"vcm_table_nonzero:P{pid}:max={tw_max:.3e}")
                support.add(f"P{pid}")
            # 4) Adaptador revogavel interno da particao (se existir em ChorusVCMMemory)
            padapters = getattr(vcm, "partition_adapters", None)
            if isinstance(padapters, nn.ModuleDict) and str(pid) in padapters:
                for pname, param in padapters[str(pid)].named_parameters():
                    pm = float(param.detach().abs().max().item()) if param.numel() else 0.0
                    if pm > 0.0:
                        max_forb_abs = max(max_forb_abs, pm)
                        violations.append(f"vcm_partition_adapter_nonzero:P{pid}.{pname}:max={pm:.3e}")
                        support.add(f"P{pid}")

        # 5) Varredura de TODOS os submodulos anexados ao modelo com nome de particao revogada (ex.: p3_revocable_head)
        for attr_name, submod in model.named_children():
            low = attr_name.lower()
            for pid in forb:
                if f"p{pid}_" in low or low.endswith(f"_p{pid}") or low == f"p{pid}":
                    for pname, param in submod.named_parameters():
                        pm = float(param.detach().abs().max().item()) if param.numel() else 0.0
                        if pm > 0.0:
                            max_forb_abs = max(max_forb_abs, pm)
                            violations.append(f"attached_module_nonzero:{attr_name}.{pname}:max={pm:.3e}")
                            support.add(f"P{pid}")

        # 6) Verificacao de integridade bit-exata de TODAS as particoes retidas fora de D
        checked_retained_pids: set[int] = set()
        if retained_digests_after is not None and retained_digests_before is None:
            violations.append("retained_digests_before_missing_when_after_provided")
        elif retained_digests_before is not None:
            router_retained = {int(pid) for pid in vcm.router.specs.keys() if int(pid) not in forb_set_int}
            before_retained = {int(pid) for pid in retained_digests_before.keys() if int(pid) not in forb_set_int}
            all_retained = sorted(router_retained | before_retained)
            for pid in all_retained:
                checked_retained_pids.add(pid)
                if pid not in retained_digests_before:
                    violations.append(f"missing_retained_digest_before:P{pid}")
                    continue
                if pid not in vcm.router.specs:
                    violations.append(f"unknown_retained_partition:P{pid}")
                    continue
                ref_before = retained_digests_before[pid]
                cur_live = compute_partition_digest(model, pid)
                if cur_live != ref_before:
                    violations.append(f"retained_collateral_digest_mismatch:P{pid}:{cur_live[:12]}!={ref_before[:12]}")
                if retained_digests_after is not None:
                    if pid not in retained_digests_after:
                        violations.append(f"missing_retained_digest_after:P{pid}")
                    else:
                        ref_after = retained_digests_after[pid]
                        if ref_after != cur_live:
                            violations.append(
                                f"retained_after_mismatch_live:P{pid}:{ref_after[:12]}!={cur_live[:12]}"
                            )
                        if ref_after != ref_before:
                            violations.append(
                                f"retained_before_vs_after_mismatch:P{pid}:{ref_after[:12]}!={ref_before[:12]}"
                            )

        # Retrocompatibilidade com parametro legado `p0_ref_digest` quando `retained_digests_before` nao inclui P0
        if p0_ref_digest is not None and 0 in vcm.router.specs and 0 not in checked_retained_pids and 0 not in forb_set_int:
            cur_p0 = compute_partition_digest(model, 0)
            if cur_p0 != p0_ref_digest:
                violations.append(f"p0_collateral_digest_mismatch:{cur_p0[:12]}!={p0_ref_digest[:12]}")

    forb_set = set(forbidden_tags)
    verified = (len(violations) == 0) and slices_ok and support.isdisjoint(forb_set)
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ms = round((time.perf_counter() - t0) * 1000.0, 3)

    body = {
        "mode": "inference_isolation",
        "verified": verified,
        "forbidden_tags": list(forbidden_tags),
        "output_support": sorted(support),
        "violated_wires": violations,
        "max_forbidden_abs": max_forb_abs,
        "slices_disjoint": slices_ok,
        "checked_at_utc": ts,
    }
    return DFreeCertificate(
        mode="inference_isolation",
        verified=verified,
        forbidden_tags=forbidden_tags,
        output_support=tuple(sorted(support)),
        violated_wires=tuple(violations),
        max_forbidden_abs=max_forb_abs,
        slices_disjoint=slices_ok,
        checked_at_utc=ts,
        elapsed_ms=ms,
        cert_sha256=_digest_payload(body),
    )


@torch.no_grad()
def certify_multi_partition_dfree(
    model: nn.Module,
    forbidden_partitions: Iterable[int],
    preserved_digests_before: dict[int, str] | None = None,
    query_partition: int = 0,
    retained_digests_before: dict[int, str] | None = None,
    retained_digests_after: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Certificacao DFree(D) para qualquer conjunto D com prova bit-exata de TODAS as particoes retidas.

    Aceita `retained_digests_before` / `retained_digests_after` (garantindo drift == 0.0 em todas as
    particoes nao esquecidas) e preserva compatibilidade retroativa com `preserved_digests_before`.
    """
    forb_set = {int(p) for p in forbidden_partitions}
    collateral_violations: list[str] = []

    merged_before: dict[int, str] | None = None
    if preserved_digests_before is not None or retained_digests_before is not None:
        merged_before = {}
        if preserved_digests_before is not None:
            for k, v in preserved_digests_before.items():
                merged_before[int(k)] = str(v)
        if retained_digests_before is not None:
            for k, v in retained_digests_before.items():
                ik = int(k)
                sv = str(v)
                if ik in merged_before and merged_before[ik] != sv:
                    collateral_violations.append(
                        f"conflicting_before_digest:P{ik}:{merged_before[ik][:12]}!={sv[:12]}"
                    )
                merged_before[ik] = sv

    norm_after: dict[int, str] | None = (
        {int(k): str(v) for k, v in retained_digests_after.items()}
        if retained_digests_after is not None
        else None
    )

    p0_ref = merged_before.get(0) if merged_before and 0 not in forb_set else None
    base_cert: DFreeCertificate = certify_vcm_dfree_inference(
        model,
        forbidden_partitions=sorted(forb_set),
        query_partition=query_partition,
        p0_ref_digest=p0_ref,
        retained_digests_before=merged_before,
        retained_digests_after=norm_after,
    )

    vcm = getattr(model, "vcm", None)
    router_retained = (
        sorted(int(pid) for pid in vcm.router.specs.keys() if int(pid) not in forb_set)
        if vcm is not None
        else []
    )
    retained_digests_live: dict[int, str] = {
        pid: compute_partition_digest(model, pid) for pid in router_retained
    }

    preserved_ok: dict[int, bool] = {}
    retained_drift: dict[int, float] = {}
    if merged_before is not None:
        all_retained = sorted(set(router_retained) | {pid for pid in merged_before.keys() if pid not in forb_set})
        for pid in all_retained:
            if pid not in merged_before:
                preserved_ok[pid] = False
                retained_drift[pid] = 1.0
                collateral_violations.append(f"missing_retained_digest_before:P{pid}")
                continue
            old_digest = merged_before[pid]
            if pid not in retained_digests_live:
                preserved_ok[pid] = False
                retained_drift[pid] = 1.0
                collateral_violations.append(f"unknown_retained_partition:P{pid}")
                continue
            cur = retained_digests_live[pid]
            ok_live = cur == old_digest
            ok_after = True
            if norm_after is not None:
                if pid not in norm_after:
                    ok_after = False
                    collateral_violations.append(f"missing_retained_digest_after:P{pid}")
                else:
                    if norm_after[pid] != cur:
                        ok_after = False
                        collateral_violations.append(
                            f"retained_after_mismatch_live:P{pid}:{norm_after[pid][:12]}!={cur[:12]}"
                        )
                    if norm_after[pid] != old_digest:
                        ok_after = False
                        collateral_violations.append(
                            f"retained_before_vs_after_mismatch:P{pid}:{norm_after[pid][:12]}!={old_digest[:12]}"
                        )
            ok = ok_live and ok_after
            preserved_ok[pid] = ok
            retained_drift[pid] = 0.0 if ok else 1.0
            if not ok_live:
                collateral_violations.append(f"preserved_partition_mutated:P{pid}:{cur[:12]}!={old_digest[:12]}")
    elif norm_after is not None:
        collateral_violations.append("retained_digests_before_missing_when_after_provided")

    all_ok = bool(base_cert.verified) and len(collateral_violations) == 0
    out = base_cert.to_dict()
    out["verified"] = all_ok
    out["retained_partitions_checked"] = sorted(preserved_ok.keys()) if merged_before is not None else router_retained
    out["retained_digests_after"] = retained_digests_live
    out["retained_partitions_drift"] = retained_drift
    out["preserved_partitions_bit_identical"] = preserved_ok
    out["collateral_violations"] = collateral_violations
    out["collateral_damage_measured"] = 0.0 if all_ok else float(len(collateral_violations) or 1.0)
    return out


def certify_stage2_grad_dfree(
    model: nn.Module,
    optimizer: Any,
    active_partition: int,
) -> DFreeCertificate:
    """Certifica fail-closed que o modo congelado de particao nao contamina o tronco nem outras particoes."""
    t0 = time.perf_counter()
    violations: list[str] = []
    vcm = getattr(model, "vcm", None)
    if vcm is None:
        violations.append("missing_vcm_module")
        slices_ok = False
        allowed_ids: set[int] = set()
    else:
        slices_ok, slice_viols = _check_slices_disjoint(vcm.router)
        violations.extend(slice_viols)
        if getattr(model, "_plugin_grad_hook", None) is None:
            violations.append("missing_plugin_grad_hook")
        if getattr(model, "_active_plugin_partition", None) != int(active_partition):
            violations.append(
                f"active_partition_mismatch:{getattr(model, '_active_plugin_partition', None)}!={active_partition}"
            )

        allowed_ids = {id(vcm.table.weight)}
        padapters = getattr(vcm, "partition_adapters", None)
        if isinstance(padapters, nn.ModuleDict) and str(active_partition) in padapters:
            for p in padapters[str(active_partition)].parameters():
                allowed_ids.add(id(p))

        for name, p in model.named_parameters():
            if p.requires_grad and id(p) not in allowed_ids:
                violations.append(f"unfrozen_forbidden_param:{name}")

        for gi, group in enumerate(getattr(optimizer, "param_groups", [])):
            wd = float(group.get("weight_decay", 0.0) or 0.0)
            if wd != 0.0:
                for p in group.get("params", []):
                    if (not p.requires_grad) or (id(p) == id(vcm.table.weight)):
                        violations.append(f"nonzero_weight_decay_on_shared_or_frozen:group{gi}:wd={wd}")
                        break

    forbidden_tags = ("backbone",) + tuple(
        f"P{pid}"
        for pid in (sorted(vcm.router.specs.keys()) if vcm is not None else [])
        if pid != int(active_partition)
    )
    verified = len(violations) == 0 and slices_ok
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    body = {
        "mode": "stage2_grad_isolation",
        "verified": verified,
        "forbidden_tags": list(forbidden_tags),
        "output_support": [f"P{int(active_partition)}"],
        "violated_wires": violations,
        "slices_disjoint": slices_ok,
        "checked_at_utc": ts,
    }
    return DFreeCertificate(
        mode="stage2_grad_isolation",
        verified=verified,
        forbidden_tags=forbidden_tags,
        output_support=(f"P{int(active_partition)}",),
        violated_wires=tuple(violations),
        max_forbidden_abs=0.0,
        slices_disjoint=slices_ok,
        checked_at_utc=ts,
        elapsed_ms=ms,
        cert_sha256=_digest_payload(body),
    )
