# -*- coding: utf-8 -*-
"""Public Model & Architecture Nomenclature for Prometheus / ProSys (DEC-42 & DEC-6A)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ModelIdentity:
    internal_id: str
    public_name: str
    short_name: str
    family: str
    scale_label: str
    lifecycle_stage: str  # 'inference_code_open' | 'research_architecture' | 'roadmap_target'
    plain_summary: str


# Strict separation: pure neural generation (PROSE) is never conflated with deterministic
# verifier plugins (CHECKED). Future scale targets (13T) are labeled strictly as roadmap targets.
# Binary weights are currently held pending legal clearance under AGPL-3.0 sections 1 and 11.
MODEL_REGISTRY: Dict[str, ModelIdentity] = {
    "ecbt-small-a10": ModelIdentity(
        "ecbt-small-a10",
        "Prometheus Small (a10-Fast 206M Runtime Architecture)",
        "Prometheus Small 206M",
        "Prometheus Small",
        "206M Architecture - Dual License (AGPL-3.0-only + Commercial)",
        "inference_code_open",
        "Pure-Rust Q4_0 inference architecture (parity tolerance <1e-4 vs PyTorch on synthetic fixture) paired with separate deterministic verifiers (CHECKED vs PROSE).",
    ),
    "vcm-m0": ModelIdentity(
        "vcm-m0",
        "ProSys VCM-M0 (1.3B Partitioned Memory Architecture)",
        "ProSys VCM-M0",
        "ProSys",
        "1.3B Architecture - Dual License (AGPL-3.0-only + Commercial)",
        "research_architecture",
        "Partitioned Chorus-VCM memory architecture with O(1) revocation and runtime DFree(D)=0.0 structural auditing across all retained partitions.",
    ),
    "vcm-13t-roadmap": ModelIdentity(
        "vcm-13t-roadmap",
        "ProSys VCM-13T (Roadmap Architecture Target - Not Yet Delivered)",
        "ProSys VCM-13T (Roadmap Target)",
        "ProSys",
        "13T Roadmap Target - Architecture Specification Only",
        "roadmap_target",
        "Long-term architectural scaling target for NVMe-backed partitioned VCM memory; not a delivered checkpoint.",
    ),
}

PUBLIC_ALIASES: Dict[str, str] = {
    "prometheus-small": "ecbt-small-a10",
    "prosys-vcm-m0": "vcm-m0",
    "prosys-vcm-13t-roadmap": "vcm-13t-roadmap",
}


def public_label(internal_id: str) -> str:
    m = MODEL_REGISTRY.get(internal_id)
    return m.public_name if m else internal_id


def public_short(internal_id: str) -> str:
    m = MODEL_REGISTRY.get(internal_id)
    return m.short_name if m else internal_id


def public_track(internal_id: str) -> str:
    m = MODEL_REGISTRY.get(internal_id)
    return m.short_name if m else internal_id
