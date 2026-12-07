# -*- coding: utf-8 -*-
"""Portable runtime path resolver for calvinsiost/prometheus_open (PROMETHEUS_HOME)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EcbtPaths:
    prometheus_home: Path
    runtime_root: Path
    ecbt_ai: Path
    ecbt_vcm: Path
    weights_dir: Path
    runs_dir: Path
    receipts_dir: Path

    @property
    def aaoa_gate_receipt(self) -> Path:
        return self.receipts_dir / "aaoa_gate_receipt.json"

    @property
    def vcm_ablation_receipt(self) -> Path:
        return self.receipts_dir / "vcm_ablation_receipt.json"


def get_paths() -> EcbtPaths:
    env_home = os.environ.get("PROMETHEUS_HOME", "").strip()
    base = Path(env_home).expanduser().resolve() if env_home else (Path.cwd() / ".prometheus_home").resolve()
    runtime_root = Path(os.environ.get("PROMETHEUS_RUNTIME_ROOT", str(base / "runtime"))).expanduser().resolve()
    weights_dir = Path(os.environ.get("PROMETHEUS_WEIGHTS_DIR", str(base / "weights"))).expanduser().resolve()
    runs_dir = Path(os.environ.get("PROMETHEUS_RUNS_DIR", str(base / "runs"))).expanduser().resolve()
    receipts_dir = Path(os.environ.get("PROMETHEUS_RECEIPTS_DIR", str(base / "receipts"))).expanduser().resolve()
    return EcbtPaths(
        prometheus_home=base,
        runtime_root=runtime_root,
        ecbt_ai=runtime_root / "ecbt_ai",
        ecbt_vcm=runtime_root / "ecbt_vcm",
        weights_dir=weights_dir,
        runs_dir=runs_dir,
        receipts_dir=receipts_dir,
    )
