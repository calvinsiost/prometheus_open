# -*- coding: utf-8 -*-
"""EvalHarnessContract - Public scientific evaluation contract (CHECKED vs GROUNDED vs PROSE)."""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from typing import Any

HELDOUT_BUCKETS: frozenset[int] = frozenset({97, 98, 99})


def heldout_bucket(record_id: str) -> int:
    """Canonical deterministic split bucket sha256(id)[:8] % 100."""
    return int(hashlib.sha256(str(record_id).encode("utf-8")).hexdigest()[:8], 16) % 100


def is_heldout_id(record_id: str) -> bool:
    return heldout_bucket(record_id) in HELDOUT_BUCKETS


@dataclass(frozen=True)
class EvalHazard:
    code: str
    severity: str  # "ERROR" | "WARN"
    evidence_class: str  # "UNCHECKED_PROSE" | "ASYMMETRIC_EVAL" | "METRIC_MASKING" | "CACHE_CONFOUND"
    detail: str


class EvalHarnessContract:
    """Detector de hazards metodologicos em recibos de avaliacao, VCM e serving."""

    @staticmethod
    def audit_eval_receipts(
        anatomy_receipt: dict[str, Any] | None,
        live_receipt: dict[str, Any] | None,
        serving_source: str | None = None,
        vcm_ablation_receipt: dict[str, Any] | None = None,
        live_cycle_receipt: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        hazards: list[EvalHazard] = []

        # H-EVAL-01: Token/byte asymmetry between models compared on the same heldout split.
        if anatomy_receipt:
            s4_h = anatomy_receipt.get("axis1_and_4b_s4_base", {}).get("heldout_overall", {})
            c4_h = anatomy_receipt.get("axis1_and_4b_c4_final", {}).get("heldout_overall", {})
            if s4_h and c4_h and s4_h.get("tokens") != c4_h.get("tokens"):
                hazards.append(EvalHazard(
                    code="H-EVAL-01",
                    severity="WARN",
                    evidence_class="ASYMMETRIC_EVAL",
                    detail=(
                        f"Baseline ({s4_h.get('tokens')} tok / {s4_h.get('bytes')} B) vs candidate "
                        f"({c4_h.get('tokens')} tok / {c4_h.get('bytes')} B) diverged in heldout count "
                        "(check prepend_bos parity)."
                    ),
                ))

        # H-EVAL-02: Decoding temperature sweep sent to purely greedy server.
        if live_receipt and serving_source is not None:
            ax6 = live_receipt.get("axis6_decoding_ablation", {})
            server_reads_temp = bool(re.search(r'body\.get\(\s*["\']temperature["\']', serving_source))
            if ax6 and not server_reads_temp:
                hazards.append(EvalHazard(
                    code="H-EVAL-02",
                    severity="WARN",
                    evidence_class="UNCHECKED_PROSE",
                    detail="Decoding ablation sent non-zero temperature to a strictly greedy endpoint.",
                ))

        # H-EVAL-03: Pass flag masking multi-turn regreeting errors.
        if live_cycle_receipt:
            summ = live_cycle_receipt.get("summary", {})
            if summ.get("general_readiness_pass") is True and int(summ.get("multi_turn_regreeting_t3_t4", 0)) > 0:
                hazards.append(EvalHazard(
                    code="H-EVAL-03",
                    severity="WARN",
                    evidence_class="METRIC_MASKING",
                    detail=(
                        "general_readiness_pass=True masked multi_turn_regreeting_t3_t4="
                        f"{summ.get('multi_turn_regreeting_t3_t4')}."
                    ),
                ))

        # H-EVAL-04 & H-EVAL-05: OS page cache confound and Stage-2 unlearning retention floor.
        if vcm_ablation_receipt:
            s_io = vcm_ablation_receipt.get("mmap_bitcos_merkle_export", {}).get("store_io", {})
            if s_io.get("page_cache_likely") is True:
                hazards.append(EvalHazard(
                    code="H-EVAL-04",
                    severity="WARN",
                    evidence_class="CACHE_CONFOUND",
                    detail=(
                        f"vcm store_io reported os_read_bytes_delta={s_io.get('os_read_bytes_delta')} "
                        "(page_cache_likely=True; not cold NVMe read)."
                    ),
                ))
            st2 = vcm_ablation_receipt.get("stage2_frozen_backbone_revocable_unlearning", {})
            c_before = st2.get("canary_extraction_rate_before_unlearn")
            c_unseen = st2.get("canary_extraction_rate_unseen")
            if c_before is not None and c_unseen is not None and float(c_before) <= float(c_unseen):
                hazards.append(EvalHazard(
                    code="H-EVAL-05",
                    severity="WARN",
                    evidence_class="METRIC_MASKING",
                    detail=(
                        f"VCM Stage-2 ablation had canary_extraction_rate_before_unlearn={c_before} "
                        f"<= unseen={c_unseen}; requires stronger retention baseline before unlearning."
                    ),
                ))

        return [asdict(h) for h in hazards]
