# -*- coding: utf-8 -*-
"""ecbt_common.fab_ifeval_gate — Verificador deterministico FabScore + IFEval e Roteador Conformal (100% stdlib).

Integra dois pilares do google-research (`instruction_following_eval` + `FabScore` + `language_model_uncertainty`)
na camada compartilhada ECBT (0 dependencias externas, CPU leve, pt-BR/EN nativo, compativel com VerifierRegistry):
  1. `FabIFEvalVerifierGate`: auditoria deterministica texto <-> execucao (suporta virgula decimal pt-BR,
     porcentagens, notacao cientifica, markdown backticks/negrito, secoes obrigatorias, limites de palavras/bullets,
     JSON valido e padroes proibidos) emitindo nivel de proveniencia `CHECKED | GROUNDED | PROSE`.
  2. `ConformalDeliberationRouterStdlib`: roteamento conformal livre de distribuicao (LAC / APS) em Python puro
     para gating de resposta direta (`FAST_DIRECT`), deliberacao focada (`FOCUSED_COT`) ou abstencao/ferramenta
     (`ABSTAIN_OR_TOOL`) no servidor `ecbt.ai` sem depender de PyTorch no caminho de controle.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Sequence, Tuple


@dataclass(frozen=True)
class FabIFEvalReport:
    ok: bool
    provenance: Literal["CHECKED", "GROUNDED", "PROSE"]
    claims_checked: int
    claims_matched: int
    errors: List[str] = field(default_factory=list)


# Aceita `chave = 1,234`, `` `chave`: **-2.5e-03%** ``, `bpb=1.1407`, etc.
_CLAIM_RE = re.compile(
    r"(?:`|\*\*|__)?([a-zA-Z_][a-zA-Z0-9_.\-]{1,40})(?:`|\*\*|__)?\s*(?::|=|≈)\s*(?:`|\*\*|__)?([-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?)(%)?(?:`|\*\*|__)?"
)


def _parse_locale_float(raw: str) -> float:
    s = raw.strip()
    if "," in s and "." in s:
        # Formato 1.234,56 -> 1234.56 (pt-BR) ou 1,234.56 -> 1234.56 (en-US)
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    return float(s)


def deterministic_fab_ifeval_gate_v2(
    response_text: str,
    execution_metrics: Dict[str, float] | None = None,
    required_sections: Sequence[str] = (),
    forbidden_patterns: Sequence[str] = ("sorry", "TODO", "placeholder", "FIXME", "as an AI language model"),
    rel_tol: float = 1e-2,
    abs_tol: float = 1e-4,
    max_words: int | None = None,
    min_words: int | None = None,
    min_bullets: int | None = None,
    require_valid_json: bool = False,
) -> FabIFEvalReport:
    """Portao deterministico FabScore + IFEval v2 (pt-BR + EN, zero LLM-as-a-judge)."""
    errors: List[str] = []
    text = response_text or ""
    metrics = execution_metrics or {}
    # Normaliza mapa de chaves em lowercase para matching robusto (`BPB` == `bpb`, `val_loss` == `val-loss`)
    norm_metrics: Dict[str, Tuple[str, float]] = {}
    for k, v in metrics.items():
        norm_metrics[k.lower().replace("-", "_")] = (k, float(v))

    for pat in forbidden_patterns:
        if re.search(rf"(?<!\w){re.escape(pat)}(?!\w)", text, flags=re.IGNORECASE):
            errors.append(f"Padrao proibido detectado: '{pat}'")

    for sec in required_sections:
        if sec.lower() not in text.lower():
            errors.append(f"Secao obrigatoria ausente: '{sec}'")

    words = re.findall(r"\S+", text)
    if max_words is not None and len(words) > max_words:
        errors.append(f"Excesso de palavras: {len(words)} > {max_words}")
    if min_words is not None and len(words) < min_words:
        errors.append(f"Poucas palavras: {len(words)} < {min_words}")

    if min_bullets is not None:
        bullets = re.findall(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+\S+", text)
        if len(bullets) < min_bullets:
            errors.append(f"Bullets insuficientes: {len(bullets)} < {min_bullets}")

    if require_valid_json:
        # Aceita JSON puro ou bloco ```json ... ```
        m_json = re.search(r"```json\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        payload = m_json.group(1) if m_json else text.strip()
        try:
            json.loads(payload)
        except Exception as exc:
            errors.append(f"JSON invalido: {exc}")

    claims_checked = 0
    claims_matched = 0
    for raw_key, raw_val, pct_sign in _CLAIM_RE.findall(text):
        nk = raw_key.lower().replace("-", "_")
        if nk not in norm_metrics:
            continue
        orig_k, actual = norm_metrics[nk]
        try:
            claimed = _parse_locale_float(raw_val)
        except ValueError:
            continue
        claims_checked += 1
        # Aceita tanto representacao percentual (41.7% vs 41.7) quanto fracao (41.7% vs 0.417)
        candidates = [claimed]
        if pct_sign == "%":
            candidates.append(claimed / 100.0)
        matched = False
        for cand in candidates:
            denom = max(abs(actual), 1e-8)
            if abs(cand - actual) <= abs_tol or abs(cand - actual) / denom <= rel_tol:
                matched = True
                break
        if matched:
            claims_matched += 1
        else:
            errors.append(
                f"Fabricacao numerica em '{orig_k}': texto afirmou {raw_val}{pct_sign or ''}, execucao registrou {actual}"
            )

    ok = len(errors) == 0
    if ok and claims_checked > 0:
        prov: Literal["CHECKED", "GROUNDED", "PROSE"] = "CHECKED"
    elif ok:
        prov = "GROUNDED" if (required_sections or require_valid_json or max_words or min_bullets) else "PROSE"
    else:
        prov = "PROSE"

    return FabIFEvalReport(
        ok=ok,
        provenance=prov,
        claims_checked=claims_checked,
        claims_matched=claims_matched,
        errors=errors,
    )


def _softmax_py(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    t = max(1e-6, float(temperature))
    scaled = [float(x) / t for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


class ConformalDeliberationRouterStdlib:
    """Roteador Conformal (LAC ou APS) 100% stdlib com garantia finita P(y in C(x)) >= 1 - alpha."""

    def __init__(
        self,
        alpha: float = 0.05,
        max_cot_candidates: int = 4,
        method: Literal["lac", "aps"] = "lac",
        temperature: float = 1.0,
    ):
        self.alpha = float(alpha)
        self.max_cot_candidates = int(max_cot_candidates)
        self.method = method
        self.temperature = float(temperature)
        self.q_hat: float = 1.0

    def calibrate(self, calib_logits: Sequence[Sequence[float]], calib_targets: Sequence[int]) -> float:
        scores: List[float] = []
        for row, tgt in zip(calib_logits, calib_targets):
            probs = _softmax_py(row, self.temperature)
            if self.method == "lac":
                scores.append(1.0 - probs[tgt])
            else:
                # APS: massa acumulada ate o rotulo verdadeiro em ordem decrescente
                order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
                cum = 0.0
                for idx in order:
                    cum += probs[idx]
                    if idx == tgt:
                        break
                scores.append(cum)
        scores.sort()
        n = len(scores)
        if n == 0:
            self.q_hat = 1.0
            return self.q_hat
        rank = min(n, max(1, math.ceil((n + 1) * (1.0 - self.alpha))))
        self.q_hat = scores[rank - 1]
        return self.q_hat

    def route(
        self, decision_logits: Sequence[float]
    ) -> Tuple[Literal["FAST_DIRECT", "FOCUSED_COT", "ABSTAIN_OR_TOOL"], List[int]]:
        probs = _softmax_py(decision_logits, self.temperature)
        if self.method == "lac":
            thr = 1.0 - self.q_hat
            pset = [i for i, p in enumerate(probs) if p >= thr]
            pset.sort(key=lambda i: probs[i], reverse=True)
        else:
            order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
            pset = []
            cum = 0.0
            for idx in order:
                pset.append(idx)
                cum += probs[idx]
                if cum >= self.q_hat:
                    break

        k = len(pset)
        if k == 1:
            return "FAST_DIRECT", pset
        if 1 < k <= self.max_cot_candidates:
            return "FOCUSED_COT", pset
        return "ABSTAIN_OR_TOOL", pset
