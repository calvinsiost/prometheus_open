# -*- coding: utf-8 -*-
r"""verifier_registry.py — Registro Plugavel Universal de Verificadores (`SPEC_ECBT_UNIVERSAL_CORE`).

Desacopla o nucleo neural de qualquer dominio, pais, moeda ou unidade especifica:
  - Cada area (logica formal, matematica/unidades, codigo, financas, engenharia, direito)
    registra um `VerifierPlugin` fail-closed.
  - Toda saida declara explicitamente `provenance`:
      * `CHECKED`  — provado deterministicamente por verificador/circuito;
      * `GROUNDED` — ancorado em cartucho VCM/documento assinado com versao e vigencia;
      * `PROSE`    — geracao neural livre sem prova formal.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any, Callable, Literal

ProvenanceLevel = Literal["CHECKED", "GROUNDED", "PROSE"]


@dataclass(frozen=True)
class LocaleContext:
    """Camada de localidade separada do raciocinio do nucleo."""

    language: str = "und"       # BCP-47 ex.: "pt-BR", "en-US", "es-ES", "ja-JP", "und"
    region: str = "GLOBAL"      # ISO-3166 ex.: "BR", "US", "EU", "GLOBAL"
    currency_iso: str = "USD"   # ISO-4217 ex.: "BRL", "USD", "EUR", "JPY"
    unit_system: Literal["SI", "IMPERIAL"] = "SI"
    decimal_sep: Literal[".", ","] = "."


@dataclass(frozen=True)
class VerificationResult:
    verified: bool
    provenance: ProvenanceLevel
    verifier_id: str
    domain: str
    kind: str
    reply: str
    elapsed_ms: float
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerifierPlugin:
    verifier_id: str
    domain: str
    priority: int
    solve_fn: Callable[[str, LocaleContext], dict[str, Any] | None]


class VerifierRegistry:
    """Registro deterministico e fail-closed de plugins verificaveis."""

    def __init__(self) -> None:
        self._plugins: list[VerifierPlugin] = []

    def register(self, plugin: VerifierPlugin) -> None:
        if any(p.verifier_id == plugin.verifier_id for p in self._plugins):
            raise ValueError(f"Verificador ja registrado: {plugin.verifier_id}")
        self._plugins.append(plugin)
        self._plugins.sort(key=lambda p: (-p.priority, p.verifier_id))

    def list_plugins(self) -> list[dict[str, Any]]:
        return [{"verifier_id": p.verifier_id, "domain": p.domain, "priority": p.priority} for p in self._plugins]

    def verify_first(self, query: str, locale: LocaleContext | None = None) -> VerificationResult | None:
        ctx = locale or LocaleContext()
        txt = (query or "").strip()
        if not txt:
            return None
        for plugin in self._plugins:
            t0 = time.perf_counter()
            try:
                res = plugin.solve_fn(txt, ctx)
            except Exception:
                # Fail-closed: erro de plugin nunca trava inferencia nem fabrica falso positivo
                continue
            if res is not None and res.get("reply"):
                ms = round((time.perf_counter() - t0) * 1000.0, 3)
                extra = {k: v for k, v in res.items() if k not in ("reply", "kind")}
                return VerificationResult(
                    verified=True,
                    provenance="CHECKED",
                    verifier_id=plugin.verifier_id,
                    domain=plugin.domain,
                    kind=str(res.get("kind") or plugin.domain),
                    reply=str(res["reply"]),
                    elapsed_ms=ms,
                    payload=extra,
                )
        return None


def build_default_verifier_registry() -> VerifierRegistry:
    """Monta o registro padrao com os plugins verificaveis atualmente instalados (logica + matematica/unidades)."""
    reg = VerifierRegistry()
    try:
        from boolean_circuit_solver import try_boolean_logic

        reg.register(
            VerifierPlugin(
                verifier_id="note1.boolean_circuit",
                domain="formal_logic",
                priority=100,
                solve_fn=lambda q, _loc: try_boolean_logic(q),
            )
        )
    except Exception:
        pass
    try:
        from solver_engine import _try_arithmetic, _try_linear_equation, _try_percentage, _try_sqrt, _try_unit_conversion

        def _math_dispatch(q: str, _loc: LocaleContext) -> dict[str, Any] | None:
            for fn in (_try_linear_equation, _try_percentage, _try_unit_conversion, _try_sqrt, _try_arithmetic):
                out = fn(q)
                if out is not None:
                    return out
            return None

        reg.register(
            VerifierPlugin(
                verifier_id="at077.math_units",
                domain="math_units",
                priority=80,
                solve_fn=_math_dispatch,
            )
        )
    except Exception:
        pass
    return reg
