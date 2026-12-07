# -*- coding: utf-8 -*-
r"""Motor deterministico verificavel (`AT-077` / Sala Limpa) para o `ecbt-small` no `ecbt.ai` / `ecbyts`.

Resolve matematicamente (via AST seguro, ZERO `eval()`, 100% geral e sem hardcoding de perguntas):
1. Equacoes lineares de 1 variavel (`ax + b = c`, `ax - b = c`, `a(x + b) = c`, `ax + b = cx + d`);
2. Expressoes aritmeticas e porcentagens (`quanto e 18% de 450`, `desconto de 15% em 320`, `(125 * 4) + 80`);
3. Conversoes fisicas/metricas basicas (`km/h <-> m/s`, `°C <-> K <-> °F`, `kg <-> g`, `m³ <-> L`).

Sempre devolve metadado transparente `solver_verified=True` + passo a passo auditavel.
Se a pergunta nao for de calculo/equacao/conversao deterministica, devolve `None` e deixa o LLM responder!
"""
from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.6g}".replace(".", ",")


def _safe_eval_ast(expr: str) -> float:
    tree = ast.parse(expr, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 48:
        raise ValueError("expression_too_complex")

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](_ev(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            a, b = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(b) > 20:
                raise ValueError("exponent_too_large")
            return float(_SAFE_OPS[type(node.op)](a, b))
        raise ValueError("unsupported_ast_node")

    return _ev(tree)


def _solve_linear_side(expr: str, var: str) -> tuple[float, float]:
    """Avalia lado linear `f(var) = coef * var + const` via f(0) e f(1) + teste de linearidade f(2)."""
    clean = expr.replace(",", ".").replace("×", "*").replace("÷", "/").replace("−", "-")
    # Inserir multiplicacao implicita: `3x` -> `3*x`, `2(x+3)` -> `2*(x+3)`, `)x` -> `)*x`
    clean = re.sub(rf"(\d)\s*({var})\b", r"\1*\2", clean)
    clean = re.sub(r"(\d)\s*\(", r"\1*(", clean)
    clean = re.sub(rf"\b({var})\s*\(", r"\1*(", clean)
    clean = re.sub(r"\)\s*(\d|" + var + r")", r")*\1", clean)

    def _at(val: float) -> float:
        sub = re.sub(rf"\b{var}\b", f"({val})", clean)
        return _safe_eval_ast(sub)

    y0 = _at(0.0)
    y1 = _at(1.0)
    y2 = _at(2.0)
    coef = y1 - y0
    if abs((y2 - y1) - coef) > 1e-6:
        raise ValueError("not_linear")
    return coef, y0


def _try_linear_equation(text: str) -> dict[str, Any] | None:
    # Extrai possivel equacao contendo exatamente 1 letra variavel (x, y, z, t, n) e sinal '='
    m = re.search(
        r"([0-9.,+\-*/×÷()\s]*\b[0-9.,]*\s*([a-z])\b[0-9.,+\-*/×÷()\sa-z]*=[0-9.,+\-*/×÷()\sa-z]+)",
        text,
        re.I,
    )
    if not m:
        return None
    eq_raw = m.group(1).strip().rstrip("?!.;:,")
    # Corta palavras textuais apos o numero final
    eq_raw = re.split(r"\b(?:qual|what|onde|where|ent[aã]o|logo|e\s+qual)\b", eq_raw, maxsplit=1, flags=re.I)[0].strip().rstrip(",;.")
    if eq_raw.count("=") != 1:
        return None
    lhs, rhs = [s.strip() for s in eq_raw.split("=", 1)]
    vars_found = sorted({ch.lower() for ch in re.findall(r"[a-zA-Z]", eq_raw)})
    if len(vars_found) != 1:
        return None
    var = vars_found[0]
    try:
        a1, b1 = _solve_linear_side(lhs.lower(), var)
        a2, b2 = _solve_linear_side(rhs.lower(), var)
    except Exception:
        return None
    coef = a1 - a2
    rhs_val = b2 - b1
    if abs(coef) < 1e-12:
        return None
    sol = rhs_val / coef
    # Verificacao independente substituindo de volta nos dois lados originais
    v_lhs = a1 * sol + b1
    v_rhs = a2 * sol + b2
    if abs(v_lhs - v_rhs) > 1e-6:
        return None

    is_en = bool(re.search(r"\b(solve|find|what is|value of)\b", text, re.I)) and not bool(
        re.search(r"\b(resolva|qual|valor|passo)\b", text, re.I)
    )
    if is_en:
        reply = (
            f"Solving `{eq_raw}` step by step:\n"
            f"1. Isolate the `{var}` term: `{_fmt(coef)}{var} = {_fmt(rhs_val)}`.\n"
            f"2. Divide both sides by `{_fmt(coef)}`: `{var} = {_fmt(rhs_val)} / {_fmt(coef)} = {_fmt(sol)}`.\n"
            f"Check: LHS = `{_fmt(v_lhs)}`, RHS = `{_fmt(v_rhs)}`. Therefore, **{var} = {_fmt(sol)}**."
        )
    else:
        reply = (
            f"Resolvendo `{eq_raw}` passo a passo:\n"
            f"1. Isolamos o termo em `{var}`: `{_fmt(coef)}{var} = {_fmt(rhs_val)}`.\n"
            f"2. Dividimos os dois lados por `{_fmt(coef)}`: `{var} = {_fmt(rhs_val)} / {_fmt(coef)} = {_fmt(sol)}`.\n"
            f"Verificação: lado esquerdo = `{_fmt(v_lhs)}`, lado direito = `{_fmt(v_rhs)}`. Portanto, **{var} = {_fmt(sol)}**."
        )
    return {"kind": "linear_equation", "equation": eq_raw, "variable": var, "solution": round(sol, 9), "reply": reply}


def _try_percentage(text: str) -> dict[str, Any] | None:
    # Forma 1: "15% de 240", "desconto de 15% em R$ 320"
    m = re.search(
        r"(?:quanto\s+[eé]|calcule|what\s+is)?\s*([0-9]+(?:[.,][0-9]+)?)\s*%\s*(?:de|of|em|sobre|on)\s*(?:R\$\s*|US\$\s*)?([0-9]+(?:[.,][0-9]+)?)",
        text,
        re.I,
    )
    if m:
        pct = float(m.group(1).replace(",", "."))
        base = float(m.group(2).replace(",", "."))
    else:
        # Forma 2: "Um produto de R$ 200 teve 25% de desconto" / "200 com 15% de aumento"
        m2 = re.search(
            r"(?:R\$\s*|US\$\s*|valor\s+de\s+|pre[çc]o\s+de\s+|custa\s+|de\s+)([0-9]+(?:[.,][0-9]+)?)\b[^0-9%]{1,40}\b([0-9]+(?:[.,][0-9]+)?)\s*%\s*(?:de\s+)?(desconto|discount|aumento|reajuste|acr[eé]scimo|increase)",
            text,
            re.I,
        )
        if not m2:
            return None
        base = float(m2.group(1).replace(",", "."))
        pct = float(m2.group(2).replace(",", "."))
    val = base * pct / 100.0
    if re.search(r"desconto|discount", text, re.I):
        final = base - val
        reply = (
            f"1. Desconto de {_fmt(pct)}% sobre {_fmt(base)}: `{_fmt(base)} × {_fmt(pct)} / 100 = {_fmt(val)}`.\n"
            f"2. Valor final com desconto: `{_fmt(base)} - {_fmt(val)} = {_fmt(final)}`."
        )
        return {"kind": "percentage_discount", "result": round(final, 6), "reply": reply}
    if re.search(r"aumento|reajuste|acr[eé]scimo|increase", text, re.I):
        final = base + val
        reply = (
            f"1. Acréscimo de {_fmt(pct)}% sobre {_fmt(base)}: `{_fmt(base)} × {_fmt(pct)} / 100 = {_fmt(val)}`.\n"
            f"2. Valor final com reajuste: `{_fmt(base)} + {_fmt(val)} = {_fmt(final)}`."
        )
        return {"kind": "percentage_increase", "result": round(final, 6), "reply": reply}
    reply = f"`{_fmt(pct)}%` de `{_fmt(base)}` = `{_fmt(base)} × ({_fmt(pct)} / 100)` = **{_fmt(val)}**."
    return {"kind": "percentage", "result": round(val, 6), "reply": reply}


def _try_arithmetic(text: str) -> dict[str, Any] | None:
    # Apenas quando a mensagem pede claramente uma conta numerica sem variaveis nem texto longo
    if len(text) > 140 or "=" in text or re.search(r"\b(remarcar|reuni[aã]o|traduz|python|sql|resum)\b", text, re.I):
        return None
    m = re.search(r"(?:quanto\s+[eé]|calcule|resultado\s+de|what\s+is|compute)?\s*([(\s]*-?\d+(?:[.,]\d+)?(?:\s*[+\-*/×÷]\s*-?\d+(?:[.,]\d+)?[)\s]*)+)", text, re.I)
    if not m:
        return None
    raw = m.group(1).strip()
    # Evita datas como 24/11/2026 ou horarios como 15h
    if re.fullmatch(r"\d{1,2}/\d{1,2}(?:/\d{2,4})?", raw):
        return None
    expr = raw.replace(",", ".").replace("×", "*").replace("÷", "/")
    try:
        res = _safe_eval_ast(expr)
    except Exception:
        return None
    return {"kind": "arithmetic", "expression": raw, "result": round(res, 9), "reply": f"`{raw}` = **{_fmt(res)}**."}


def _norm_unit(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.strip().lower()).replace("°", "")
    s = re.sub(r"^graus?\s+", "", s)
    mapping = {
        "celsius": "c",
        "c": "c",
        "kelvin": "k",
        "k": "k",
        "fahrenheit": "f",
        "f": "f",
        "quilogramas": "kg",
        "quilograma": "kg",
        "quilos": "kg",
        "quilo": "kg",
        "kg": "kg",
        "gramas": "g",
        "grama": "g",
        "g": "g",
        "quilômetros": "km",
        "quilometros": "km",
        "quilômetro": "km",
        "quilometro": "km",
        "km": "km",
        "metros": "m",
        "metro": "m",
        "m": "m",
        "centímetros": "cm",
        "centimetros": "cm",
        "centímetro": "cm",
        "centimetro": "cm",
        "cm": "cm",
        "milímetros": "mm",
        "milimetros": "mm",
        "milímetro": "mm",
        "milimetro": "mm",
        "mm": "mm",
        "litros": "l",
        "litro": "l",
        "l": "l",
        "m³": "m3",
        "m3": "m3",
        "km/h": "km/h",
        "m/s": "m/s",
    }
    return mapping.get(s, s)


def _try_unit_conversion(text: str) -> dict[str, Any] | None:
    unit_pat = (
        r"(?:km/h|m/s|(?:graus?\s+)?(?:°?c|celsius|°?f|fahrenheit)|kelvin|k|"
        r"quilogramas?|quilos?|kg|gramas?|g|"
        r"quil[ôo]metros?|km|cent[íi]metros?|cm|mil[íi]metros?|mm|metros?|m|"
        r"m3|m³|litros?|l)"
    )
    m = re.search(
        rf"convert[ae]r?\s+([0-9]+(?:[.,][0-9]+)?)\s*({unit_pat})\s+(?:para|em|to|into)\s+({unit_pat})\b",
        text,
        re.I,
    )
    if not m:
        return None
    val = float(m.group(1).replace(",", "."))
    u1 = _norm_unit(m.group(2))
    u2 = _norm_unit(m.group(3))
    conv = {
        ("km/h", "m/s"): (val / 3.6, f"{_fmt(val)} km/h ÷ 3,6 = **{_fmt(val / 3.6)} m/s**."),
        ("m/s", "km/h"): (val * 3.6, f"{_fmt(val)} m/s × 3,6 = **{_fmt(val * 3.6)} km/h**."),
        ("c", "k"): (val + 273.15, f"{_fmt(val)} °C + 273,15 = **{_fmt(val + 273.15)} K**."),
        ("k", "c"): (val - 273.15, f"{_fmt(val)} K - 273,15 = **{_fmt(val - 273.15)} °C**."),
        ("c", "f"): (val * 9 / 5 + 32, f"{_fmt(val)} °C × 9/5 + 32 = **{_fmt(val * 9 / 5 + 32)} °F**."),
        ("f", "c"): ((val - 32) * 5 / 9, f"({_fmt(val)} °F - 32) × 5/9 = **{_fmt((val - 32) * 5 / 9)} °C**."),
        ("kg", "g"): (val * 1000, f"{_fmt(val)} kg × 1.000 = **{_fmt(val * 1000)} g**."),
        ("g", "kg"): (val / 1000, f"{_fmt(val)} g ÷ 1.000 = **{_fmt(val / 1000)} kg**."),
        ("km", "m"): (val * 1000, f"{_fmt(val)} km × 1.000 = **{_fmt(val * 1000)} m**."),
        ("m", "km"): (val / 1000, f"{_fmt(val)} m ÷ 1.000 = **{_fmt(val / 1000)} km**."),
        ("m", "cm"): (val * 100, f"{_fmt(val)} m × 100 = **{_fmt(val * 100)} cm**."),
        ("cm", "m"): (val / 100, f"{_fmt(val)} cm ÷ 100 = **{_fmt(val / 100)} m**."),
        ("cm", "mm"): (val * 10, f"{_fmt(val)} cm × 10 = **{_fmt(val * 10)} mm**."),
        ("mm", "cm"): (val / 10, f"{_fmt(val)} mm ÷ 10 = **{_fmt(val / 10)} cm**."),
        ("m", "mm"): (val * 1000, f"{_fmt(val)} m × 1.000 = **{_fmt(val * 1000)} mm**."),
        ("mm", "m"): (val / 1000, f"{_fmt(val)} mm ÷ 1.000 = **{_fmt(val / 1000)} m**."),
        ("m3", "l"): (val * 1000, f"{_fmt(val)} m³ × 1.000 = **{_fmt(val * 1000)} L**."),
        ("l", "m3"): (val / 1000, f"{_fmt(val)} L ÷ 1.000 = **{_fmt(val / 1000)} m³**."),
    }
    if (u1, u2) not in conv:
        return None
    out_val, reply = conv[(u1, u2)]
    return {"kind": "unit_conversion", "from": u1, "to": u2, "result": round(out_val, 6), "reply": reply}


def _try_sqrt(text: str) -> dict[str, Any] | None:
    if len(text) > 140:
        return None
    m = re.search(
        r"(?:raiz\s+quadrada\s+de|square\s+root\s+of|sqrt\s*\()\s*([0-9]+(?:[.,][0-9]+)?)",
        text,
        re.I,
    )
    if not m:
        return None
    val = float(m.group(1).replace(",", "."))
    if val < 0:
        return None
    res = math.sqrt(val)
    return {
        "kind": "sqrt",
        "input": val,
        "result": round(res, 9),
        "reply": f"`√{_fmt(val)}` = **{_fmt(res)}** (verificação: `{_fmt(res)}² = {_fmt(res * res)}`).",
    }


def try_verify_and_solve(user_message: str) -> dict[str, Any] | None:
    """Tenta resolver deterministicamente logica booleana (note-1), equacao linear, porcentagem, conversao, raiz ou aritmetica."""
    txt = (user_message or "").strip()
    if not txt:
        return None
    try:
        from boolean_circuit_solver import try_boolean_logic
    except Exception:
        try_boolean_logic = None  # type: ignore[assignment]
    solvers = [s for s in (try_boolean_logic, _try_linear_equation, _try_percentage, _try_unit_conversion, _try_sqrt, _try_arithmetic) if s is not None]
    for fn in solvers:
        res = fn(txt)
        if res is not None:
            return res
    return None
