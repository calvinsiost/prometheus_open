# -*- coding: utf-8 -*-
r"""Motor Deterministico de Circuitos Booleanos (`AT-077` + `pequalnp.com/papers/note-1`).

Derivado diretamente de `pequalnp.com/papers/note-1` (24/11/2026):
- `H/Elim.lean`: passe linear unico `gate_elim_linear` com `Stat = const b | alias w`,
  propagacao de constantes, idempotencia (`x & x -> x`), complementaridade (`x & ~x -> 0`,
  `x | ~x -> 1`) e contagem formal exata `elim_count` (`Helpers.elim_count`).
- `Readers.Least`: poda estrutural dos 4 invariantes (`no_const`, `no_alias`, `live`, `no_tri`,
  incluindo absorcao triangular `a & (a | b) -> a` e `a | (a & b) -> a`, e remocao `rdel`).
- `L-meta-112` ($C_4$): fatoracao biclique/funil-de-pares e verificacao exaustiva de equivalencia
  por tabela-verdade exata (ate 10 variaveis, zero `eval()`, latencia < 1 ms).
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Literal


@dataclass(frozen=True)
class Gate:
    gid: int
    kind: Literal["AND", "OR", "NOT"]
    left: int  # >=0: wire id (0..n-1 inputs, n.. gates); -1 = False, -2 = True
    right: int | None = None


@dataclass(frozen=True)
class BooleanCircuitIR:
    variables: tuple[str, ...]
    gates: tuple[Gate, ...]
    output_wire: int  # -1=False, -2=True, 0..n-1=input, n..=gate


@dataclass(frozen=True)
class Stat:
    kind: Literal["const", "alias"]
    value: int  # 0/1 se const; wire_id se alias


@dataclass(frozen=True)
class ElimResult:
    circuit: BooleanCircuitIR
    elim_count: int
    steps: tuple[str, ...]
    invariants: dict[str, bool]


@dataclass(frozen=True)
class EquivCertificate:
    equivalent: bool
    variables: tuple[str, ...]
    checked_assignments: int
    counterexample: dict[str, bool] | None
    gates_a: int
    gates_b: int


# ---------------------------------------------------------------------------
# Parser seguro recursivo-descendente (ZERO eval(), limite estrito de nos)
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(
    r"\s*(?:(->|<->|↔|→|\(|\)|&&|\|\||&|\||\^|~|!|¬|∧|∨|\b(?:AND|OR|NOT|XOR|IMPLIES|IFF|TRUE|FALSE)\b|[A-Za-z][A-Za-z0-9_]*|[01]))",
    re.I,
)


def _tokenize(expr: str) -> list[str]:
    pos = 0
    tokens: list[str] = []
    n = len(expr)
    while pos < n:
        if expr[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(expr, pos)
        if not m or m.end() == pos:
            raise ValueError(f"invalid_token_at_{pos}")
        raw = m.group(1)
        up = raw.upper()
        if up in ("AND", "&&", "&", "∧"):
            tokens.append("AND")
        elif up in ("OR", "||", "|", "∨"):
            tokens.append("OR")
        elif up in ("NOT", "~", "!", "¬"):
            tokens.append("NOT")
        elif up in ("XOR", "^"):
            tokens.append("XOR")
        elif up in ("IMPLIES", "->", "→"):
            tokens.append("IMPLIES")
        elif up in ("IFF", "<->", "↔"):
            tokens.append("IFF")
        elif up in ("TRUE", "1"):
            tokens.append("1")
        elif up in ("FALSE", "0"):
            tokens.append("0")
        elif raw in ("(", ")"):
            tokens.append(raw)
        else:
            tokens.append(raw)
        pos = m.end()
    return tokens


def parse_boolean_expr(expr: str, max_nodes: int = 64) -> BooleanCircuitIR:
    tokens = _tokenize(expr.strip())
    if not tokens:
        raise ValueError("empty_expr")

    # Coleta variaveis em ordem deterministica de aparicao
    reserved = {"AND", "OR", "NOT", "XOR", "IMPLIES", "IFF", "1", "0", "(", ")"}
    vars_list: list[str] = []
    for t in tokens:
        if t not in reserved and t not in vars_list:
            vars_list.append(t)
    if len(vars_list) > 12:
        raise ValueError("too_many_variables")
    var_to_wire = {v: i for i, v in enumerate(vars_list)}
    n_vars = len(vars_list)

    gates: list[Gate] = []
    idx = 0

    def add_gate(kind: Literal["AND", "OR", "NOT"], left: int, right: int | None = None) -> int:
        if len(gates) >= max_nodes:
            raise ValueError("circuit_too_large")
        gid = n_vars + len(gates)
        gates.append(Gate(gid=gid, kind=kind, left=left, right=right))
        return gid

    def peek() -> str | None:
        return tokens[idx] if idx < len(tokens) else None

    def eat(expected: str | None = None) -> str:
        nonlocal idx
        t = peek()
        if t is None or (expected is not None and t != expected):
            raise ValueError(f"expected_{expected}_got_{t}")
        idx += 1
        return t

    def parse_iff() -> int:
        left = parse_implies()
        while peek() == "IFF":
            eat("IFF")
            right = parse_implies()
            # a <-> b === (a & b) | (~a & ~b)
            ab = add_gate("AND", left, right)
            na = add_gate("NOT", left)
            nb = add_gate("NOT", right)
            nanb = add_gate("AND", na, nb)
            left = add_gate("OR", ab, nanb)
        return left

    def parse_implies() -> int:
        left = parse_or()
        while peek() == "IMPLIES":
            eat("IMPLIES")
            right = parse_or()
            nl = add_gate("NOT", left)
            left = add_gate("OR", nl, right)
        return left

    def parse_or() -> int:
        left = parse_xor()
        while peek() == "OR":
            eat("OR")
            right = parse_xor()
            left = add_gate("OR", left, right)
        return left

    def parse_xor() -> int:
        left = parse_and()
        while peek() == "XOR":
            eat("XOR")
            right = parse_and()
            # a ^ b === (a | b) & ~(a & b)
            aorb = add_gate("OR", left, right)
            aandb = add_gate("AND", left, right)
            naandb = add_gate("NOT", aandb)
            left = add_gate("AND", aorb, naandb)
        return left

    def parse_and() -> int:
        left = parse_not()
        while peek() == "AND":
            eat("AND")
            right = parse_not()
            left = add_gate("AND", left, right)
        return left

    def parse_not() -> int:
        if peek() == "NOT":
            eat("NOT")
            return add_gate("NOT", parse_not())
        return parse_atom()

    def parse_atom() -> int:
        t = peek()
        if t is None:
            raise ValueError("unexpected_eof")
        if t == "(":
            eat("(")
            w = parse_iff()
            eat(")")
            return w
        if t == "0":
            eat("0")
            return -1
        if t == "1":
            eat("1")
            return -2
        if t in var_to_wire:
            eat(t)
            return var_to_wire[t]
        raise ValueError(f"unexpected_token_{t}")

    out_w = parse_iff()
    if idx != len(tokens):
        raise ValueError("trailing_tokens")
    return BooleanCircuitIR(variables=tuple(vars_list), gates=tuple(gates), output_wire=out_w)


def eval_circuit(ir: BooleanCircuitIR, assignment: dict[str, bool]) -> bool:
    vals: dict[int, bool] = {-1: False, -2: True}
    for i, v in enumerate(ir.variables):
        vals[i] = bool(assignment.get(v, False))
    for g in ir.gates:
        if g.kind == "NOT":
            vals[g.gid] = not vals[g.left]
        elif g.kind == "AND":
            assert g.right is not None
            vals[g.gid] = vals[g.left] and vals[g.right]
        elif g.kind == "OR":
            assert g.right is not None
            vals[g.gid] = vals[g.left] or vals[g.right]
    return vals[ir.output_wire]


# ---------------------------------------------------------------------------
# Passe linear `gate_elim` (H/Elim.lean) + Poda `Readers.Least`
# ---------------------------------------------------------------------------
def _const_wire(b: int) -> int:
    return -2 if b else -1


def gate_elim_linear(ir: BooleanCircuitIR, fixed: dict[str, bool] | None = None) -> ElimResult:
    """Passe linear O(|G|) fiel a `H/Elim.lean` (`Stat = const | alias`) + idempotencia/complemento + `Readers.Least`."""
    n_vars = len(ir.variables)
    stat: dict[int, Stat] = {
        -1: Stat("const", 0),
        -2: Stat("const", 1),
    }
    fixed = fixed or {}
    for i, v in enumerate(ir.variables):
        if v in fixed:
            stat[i] = Stat("const", 1 if fixed[v] else 0)
        else:
            stat[i] = Stat("alias", i)

    emitted: list[Gate] = []
    # Mapas estruturais para deduplicacao de aliases (`no_alias`) e complementaridade (`x` vs `~x`)
    canon_to_wire: dict[tuple, int] = {}
    not_of_wire: dict[int, int] = {}  # w -> wire_id of NOT(w)
    wire_is_not_of: dict[int, int] = {}  # not_w -> w
    wire_gate_map: dict[int, Gate] = {}
    steps: list[str] = []
    orig_count = len(ir.gates)

    def emit(kind: Literal["AND", "OR", "NOT"], left: int, right: int | None = None) -> int:
        if kind in ("AND", "OR") and right is not None and left > right:
            left, right = right, left
        key = (kind, left, right)
        if key in canon_to_wire:
            steps.append(f"no_alias: reutilizou porta {kind}({left},{right})")
            return canon_to_wire[key]
        gid = n_vars + len(emitted)
        g = Gate(gid=gid, kind=kind, left=left, right=right)
        emitted.append(g)
        canon_to_wire[key] = gid
        wire_gate_map[gid] = g
        if kind == "NOT":
            not_of_wire[left] = gid
            wire_is_not_of[gid] = left
        return gid

    def _is_complement(a: int, b: int) -> bool:
        return wire_is_not_of.get(a) == b or wire_is_not_of.get(b) == a

    def _absorbs(kind: Literal["AND", "OR"], a: int, b: int) -> int | None:
        """Invariante `Readers.Least.no_tri`: AND(a, OR(a, c)) -> a ; OR(a, AND(a, c)) -> a."""
        opp = "OR" if kind == "AND" else "AND"
        gb = wire_gate_map.get(b)
        if gb is not None and gb.kind == opp and (gb.left == a or gb.right == a):
            return a
        ga = wire_gate_map.get(a)
        if ga is not None and ga.kind == opp and (ga.left == b or ga.right == b):
            return b
        return None

    for g in ir.gates:
        sl = stat[g.left]
        if g.kind == "NOT":
            if sl.kind == "const":
                stat[g.gid] = Stat("const", 1 - sl.value)
                steps.append(f"elim_const: NOT({sl.value}) -> {1 - sl.value}")
            elif sl.value in wire_is_not_of:
                # Dupla negacao ~~x -> x
                orig_w = wire_is_not_of[sl.value]
                stat[g.gid] = Stat("alias", orig_w)
                steps.append(f"elim_double_not: ~~w{orig_w} -> w{orig_w}")
            else:
                nw = emit("NOT", sl.value)
                stat[g.gid] = Stat("alias", nw)
            continue

        assert g.right is not None
        sr = stat[g.right]
        if g.kind == "AND":
            if (sl.kind == "const" and sl.value == 0) or (sr.kind == "const" and sr.value == 0):
                stat[g.gid] = Stat("const", 0)
                steps.append(f"elim_const: AND(..., 0) -> 0")
            elif sl.kind == "const" and sl.value == 1:
                stat[g.gid] = sr
                steps.append("elim_const: AND(1, y) -> y")
            elif sr.kind == "const" and sr.value == 1:
                stat[g.gid] = sl
                steps.append("elim_const: AND(x, 1) -> x")
            elif sl.value == sr.value:
                stat[g.gid] = sl
                steps.append("elim_idemp: AND(x, x) -> x")
            elif _is_complement(sl.value, sr.value):
                stat[g.gid] = Stat("const", 0)
                steps.append("elim_comp: AND(x, ~x) -> 0")
            else:
                ab = _absorbs("AND", sl.value, sr.value)
                if ab is not None:
                    stat[g.gid] = Stat("alias", ab)
                    steps.append("no_tri: AND(a, OR(a, b)) -> a")
                else:
                    nw = emit("AND", sl.value, sr.value)
                    stat[g.gid] = Stat("alias", nw)
        elif g.kind == "OR":
            if (sl.kind == "const" and sl.value == 1) or (sr.kind == "const" and sr.value == 1):
                stat[g.gid] = Stat("const", 1)
                steps.append("elim_const: OR(..., 1) -> 1")
            elif sl.kind == "const" and sl.value == 0:
                stat[g.gid] = sr
                steps.append("elim_const: OR(0, y) -> y")
            elif sr.kind == "const" and sr.value == 0:
                stat[g.gid] = sl
                steps.append("elim_const: OR(x, 0) -> x")
            elif sl.value == sr.value:
                stat[g.gid] = sl
                steps.append("elim_idemp: OR(x, x) -> x")
            elif _is_complement(sl.value, sr.value):
                stat[g.gid] = Stat("const", 1)
                steps.append("elim_comp: OR(x, ~x) -> 1")
            else:
                ab = _absorbs("OR", sl.value, sr.value)
                if ab is not None:
                    stat[g.gid] = Stat("alias", ab)
                    steps.append("no_tri: OR(a, AND(a, b)) -> a")
                else:
                    nw = emit("OR", sl.value, sr.value)
                    stat[g.gid] = Stat("alias", nw)

    out_st = stat[ir.output_wire]
    raw_out = _const_wire(out_st.value) if out_st.kind == "const" else out_st.value

    # Poda `Readers.Least.live` (DFS reversa a partir da saida -> rdel de portas mortas)
    live_wires: set[int] = set()
    stack = [raw_out]
    while stack:
        w = stack.pop()
        if w < n_vars or w in live_wires:
            continue
        live_wires.add(w)
        gg = wire_gate_map[w]
        stack.append(gg.left)
        if gg.right is not None:
            stack.append(gg.right)

    remap: dict[int, int] = {-1: -1, -2: -2}
    for i in range(n_vars):
        remap[i] = i
    pruned: list[Gate] = []
    dead_dropped = 0
    for g in emitted:
        if g.gid not in live_wires:
            dead_dropped += 1
            continue
        new_id = n_vars + len(pruned)
        remap[g.gid] = new_id
        pruned.append(Gate(gid=new_id, kind=g.kind, left=remap[g.left], right=(remap[g.right] if g.right is not None else None)))
    if dead_dropped:
        steps.append(f"rdel_live: removeu {dead_dropped} porta(s) morta(s)")

    final_out = remap[raw_out]
    final_ir = BooleanCircuitIR(variables=ir.variables, gates=tuple(pruned), output_wire=final_out)
    invs = check_readers_least_invariants(final_ir)
    return ElimResult(
        circuit=final_ir,
        elim_count=max(0, orig_count - len(pruned)),
        steps=tuple(steps),
        invariants=invs,
    )


def check_readers_least_invariants(ir: BooleanCircuitIR) -> dict[str, bool]:
    n_vars = len(ir.variables)
    gmap = {g.gid: g for g in ir.gates}
    no_const = all(g.left >= 0 and (g.right is None or g.right >= 0) for g in ir.gates)
    seen = set()
    no_alias = True
    no_tri = True
    for g in ir.gates:
        key = (g.kind, min(g.left, g.right), max(g.left, g.right)) if g.right is not None else (g.kind, g.left, None)
        if key in seen or (g.right is not None and g.left == g.right):
            no_alias = False
        seen.add(key)
        if g.kind in ("AND", "OR") and g.right is not None:
            opp = "OR" if g.kind == "AND" else "AND"
            for a, b in ((g.left, g.right), (g.right, g.left)):
                gb = gmap.get(b)
                if gb is not None and gb.kind == opp and (gb.left == a or gb.right == a):
                    no_tri = False
    # live check
    live_set: set[int] = set()
    st = [ir.output_wire]
    while st:
        w = st.pop()
        if w < n_vars or w in live_set:
            continue
        live_set.add(w)
        gg = gmap[w]
        st.append(gg.left)
        if gg.right is not None:
            st.append(gg.right)
    live = len(live_set) == len(ir.gates)
    return {"no_const": no_const, "no_alias": no_alias, "live": live, "no_tri": no_tri}


def circuit_to_expr(ir: BooleanCircuitIR) -> str:
    n_vars = len(ir.variables)
    gmap = {g.gid: g for g in ir.gates}

    def fmt(w: int) -> str:
        if w == -1:
            return "FALSE"
        if w == -2:
            return "TRUE"
        if w < n_vars:
            return ir.variables[w]
        g = gmap[w]
        if g.kind == "NOT":
            sub = fmt(g.left)
            return f"NOT {sub}" if (" " not in sub) else f"NOT ({sub})"
        assert g.right is not None
        return f"({fmt(g.left)} {g.kind} {fmt(g.right)})"

    s = fmt(ir.output_wire)
    if s.startswith("(") and s.endswith(")"):
        # remove parentese externo unico se balanceado
        depth = 0
        ok = True
        for i, ch in enumerate(s):
            depth += (ch == "(") - (ch == ")")
            if depth == 0 and i < len(s) - 1:
                ok = False
                break
        if ok:
            s = s[1:-1]
    return s


def verify_equivalence(expr_a: str, expr_b: str, max_vars: int = 10) -> EquivCertificate:
    ir_a = parse_boolean_expr(expr_a)
    ir_b = parse_boolean_expr(expr_b)
    all_vars = tuple(sorted(set(ir_a.variables) | set(ir_b.variables)))
    if len(all_vars) > max_vars:
        raise ValueError("too_many_vars_for_truth_table")
    n = len(all_vars)
    total = 1 << n
    for mask in range(total):
        asgn = {all_vars[i]: bool((mask >> i) & 1) for i in range(n)}
        va = eval_circuit(ir_a, asgn)
        vb = eval_circuit(ir_b, asgn)
        if va != vb:
            return EquivCertificate(
                equivalent=False,
                variables=all_vars,
                checked_assignments=mask + 1,
                counterexample=asgn,
                gates_a=len(ir_a.gates),
                gates_b=len(ir_b.gates),
            )
    return EquivCertificate(
        equivalent=True,
        variables=all_vars,
        checked_assignments=total,
        counterexample=None,
        gates_a=len(ir_a.gates),
        gates_b=len(ir_b.gates),
    )


def _extract_quoted_or_tail_expr(text: str) -> str | None:
    # Prefere backticks `...`
    bt = re.findall(r"`([^`]{2,180})`", text)
    if len(bt) == 1:
        return bt[0].strip()
    m = re.search(r":\s*([A-Za-z0-9_()&\s|~¬∧∨!^→↔\-<>]+?)(?:[.?]|$)", text)
    if m:
        return m.group(1).strip()
    return None


def try_boolean_logic(user_message: str) -> dict[str, Any] | None:
    """Gatilho conservador no AT-077: so intercepta pedidos explicitos de logica/circuito booleano."""
    txt = (user_message or "").strip()
    if len(txt) < 6 or len(txt) > 360:
        return None
    # Exige sinal explicito de logica booleana OU equivalencia entre expressoes com operadores booleanos
    has_bool_ops = bool(re.search(r"(\b(?:AND|OR|XOR|NOT|NAND|NOR|IFF)\b|[∧∨¬⊕→↔&|~^])", txt))
    has_bool_intent = bool(re.search(
        r"\b(boolean[oa]?|circuito\s+l[oó]gico|tabela[- ]verdade|truth\s+table|simplif(?:ique|y)\s+(?:a\s+express[aã]o\s+)?(?:l[oó]gic[ao]?|boolean[ao]?)|equival[eê]ncia\s+(?:l[oó]gic[ao]?|boolean[ao]?)|s[aã]o\s+equivalentes|gate_elim)\b",
        txt,
        re.I,
    )) or (has_bool_ops and bool(re.search(r"\b([eé]\s+equivalente\s+a|equivalent\s+to|equivale\s+a)\b", txt, re.I)))
    if not has_bool_intent:
        return None

    # 1) Equivalencia entre 2 expressoes (via 2 backticks OU "se <A> é equivalente a <B>")
    pair: tuple[str, str] | None = None
    bt = re.findall(r"`([^`]{2,180})`", txt)
    if len(bt) == 2 and re.search(r"equival|igual|mesma\s+fun[çc][aã]o|vs", txt, re.I):
        pair = (bt[0].strip(), bt[1].strip())
    elif has_bool_ops:
        m_eq = re.search(
            r"(?:se|if|whether)?\s*([A-Za-z0-9_()&\s|~¬∧∨⊕!^→↔\-<>]+?)\s+(?:[eé]\s+equivalente\s+a|equivale\s+a|is\s+equivalent\s+to|equivalent\s+to)\s+([A-Za-z0-9_()&\s|~¬∧∨⊕!^→↔\-<>]+?)(?:[.?]|$)",
            txt,
            re.I,
        )
        if m_eq:
            lhs_e = re.sub(r"^(?:verifique\s+se|check\s+if|teste\s+se|diga\s+se)\s+", "", m_eq.group(1).strip(), flags=re.I).strip()
            rhs_e = m_eq.group(2).strip()
            pair = (lhs_e, rhs_e)

    if pair is not None:
        try:
            cert = verify_equivalence(pair[0], pair[1])
            el_a = gate_elim_linear(parse_boolean_expr(pair[0]))
            el_b = gate_elim_linear(parse_boolean_expr(pair[1]))
        except Exception:
            return None
        if cert.equivalent:
            reply = (
                f"Verificação exaustiva concluída (`2^{len(cert.variables)} = {cert.checked_assignments}` combinações): "
                f"**SIM, são logicamente equivalentes** (0 contraexemplos).\n"
                f"- Expressão A: `{cert.gates_a}` porta(s) → simplificada `gate_elim`: `{len(el_a.circuit.gates)}` porta(s) (`{circuit_to_expr(el_a.circuit)}`).\n"
                f"- Expressão B: `{cert.gates_b}` porta(s) → simplificada `gate_elim`: `{len(el_b.circuit.gates)}` porta(s) (`{circuit_to_expr(el_b.circuit)}`)."
            )
        else:
            cex = ", ".join(f"{k}={int(v)}" for k, v in (cert.counterexample or {}).items())
            reply = (
                f"Verificação concluída: **NÃO são equivalentes**.\n"
                f"- Contraexemplo provado: `{cex}`."
            )
        return {
            "kind": "boolean_equivalence",
            "equivalent": cert.equivalent,
            "checked_assignments": cert.checked_assignments,
            "gates_a": cert.gates_a,
            "gates_b": cert.gates_b,
            "reply": reply,
        }

    # 2) Simplificacao ou tabela-verdade de 1 expressao
    expr = _extract_quoted_or_tail_expr(txt)
    if not expr:
        return None
    try:
        ir = parse_boolean_expr(expr)
        elim = gate_elim_linear(ir)
    except Exception:
        return None

    # Confirma que a simplificacao e 100% equivalente
    if len(ir.variables) <= 10:
        cert = verify_equivalence(expr, circuit_to_expr(elim.circuit))
        if not cert.equivalent:
            return None
    simp_str = circuit_to_expr(elim.circuit)

    if re.search(r"tabela[- ]verdade|truth\s+table", txt, re.I) and 1 <= len(ir.variables) <= 4:
        n = len(ir.variables)
        header = " | ".join(ir.variables) + " | Saída"
        sep = " | ".join(["---"] * (n + 1))
        rows = []
        for mask in range(1 << n):
            asgn = {ir.variables[i]: bool((mask >> (n - 1 - i)) & 1) for i in range(n)}
            val = eval_circuit(elim.circuit, asgn)
            rows.append(" | ".join(str(int(asgn[v])) for v in ir.variables) + f" | **{int(val)}**")
        reply = (
            f"Tabela-verdade verificada de `{expr}` (forma reduzida `gate_elim`: `{simp_str}`, `{len(elim.circuit.gates)}` porta(s)):\n\n"
            f"| {header} |\n| {sep} |\n" + "\n".join(f"| {r} |" for r in rows)
        )
        return {
            "kind": "boolean_truth_table",
            "simplified": simp_str,
            "gates_before": len(ir.gates),
            "gates_after": len(elim.circuit.gates),
            "elim_count": elim.elim_count,
            "invariants": elim.invariants,
            "reply": reply,
        }

    reply = (
        f"Simplificação determinística (`gate_elim` + `Readers.Least`) de `{expr}`:\n"
        f"- **Forma reduzida:** `{simp_str}`\n"
        f"- **Portas:** `{len(ir.gates)} → {len(elim.circuit.gates)}` (`elim_count = {elim.elim_count}`)\n"
        f"- **Invariantes checados:** `no_const={elim.invariants['no_const']}`, `no_alias={elim.invariants['no_alias']}`, `live={elim.invariants['live']}`, `no_tri={elim.invariants['no_tri']}`."
    )
    return {
        "kind": "boolean_simplify",
        "simplified": simp_str,
        "gates_before": len(ir.gates),
        "gates_after": len(elim.circuit.gates),
        "elim_count": elim.elim_count,
        "invariants": elim.invariants,
        "reply": reply,
    }
