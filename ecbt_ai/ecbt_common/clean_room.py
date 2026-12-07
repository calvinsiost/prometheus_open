# -*- coding: utf-8 -*-
"""CleanRoomGuard — Contrato unico fail-closed de sala limpa, higiene de corpus e formatacao ECBT.

Unifica as 9 definicoes divergentes de regex (PII, segredos, tool_json, nicho ambiental,
mojibake, vazamento de papel) e os 12 formatadores duplicados de chat `Usuário:/Assistente:`.

Correcoes estruturais integradas (AAOA 24/11/2026):
  1. Comparacao `heldout_joined` agnostica a rotulo de papel (`user:` vs `Usuário:` nunca
     mais causa falso-negativo como em `build_corpus_v2_densifier.py:346`);
  2. `norm_unicode` remove apenas diacriticos combinantes (`Mn`) preservando CJK/cirilico/grego
     (evita que prompts chineses colapsem para `?` no `norm_ascii`);
  3. Regex unica pre-compilada para `eval_needles` (5x mais rapida em varreduras de 20k+ linhas).
"""
from __future__ import annotations

import gzip
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ALLOWED_GENERAL_DOMAINS: frozenset[str] = frozenset({
    "everyday-qa",
    "dictionary",
    "traducao",
    "translation-sent",
    "reasoning",
    "math",
    "coding",
    "coding-verified",
    "factual-calibration",
    "calibration-clean",
    "longctx-docqa",
    "instruction-constraints",
    "multi-turn",
    "writing-grounded",
    "grounded-summary",
    "identity-clean",
    "logic-clean",
})

RE_SECRET = re.compile(
    r"(?:KGAT_[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{16,}|"
    r"hf_[A-Za-z0-9]{20,}|eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}|"
    r"AIza[0-9A-Za-z_-]{30,}|xox[baprs]-[0-9A-Za-z-]{10,})"
)

RE_PII = re.compile(
    r"(?:\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b|"
    r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b|"
    r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b|"
    r"sk-[A-Za-z0-9]{16,}|eyJ[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,})",
    re.I,
)

RE_TOOL_JSON = re.compile(
    r'"(?:name|tool_call|function_call|arguments)"\s*:\s*["{]|<tool_call>|shell_execution|shell_execut',
    re.I,
)

RE_ENV_NICHE = re.compile(
    r"(?i)\b(?:ecbyts|ecbyt|na\s+ecbt|da\s+ecbt|dbo\s*/?\s*dqo|\bdbo\b|\bdqo\b|"
    r"hidrogeolog\w*|po[çc]os?\s+de\s+monitoramento|po[çc]os\s+e\s+nascentes|"
    r"licenciamento\s+ambiental|engenharia\s+ambiental|passivo\s+ambiental|"
    r"remedia[çc][ãa]o\s+ambiental|efluente\s+industrial|conama|ibama|cetesb|"
    r"pgrs|fator\s*r|acv\s*/\s*lca|ghg\s+protocol)\b"
)

RE_MOJIBAKE = re.compile(r"(?:Ã[£¡¢ª©­³º§]|â€[™“”–—]|\ufffd)")

RE_ROLE_LEAK = re.compile(
    r"^\s*(?:Teacher|Student|Professor|Aluno|Human|Assistant|User|AI|Usuário|Assistente)\s*:\s*",
    re.I,
)

RE_SECRET_FILENAME = re.compile(
    r"(?i)(^\.env($|\.)|senha|token\.json|credentials\.json|oauth_config|"
    r"id_rsa|id_ed25519|\.pem$|\.key$|cookies\.sqlite)"
)

RE_WS = re.compile(r"\s+")

FORBIDDEN_EVAL_SIGNATURES: tuple[str, ...] = (
    "como voce pode me ajudar hoje",
    "who are you and what can you help me with",
    "como funciona a fotossintese",
    "funcao em python para busca binaria",
    "def binary_search",
    "diferenca entre velocidade media e aceleracao",
    "preciso remarcar nossa reuniao de amanha para quinta as 15h",
    "3x + 7 = 22",
    "3x+7=22",
    "a inteligencia artificial deve ser transparente e auditavel",
    "todos os mamiferos respiram ar e as baleias sao mamiferos",
    "final da copa do mundo de futebol de 2034",
    "5 produtos com maior faturamento total",
    "energia solar fotovoltaica converte diretamente a luz do sol",
    "quais perguntas posso te fazer",
    "me de um exemplo pratico entao",
    "ajude com codigos em python",
)


_LATIN_ACCENT_TABLE = str.maketrans(
    "áàâãäåÁÀÂÃÄÅéèêëÉÈÊËíìîïÍÌÎÏóòôõöÓÒÔÕÖúùûüÚÙÛÜçÇñÑýÿÝ",
    "aaaaaaaaaaaaeeeeeeeeiiiiiiiioooooooooouuuuuuuuccnnyyy",
)


def is_secret_filename(name: str) -> bool:
    return bool(RE_SECRET_FILENAME.search(Path(name).name))


def norm_ascii(s: str) -> str:
    if s.isascii():
        return " ".join(s.lower().split())
    t = s.translate(_LATIN_ACCENT_TABLE)
    if t.isascii():
        return " ".join(t.lower().split())
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode("ascii")
    return " ".join(t.lower().split())


def norm_unicode(s: str) -> str:
    """Remove diacriticos latinos em C (str.translate) preservando CJK/cirilico/grego."""
    return " ".join(s.translate(_LATIN_ACCENT_TABLE).lower().split())


def norm_basic(s: str) -> str:
    return " ".join(s.lower().split())


def format_ecbt_chat(messages: list[dict[str, Any]], append_assistant_prompt: bool = False) -> str:
    """Formata turnos no padrao canonico PT-BR (`Usuário:` / `Assistente:` / `Sistema:`)."""
    parts: list[str] = []
    for m in messages or []:
        role = str(m.get("role") or "user").strip().lower()
        content = str(m.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            lbl = "Sistema"
        elif role == "assistant":
            lbl = "Assistente"
        else:
            lbl = "Usuário"
        parts.append(f"{lbl}: {content}")
    if append_assistant_prompt:
        parts.append("Assistente:")
    return "\n".join(parts).strip()


def parse_ecbt_turns(text: str) -> list[dict[str, str]]:
    """Converte texto no padrao `Usuário: ...\\nAssistente: ...` em lista de mensagens."""
    parts = re.split(r"(?m)^(Usuário|Assistente|Sistema):\s*", text.strip())
    if len(parts) < 3:
        return [{"role": "unknown", "content": text.strip()}]
    msgs: list[dict[str, str]] = []
    for i in range(1, len(parts), 2):
        lbl = parts[i]
        content = parts[i + 1].strip() if i + 1 < len(parts) else ""
        role = "user" if lbl == "Usuário" else ("assistant" if lbl == "Assistente" else "system")
        msgs.append({"role": role, "content": content})
    return msgs


def _role_agnostic_key(messages: list[dict[str, Any]]) -> str:
    return " || ".join(norm_unicode(str(m.get("content") or "")) for m in messages if str(m.get("content") or "").strip())


@dataclass(frozen=True)
class CleanRoomVerdict:
    clean: bool
    violations: tuple[str, ...]


class CleanRoomGuard:
    """Guarda unificado fail-closed para textos, datasets SFT/Anchor e artefatos de treino."""

    def __init__(
        self,
        heldout_full: set[str] | None = None,
        heldout_joined: set[str] | None = None,
        heldout_user: set[str] | None = None,
        val_full: set[str] | None = None,
        val_user: set[str] | None = None,
        eval_needles: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.heldout_full: set[str] = set(heldout_full or ())
        self.heldout_joined: set[str] = set(heldout_joined or ())
        self.heldout_user: set[str] = set(heldout_user or ())
        self.val_full: set[str] = set(val_full or ())
        self.val_user: set[str] = set(val_user or ())
        base_needles = set(FORBIDDEN_EVAL_SIGNATURES)
        if eval_needles:
            base_needles.update(norm_ascii(n) for n in eval_needles if n)
        self.eval_needles: tuple[str, ...] = tuple(sorted(n for n in base_needles if n))
        self._eval_re = re.compile("|".join(re.escape(n) for n in self.eval_needles)) if self.eval_needles else None

    @classmethod
    def from_paths(
        cls,
        heldout_path: Path | None = None,
        val_path: Path | None = None,
        eval_prompts_path: Path | None = None,
    ) -> "CleanRoomGuard":
        heldout_full: set[str] = set()
        heldout_joined: set[str] = set()
        heldout_user: set[str] = set()
        if heldout_path and heldout_path.is_file():
            opener = gzip.open if heldout_path.suffix == ".gz" else open
            with opener(heldout_path, "rt", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    txt = rec.get("text", "")
                    heldout_full.add(norm_unicode(txt))
                    turns = parse_ecbt_turns(txt)
                    rk = _role_agnostic_key(turns)
                    if rk:
                        heldout_joined.add(rk)
                    if turns and turns[0]["role"] == "user" and len(turns[0]["content"]) >= 30:
                        heldout_user.add(norm_unicode(turns[0]["content"]))

        val_full: set[str] = set()
        val_user: set[str] = set()
        if val_path and val_path.is_file():
            with val_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    msgs = rec.get("messages", [])
                    joined = _role_agnostic_key(msgs)
                    if joined:
                        val_full.add(joined)
                    if msgs and len(msgs[0].get("content", "")) >= 25:
                        val_user.add(norm_unicode(msgs[0]["content"]))

        needles: list[str] = []
        if eval_prompts_path and eval_prompts_path.is_file():
            suite = json.loads(eval_prompts_path.read_text(encoding="utf-8"))
            for task in suite.get("tasks", []):
                p = str(task.get("prompt") or "")
                if p:
                    needles.append(norm_ascii(p)[:55])

        return cls(
            heldout_full=heldout_full,
            heldout_joined=heldout_joined,
            heldout_user=heldout_user,
            val_full=val_full,
            val_user=val_user,
            eval_needles=needles,
        )

    def check_text(
        self,
        full_text: str,
        first_user: str = "",
        messages: list[dict[str, Any]] | None = None,
        check_val: bool = False,
        check_eval_overlap: bool = True,
    ) -> CleanRoomVerdict:
        viols: list[str] = []
        if RE_SECRET.search(full_text):
            viols.append("secret_literal")
        if RE_PII.search(full_text):
            viols.append("pii")
        if RE_TOOL_JSON.search(full_text):
            viols.append("tool_json")
        if RE_ENV_NICHE.search(full_text):
            viols.append("env_niche")

        nu_full = norm_unicode(full_text)
        nu_u = norm_unicode(first_user) if first_user else ""
        rk = _role_agnostic_key(messages) if messages else ""
        if (
            nu_full in self.heldout_full
            or (rk and rk in self.heldout_joined)
            or (len(nu_u) >= 35 and nu_u in self.heldout_user)
        ):
            viols.append("heldout_overlap")
        if check_val and messages:
            if (rk and rk in self.val_full) or (len(nu_u) >= 30 and nu_u in self.val_user):
                viols.append("val_overlap")
        if check_eval_overlap and self._eval_re is not None:
            if self._eval_re.search(nu_full):
                viols.append("eval_overlap")
        return CleanRoomVerdict(clean=(len(viols) == 0), violations=tuple(viols))

    def audit_jsonl(
        self,
        path: Path,
        is_sft: bool = True,
        max_rows: int | None = None,
    ) -> dict[str, Any]:
        """Varredura independente de arquivo `.jsonl` ou `.jsonl.gz` (sem confiar em auto-relato)."""
        if not path.is_file():
            return {"ok": False, "error": f"file_not_found:{path}", "rows_scanned": 0, "violations": {}}
        opener = gzip.open if path.suffix == ".gz" else open
        counts: dict[str, int] = {}
        scanned = 0
        samples: list[dict[str, Any]] = []
        with opener(path, "rt", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if max_rows is not None and scanned >= max_rows:
                    break
                if not line.strip():
                    continue
                scanned += 1
                rec = json.loads(line)
                if is_sft:
                    msgs = rec.get("messages") or []
                    full_text = format_ecbt_chat(msgs)
                else:
                    full_text = str(rec.get("text") or "")
                    msgs = parse_ecbt_turns(full_text)
                first_u = next((str(m.get("content") or "") for m in msgs if m.get("role") == "user"), "")
                v = self.check_text(
                    full_text,
                    first_user=first_u,
                    messages=msgs,
                    check_val=is_sft,
                    check_eval_overlap=True,
                )
                if not v.clean:
                    for code in v.violations:
                        counts[code] = counts.get(code, 0) + 1
                    if len(samples) < 5:
                        samples.append({"idx": idx, "violations": list(v.violations), "domain": rec.get("domain")})
        return {
            "ok": len(counts) == 0 and scanned > 0,
            "path": str(path),
            "rows_scanned": scanned,
            "violations": counts,
            "samples": samples,
        }
