# -*- coding: utf-8 -*-
"""ReceiptWriter & verificadores criptograficos SHA-256 (UTF-8 sem BOM, escrita atomica)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

BRT = timezone(timedelta(hours=-3))


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_16(path: Path) -> str:
    return sha256_file(path)[:16]


def digest_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ReceiptVerification:
    ok: bool
    path: str
    schema: str
    file_sha256_16: str
    missing_keys: tuple[str, ...]
    error: str | None = None


def verify_artifact_sha(path: Path, expected_sha: str) -> dict[str, Any]:
    """Valida existencia e SHA-256 (prefixo 16 ou completo 64 chars) de um artefato em disco."""
    if not path.is_file():
        return {"ok": False, "path": str(path), "reason": "missing_file"}
    exp = (expected_sha or "").strip().lower()
    if len(exp) < 8:
        return {"ok": False, "path": str(path), "reason": "invalid_expected_sha"}
    actual = sha256_file(path)
    matched = actual.startswith(exp) if len(exp) < 64 else (actual == exp)
    return {
        "ok": matched,
        "path": str(path),
        "size_mb": round(path.stat().st_size / 1e6, 3),
        "expected_sha": exp,
        "actual_sha16": actual[:16],
        "actual_sha256": actual,
        "reason": None if matched else f"sha_mismatch:{actual[:16]}!={exp[:16]}",
    }


def verify_receipt_file(
    path: Path,
    expected_schema_prefix: str | None = None,
    required_keys: Iterable[str] = (),
) -> ReceiptVerification:
    if not path.is_file():
        return ReceiptVerification(False, str(path), "", "", tuple(required_keys), error="missing_file")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return ReceiptVerification(False, str(path), "", "", tuple(required_keys), error=f"json_error:{exc}")
    if not isinstance(data, dict):
        return ReceiptVerification(False, str(path), "", "", tuple(required_keys), error="root_not_object")
    schema = str(data.get("schema") or "")
    missing = tuple(k for k in required_keys if k not in data)
    err = None
    if expected_schema_prefix and not schema.startswith(expected_schema_prefix):
        err = f"schema_mismatch:{schema}"
    elif missing:
        err = f"missing_keys:{','.join(missing)}"
    return ReceiptVerification(
        ok=(err is None),
        path=str(path),
        schema=schema,
        file_sha256_16=sha256_16(path),
        missing_keys=missing,
        error=err,
    )


class ReceiptWriter:
    """Escritor atomico de recibos JSON auditaveis em UTF-8 sem BOM com self-hash deterministico."""

    @staticmethod
    def write(
        path: Path,
        schema: str,
        payload: dict[str, Any],
        attach_self_hash: bool = True,
    ) -> dict[str, Any]:
        now_utc = datetime.now(timezone.utc)
        now_brt = now_utc.astimezone(BRT)
        body: dict[str, Any] = {
            "schema": schema,
            "timestamp_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "timestamp_brt": now_brt.strftime("%Y-%m-%d %H:%M:%S BRT"),
            **payload,
        }
        if attach_self_hash:
            content_sha = digest_json(body)
            body["content_sha256"] = content_sha
            body["content_sha16"] = content_sha[:16]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        raw = json.dumps(body, indent=2, ensure_ascii=False) + "\n"
        tmp.write_bytes(raw.encode("utf-8"))  # UTF-8 sem BOM garantido
        tmp.replace(path)
        return body
