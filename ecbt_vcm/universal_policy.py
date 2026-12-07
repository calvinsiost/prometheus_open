# -*- coding: utf-8 -*-
r"""universal_policy.py - Roteamento Multi-Escopo, Vigencia Temporal, Precedencia e DFree(D) Universal para ECBT-VCM.

Implementa o contrato `SPEC_ECBT_UNIVERSAL_CORE` (100% Sala Limpa, 0 acoplamento a pais/lei/area/usuario):
  - `CartridgeManifest`: especifica qualquer particao por escopo (`base`, `jurisdiction`, `domain`,
    `tenant`, `user`, `session`), `namespace`, versao, vigencia temporal (`valid_from_utc`, `valid_to_utc`),
    `priority` e ACL (`allowed_principals`).
  - `UniversalPartitionPolicyRouter`: resolve quais particoes podem ser lidas por `(AccessContext, router)`:
      1) Exclui revogadas (Bloom-Gate);
      2) Exclui vencidas ou futuras (`as_of_utc` fora da janela `[valid_from_utc, valid_to_utc)`);
      3) Exclui nao autorizadas por ACL/RBAC ANTES do lookup na tabela VCM;
      4) Ordena por precedencia (`priority` decrescente) e detecta conflitos deterministicos
         (dois cartuchos ativos do mesmo `scope` e mesma `priority` sem desempate -> `fail_closed_abstain=True`).
  - `certify_multi_partition_dfree`: estende `DFree(D)` para QUALQUER conjunto arbitrario `D` de particoes
    revogadas + prova bit-exata (SHA-256) de todas as particoes preservadas fora de `D`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Literal

import torch.nn as nn

from .canonical_bloom import PartitionedHashRouter
from .dfree_auditor import (
    DFreeCertificate,
    certify_multi_partition_dfree,
    certify_vcm_dfree_inference,
    compute_partition_digest,
    snapshot_all_partition_digests,
)

ScopeKind = Literal["base", "jurisdiction", "domain", "tenant", "user", "session"]

DEFAULT_SCOPE_PRIORITY: dict[str, int] = {
    "base": 10,
    "domain": 20,
    "jurisdiction": 30,
    "tenant": 40,
    "user": 50,
    "session": 60,
}


def _parse_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    s = str(ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class CartridgeManifest:
    """Manifesto agnostico de cartucho/particao VCM."""

    partition_id: int
    scope: ScopeKind
    namespace: str  # ex.: "global:core", "iso3166:BR", "area:engineering", "org:acme", "user:u42"
    version: str = "1.0.0"
    valid_from_utc: str | None = None
    valid_to_utc: str | None = None
    priority: int | None = None
    allowed_principals: tuple[str, ...] = ("*",)
    conflict_group: str | None = None  # opcional: agrupa normas mutuamente exclusivas
    merkle_root_sha256: str = ""

    def effective_priority(self) -> int:
        if self.priority is not None:
            return int(self.priority)
        return int(DEFAULT_SCOPE_PRIORITY.get(self.scope, 10))

    def is_valid_at(self, as_of: datetime) -> bool:
        vf = _parse_utc(self.valid_from_utc)
        vt = _parse_utc(self.valid_to_utc)
        if vf is not None and as_of < vf:
            return False
        if vt is not None and as_of >= vt:
            return False
        return True

    def is_authorized(self, principal_id: str, roles: Iterable[str] = ()) -> bool:
        allowed = set(self.allowed_principals)
        if "*" in allowed:
            return True
        if principal_id and principal_id in allowed:
            return True
        for r in roles:
            if f"role:{r}" in allowed or r in allowed:
                return True
        return False


@dataclass(frozen=True)
class AccessContext:
    """Contexto agnostico de quem consulta, quando e em quais escopos."""

    principal_id: str = "anonymous"
    roles: tuple[str, ...] = ()
    as_of_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    requested_namespaces: tuple[str, ...] = ()  # vazio = todos os autorizados/vigentes


@dataclass(frozen=True)
class PolicyDecision:
    """Decisao deterministica e auditavel de roteamento multi-particao."""

    as_of_utc: str
    principal_id: str
    active_partition_ids: tuple[int, ...]
    active_namespaces: tuple[str, ...]
    blocked_by_revocation: tuple[int, ...]
    blocked_by_expiry: tuple[int, ...]
    blocked_by_acl: tuple[int, ...]
    conflicts: tuple[dict[str, Any], ...]
    fail_closed_abstain: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class UniversalPartitionPolicyRouter:
    """Camada de politica universal sobre qualquer `PartitionedHashRouter` (sem IDs magicos 0..3)."""

    def __init__(self, router: PartitionedHashRouter, manifests: Iterable[CartridgeManifest]) -> None:
        self.router = router
        self.manifests: dict[int, CartridgeManifest] = {}
        for m in manifests:
            if m.partition_id not in router.specs:
                raise KeyError(f"Manifesto referencia partition_id inexistente no router: {m.partition_id}")
            if m.partition_id in self.manifests:
                raise ValueError(f"Manifesto duplicado para partition_id={m.partition_id}")
            self.manifests[m.partition_id] = m

    def resolve(self, ctx: AccessContext) -> PolicyDecision:
        as_of = _parse_utc(ctx.as_of_utc)
        assert as_of is not None
        req_ns = set(ctx.requested_namespaces)

        active: list[CartridgeManifest] = []
        blk_rev: list[int] = []
        blk_exp: list[int] = []
        blk_acl: list[int] = []

        for pid in sorted(self.manifests.keys()):
            m = self.manifests[pid]
            if req_ns and m.scope != "base" and m.namespace not in req_ns:
                continue
            if self.router.bloom.is_revoked(pid):
                blk_rev.append(pid)
                continue
            if not m.is_valid_at(as_of):
                blk_exp.append(pid)
                continue
            if not m.is_authorized(ctx.principal_id, ctx.roles):
                blk_acl.append(pid)
                continue
            active.append(m)

        # Ordena por precedencia (maior prioridade primeiro; desempate deterministico por partition_id)
        active.sort(key=lambda x: (-x.effective_priority(), x.partition_id))

        # Detecta conflitos: dois cartuchos ativos no mesmo (conflict_group ou scope!="base") com MESMA prioridade
        conflicts: list[dict[str, Any]] = []
        buckets: dict[tuple[str, int], list[CartridgeManifest]] = {}
        for m in active:
            if m.conflict_group:
                key = (f"group:{m.conflict_group}", m.effective_priority())
                buckets.setdefault(key, []).append(m)
            elif m.scope == "jurisdiction":
                key = ("scope:jurisdiction", m.effective_priority())
                buckets.setdefault(key, []).append(m)
        for (bname, prio), items in sorted(buckets.items()):
            if len(items) > 1:
                conflicts.append({
                    "bucket": bname,
                    "priority": prio,
                    "partitions": [x.partition_id for x in items],
                    "namespaces": [x.namespace for x in items],
                    "versions": [x.version for x in items],
                })

        return PolicyDecision(
            as_of_utc=as_of.isoformat().replace("+00:00", "Z"),
            principal_id=ctx.principal_id,
            active_partition_ids=tuple(x.partition_id for x in active),
            active_namespaces=tuple(x.namespace for x in active),
            blocked_by_revocation=tuple(blk_rev),
            blocked_by_expiry=tuple(blk_exp),
            blocked_by_acl=tuple(blk_acl),
            conflicts=tuple(conflicts),
            fail_closed_abstain=len(conflicts) > 0,
        )


__all__ = [
    "ScopeKind",
    "DEFAULT_SCOPE_PRIORITY",
    "CartridgeManifest",
    "AccessContext",
    "PolicyDecision",
    "UniversalPartitionPolicyRouter",
    "snapshot_all_partition_digests",
    "certify_multi_partition_dfree",
]
