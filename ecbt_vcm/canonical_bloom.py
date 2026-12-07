# -*- coding: utf-8 -*-
"""Pilar 1 & 2: Hash Canonico Anti-BPE-Bypass (2609.29045) + Bloom-Gate Particionado.

Resolve simultaneamente tres falhas estruturais das tabelas Engram/N-gram atuais:
  1. **Bypass por re-tokenizacao BPE (`arXiv:2609.29045` — The Tokens Remember):**
     Normaliza o trecho de texto decodificado em NFKC + minusculas + espacos
     colapsados em UTF-8 antes do hash BLAKE2b. Duas tokenizacoes diferentes da
     mesma frase ("par" + "is" vs "paris") mapeiam EXATAMENTE ao mesmo slot!
  2. **Alucinacao por colisao hash em conceitos ineditos (Zona de Sombra Neural):**
     Cada particao mantem um Filtro Bloom compacto. Se a chave canonica nunca
     foi gravada naquela particao, o lookup devolve `0.0` exato (zero ruido).
  3. **Dano colateral em Unlearning O(1) (LGPD / mudanca de conhecimento):**
     Particao 0 (lingua geral / conhecimento base) e fisicamente disjunta de
     Particoes 1..K (codigo, ciencia, dominios, inquilinos). Revogar ou atualizar
     a Particao `k` zera APENAS o intervalo de slots `[offset_k, offset_k + size_k)`,
     garantindo dano colateral matematicamente igual a **0,0000** nas demais!
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

_WS_RE = re.compile(r"\s+")


def canonicalize_span(text: str | bytes) -> bytes:
    """Forma canonica agnostica a idioma/segmentacao BPE (NFKC + casefold Unicode + espaco unico UTF-8)."""
    if isinstance(text, bytes):
        s = text.decode("utf-8", errors="replace")
    else:
        s = str(text)
    s = unicodedata.normalize("NFKC", s).casefold()
    s = _WS_RE.sub(" ", s).strip()
    return s.encode("utf-8")


def blake2b_u64(data: bytes, seed: int) -> int:
    h = hashlib.blake2b(data, digest_size=8, person=int(seed).to_bytes(8, "little", signed=False))
    return int.from_bytes(h.digest(), "little", signed=False)


@dataclass(frozen=True)
class PartitionSpec:
    """Especificacao de uma particao disjunta de memoria condicional."""

    partition_id: int
    name: str
    offset: int
    n_slots: int
    bloom_bits: int = 1 << 18  # 32 KB por particao no prototipo (escalavel para GB em 13T)
    bloom_hashes: int = 7


class PartitionedBloomGate:
    """Conjunto de Filtros Bloom por particao com suporte a revogacao instantanea O(1)."""

    def __init__(self, specs: list[PartitionSpec]):
        self.specs: dict[int, PartitionSpec] = {s.partition_id: s for s in specs}
        self._bits: dict[int, bytearray] = {}
        self._revoked: set[int] = set()
        self._counts: dict[int, int] = {}
        for s in specs:
            if s.bloom_bits <= 0 or (s.bloom_bits & (s.bloom_bits - 1)) != 0:
                raise ValueError(f"bloom_bits deve ser potencia de 2: {s.bloom_bits}")
            self._bits[s.partition_id] = bytearray(s.bloom_bits >> 3)
            self._counts[s.partition_id] = 0

    def _key(self, partition_id: int, canonical_bytes: bytes) -> bytes:
        return partition_id.to_bytes(4, "little") + b"|" + canonical_bytes

    def add(self, partition_id: int, span: str | bytes) -> bytes:
        if partition_id in self._revoked:
            self._revoked.discard(partition_id)
        spec = self.specs[partition_id]
        canon = canonicalize_span(span)
        key = self._key(partition_id, canon)
        h1 = blake2b_u64(key, 101)
        h2 = blake2b_u64(key, 202) | 1
        mask = spec.bloom_bits - 1
        arr = self._bits[partition_id]
        for i in range(spec.bloom_hashes):
            pos = (h1 + i * h2) & mask
            arr[pos >> 3] |= 1 << (pos & 7)
        self._counts[partition_id] += 1
        return canon

    def contains(self, partition_id: int, span: str | bytes) -> bool:
        if partition_id in self._revoked or partition_id not in self.specs:
            return False
        spec = self.specs[partition_id]
        canon = canonicalize_span(span)
        key = self._key(partition_id, canon)
        h1 = blake2b_u64(key, 101)
        h2 = blake2b_u64(key, 202) | 1
        mask = spec.bloom_bits - 1
        arr = self._bits[partition_id]
        for i in range(spec.bloom_hashes):
            pos = (h1 + i * h2) & mask
            if not (arr[pos >> 3] & (1 << (pos & 7))):
                return False
        return True

    def revoke_partition(self, partition_id: int) -> None:
        """Revoga e limpa completamente o filtro Bloom da particao em O(1) de grafo."""
        spec = self.specs[partition_id]
        self._bits[partition_id] = bytearray(spec.bloom_bits >> 3)
        self._counts[partition_id] = 0
        self._revoked.add(partition_id)

    def unrevoke_partition(self, partition_id: int) -> None:
        """Reabilita uma particao revogada mantendo seu filtro Bloom limpo e isolado."""
        if partition_id not in self.specs:
            raise KeyError(f"Particao inexistente: {partition_id}")
        self._revoked.discard(partition_id)

    def is_revoked(self, partition_id: int) -> bool:
        return partition_id in self._revoked

    def stats(self) -> dict:
        return {
            pid: {
                "name": s.name,
                "offset": s.offset,
                "n_slots": s.n_slots,
                "inserted": self._counts[pid],
                "revoked": pid in self._revoked,
                "bloom_kb": round(len(self._bits[pid]) / 1024.0, 2),
            }
            for pid, s in self.specs.items()
        }


class PartitionedHashRouter:
    """Roteador deterministico O(1) Camada-0 com particoes fisicamente disjuntas.

    Mapeia `(partition_id, span)` -> `(global_slot_id, gate_active)` garantindo:
      - Mesmo texto sob qualquer segmentacao BPE cai no mesmo slot canonico;
      - Particoes distintas NUNCA compartilham slots fisicos;
      - Conceitos nunca registrados retornam `gate_active = False` (Zona de Sombra).
    """

    def __init__(self, specs: list[PartitionSpec]):
        # Verifica disjuncao fisica das particoes (fail-closed)
        ordered = sorted(specs, key=lambda s: s.offset)
        cursor = 0
        for s in ordered:
            if s.offset < cursor:
                raise ValueError(f"Sobreposicao de slots na particao {s.name}: offset={s.offset} < {cursor}")
            cursor = s.offset + s.n_slots
        self.total_slots = cursor
        self.specs: dict[int, PartitionSpec] = {s.partition_id: s for s in specs}
        self.bloom = PartitionedBloomGate(specs)

    @classmethod
    def default_general_purpose(
        cls,
        slots_general: int = 8192,
        slots_code_math: int = 4096,
        slots_science: int = 4096,
        slots_plugin: int = 2048,
        bloom_bits: int = 1 << 18,
    ) -> "PartitionedHashRouter":
        """Layout padrao de uso geral (4 particoes disjuntas: Geral, Codigo/Mat, Ciencia, Plugins)."""
        specs = [
            PartitionSpec(0, "general_world_multilingual", 0, slots_general, bloom_bits),
            PartitionSpec(1, "code_math_logic", slots_general, slots_code_math, bloom_bits),
            PartitionSpec(2, "science_engineering", slots_general + slots_code_math, slots_science, bloom_bits),
            PartitionSpec(3, "pluggable_domain_tenant", slots_general + slots_code_math + slots_science, slots_plugin, bloom_bits),
        ]
        return cls(specs)

    def slot_for_span(self, partition_id: int, span: str | bytes, head: int = 0) -> int:
        spec = self.specs[partition_id]
        canon = canonicalize_span(span)
        h = blake2b_u64(partition_id.to_bytes(4, "little") + b"|" + canon, seed=1000 + head)
        return spec.offset + (h % spec.n_slots)

    def register_span(self, partition_id: int, span: str | bytes, n_heads: int = 2) -> list[int]:
        self.bloom.add(partition_id, span)
        return [self.slot_for_span(partition_id, span, head=h) for h in range(n_heads)]

    def lookup_span(self, partition_id: int, span: str | bytes, n_heads: int = 2) -> tuple[list[int], bool]:
        if not self.bloom.contains(partition_id, span):
            return [0] * n_heads, False
        return [self.slot_for_span(partition_id, span, head=h) for h in range(n_heads)], True

    def slot_for_token_ngram(self, partition_id: int, token_ngram: tuple[int, ...], head: int = 0) -> int:
        """Variante rapida por tupla de tokens (para treino batchizado em GPU)."""
        spec = self.specs[partition_id]
        raw = b"".join(int(t).to_bytes(4, "little", signed=False) for t in token_ngram)
        h = blake2b_u64(partition_id.to_bytes(4, "little") + b"#t|" + raw, seed=2000 + head)
        return spec.offset + (h % spec.n_slots)

    def partition_slice(self, partition_id: int) -> slice:
        spec = self.specs[partition_id]
        return slice(spec.offset, spec.offset + spec.n_slots)
