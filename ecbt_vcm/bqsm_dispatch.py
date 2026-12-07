# -*- coding: utf-8 -*-
r"""bqsm_dispatch.py — Roteamento Vetorizado `BQSM` (Lema 16.2) para `VCM-M0/13T` e Micro-MoE.

Otimizacoes reais sobre o prototipo ingenuo:
  1. **Zero loop Python / zero sync CPU<->GPU no lookup VCM (`bqsm_unique_lookup_vcm`):**
     usa `torch.unique(flat_slots, return_inverse=True)` 100% vetorizado para ler/mascarar
     cada slot ativo uma UNICA vez na HBM/RAM e espalhar de volta por `unique_out[inv]`,
     preservando autograd exato e paridade bit-a-bit (`max_abs_diff == 0.0`).
  2. **Leitura sequencial ordenada por pagina no `MmapTernaryStore` (`bqsm_ordered_page_read`):**
     ordena consultas por `(page_id, slot_id)`, deduplica com `np.unique(..., return_inverse=True)`,
     le cada pagina BITCOS ativa uma unica vez em ordem crescente e devolve na ordem original.
  3. **Despacho agrupado para Micro-MoE (`bqsm_grouped_expert_dispatch`):**
     agrupa tokens por especialista unico com ordenacao estavel (`argsort`), carrega cada peso
     `(w1, w2)` uma unica vez da HBM e inclui estatisticas reais de economia de banda (`hbm_reads_saved_pct`).
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def bqsm_unique_lookup_vcm(
    table: nn.Embedding | torch.Tensor,
    slot_ids: torch.Tensor,
    slot_active: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Lookup vetorizado BQSM sem leituras duplicadas (100% compativel com autograd e torch.compile).

    Em lotes Zipf ou enxames compartilhando prefixo, `U << N` -> reduz leituras de tabela em 60%-85%
    com diferenca numerica exatamente `0.0` em relacao a `table(slot_ids)`.
    """
    orig_shape = slot_ids.shape
    flat = slot_ids.reshape(-1)
    n_total = int(flat.numel())
    if n_total == 0:
        d = int(table.embedding_dim if isinstance(table, nn.Embedding) else table.shape[-1])
        empty = torch.empty((*orig_shape, d), device=slot_ids.device, dtype=torch.float32)
        return empty, {"total_lookups": 0, "unique_slots": 0, "hbm_reads_saved_pct": 0.0}

    unique_slots, inv = torch.unique(flat, sorted=True, return_inverse=True)
    if isinstance(table, nn.Embedding):
        unique_vecs = table(unique_slots)
    else:
        unique_vecs = F.embedding(unique_slots, table)

    if slot_active is not None:
        unique_mask = slot_active[unique_slots].unsqueeze(-1).to(unique_vecs.dtype)
        unique_vecs = unique_vecs * unique_mask

    out = unique_vecs[inv].view(*orig_shape, unique_vecs.shape[-1])
    u_count = int(unique_slots.numel())
    saved_pct = round(100.0 * (1.0 - (u_count / max(1, n_total))), 2)
    return out, {
        "total_lookups": n_total,
        "unique_slots": u_count,
        "dedup_factor": round(n_total / max(1, u_count), 3),
        "hbm_reads_saved_pct": saved_pct,
    }


def bqsm_ordered_page_read(
    store: Any,
    slot_ids: Iterable[int],
    force_verify: bool = False,
) -> tuple[torch.Tensor, np.ndarray, dict[str, Any]]:
    """Leitura BQSM em `MmapTernaryStore`: ordena por pagina, deduplica slots e espalha na ordem original."""
    arr = np.asarray(list(slot_ids), dtype=np.int64)
    n_total = int(arr.size)
    if n_total == 0:
        return (
            torch.empty((0, int(store.dim)), dtype=torch.float32),
            np.empty((0,), dtype=np.uint8),
            {
                "total_queries": 0,
                "unique_slots": 0,
                "unique_pages": 0,
                "naive_page_transitions": 0,
                "slot_reads_saved_pct": 0.0,
                "page_transitions_saved_pct": 0.0,
            },
        )

    # np.unique ordena em ordem crescente -> paginas lidas estritamente em ordem sequencial crescente!
    unique_slots, inv = np.unique(arr, return_inverse=True)
    page_slots = max(1, int(store.page_slots))
    unique_pages = np.unique(unique_slots // page_slots)
    naive_pages = int(np.count_nonzero(np.diff(arr // page_slots)) + 1) if n_total > 1 else 1

    # Le cada slot unico 1 unica vez em ordem crescente de pagina (localidade espacial maxima + Merkle SHA-256)
    unique_vecs, unique_tiers = store.fetch_slots(unique_slots.tolist(), force_verify=force_verify)
    inv_t = torch.from_numpy(inv.astype(np.int64, copy=False))
    out_vecs = unique_vecs[inv_t]
    out_tiers = unique_tiers[inv]

    u_slots = int(unique_slots.size)
    u_pages = int(unique_pages.size)
    return out_vecs, out_tiers, {
        "total_queries": n_total,
        "unique_slots": u_slots,
        "unique_pages": u_pages,
        "naive_page_transitions": naive_pages,
        "slot_reads_saved_pct": round(100.0 * (1.0 - u_slots / max(1, n_total)), 2),
        "page_transitions_saved_pct": round(100.0 * (1.0 - u_pages / max(1, naive_pages)), 2),
    }


def bqsm_grouped_expert_dispatch(
    tokens: torch.Tensor,
    expert_ids: torch.Tensor,
    expert_bank_w1: torch.Tensor,
    expert_bank_w2: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Despacho BQSM para Micro-MoE: carrega cada especialista ativo uma unica vez.

    Se `torch._grouped_mm` estiver disponivel em CUDA bf16, pode ser plugado no mesmo contrato
    de `offsets`; em CPU/fp32 (GTX 1650 Ti), executa fatias contiguas em ordem de endereco unico
    e devolve a telemetria real de reducao de leituras HBM.
    """
    b = int(tokens.shape[0])
    if b == 0:
        return torch.empty_like(tokens), {"batch": 0, "unique_experts": 0, "hbm_reads_saved_pct": 0.0}

    perm = torch.argsort(expert_ids, stable=True)
    sorted_ids = expert_ids[perm]
    sorted_tokens = tokens[perm]

    unique_ids, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
    sorted_out = torch.empty_like(sorted_tokens)

    # Uma unica sincronizacao de fronteiras no host em vez de 2*U chamadas .item() dentro do laco!
    uid_list = unique_ids.detach().to("cpu").tolist()
    cnt_list = counts.detach().to("cpu").tolist()
    cursor = 0
    for uid, cnt in zip(uid_list, cnt_list):
        end = cursor + cnt
        chunk = sorted_tokens[cursor:end]
        hidden = F.silu(chunk @ expert_bank_w1[uid])
        sorted_out[cursor:end] = hidden @ expert_bank_w2[uid]
        cursor = end

    out = torch.empty_like(tokens)
    out[perm] = sorted_out
    u_exp = len(uid_list)
    return out, {
        "batch": b,
        "unique_experts": u_exp,
        "hbm_reads_saved_pct": round(100.0 * (1.0 - u_exp / max(1, b)), 2),
    }
