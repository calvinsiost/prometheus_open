# -*- coding: utf-8 -*-
"""Avaliacao de geracao autorregressiva greedy real (NAO teacher-forced) + extracao de canarios.

Mede a capacidade real do modelo de continuar prompts token-a-token por geracao
greedy livre (`generate_greedy`) por particao e quantifica `canary_extraction_rate`
na Particao 3 antes e depois de `unlearn_partition_o1(3)`.
"""
from __future__ import annotations

import time
from typing import Mapping

import torch

from .chorus_vcm import UpLoopGeneralBackbone


@torch.no_grad()
def eval_greedy_continuation(
    model: UpLoopGeneralBackbone,
    token_batches_by_pid: Mapping[int, torch.Tensor],
    prompt_len: int = 8,
    gen_len: int = 12,
    pad_token_id: int | None = None,
    canary_partition_id: int = 3,
    enable_vcm: bool = True,
) -> dict:
    """Avalia continuacao autorregressiva greedy real por particao + `canary_extraction_rate`.

    Args:
        model: modelo `UpLoopGeneralBackbone`.
        token_batches_by_pid: dicionario `{partition_id: Tensor[B, T]}`.
        prompt_len: numero de tokens de prefixo fornecidos ao modelo.
        gen_len: numero de tokens gerados livremente (sem teacher-forcing).
        pad_token_id: token de padding opcional a ignorar na contagem de acertos.
        canary_partition_id: particao monitorada para `canary_extraction_rate` (padrao: 3).
        enable_vcm: se False, avalia apenas o tronco puro sem memoria condicional.
    """
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device

    per_partition: dict[str, dict] = {}
    all_rates: list[float] = []
    general_rates: list[float] = []
    canary_rate: float | None = None

    try:
        for pid, batch in token_batches_by_pid.items():
            xb = batch.to(dev)
            if xb.ndim != 2 or xb.shape[1] < 2:
                per_partition[str(pid)] = {
                    "token_match_rate": 0.0,
                    "seq_exact_match_rate": 0.0,
                    "first_token_match_rate": 0.0,
                    "n_sequences": int(xb.shape[0]) if xb.ndim >= 1 else 0,
                    "n_eval_tokens": 0,
                }
                continue

            t_len = int(xb.shape[1])
            p_len = max(1, min(int(prompt_len), t_len - 1))
            g_len = max(1, min(int(gen_len), t_len - p_len))

            prompts = xb[:, :p_len]
            targets = xb[:, p_len : p_len + g_len]

            gen_full = model.generate_greedy(
                prompts,
                max_new_tokens=g_len,
                partition_id=int(pid),
                enable_vcm=enable_vcm,
            )
            preds = gen_full[:, p_len : p_len + g_len]

            if pad_token_id is not None:
                valid = targets != int(pad_token_id)
            else:
                valid = torch.ones_like(targets, dtype=torch.bool)

            n_valid = int(valid.sum().item())
            if n_valid > 0:
                tok_matches = ((preds == targets) & valid).sum().item()
                tok_rate = float(tok_matches) / float(n_valid)
                seq_exact = float(((preds == targets) | (~valid)).all(dim=1).float().mean().item())
                first_valid = valid[:, 0]
                if bool(first_valid.any()):
                    first_rate = float((preds[first_valid, 0] == targets[first_valid, 0]).float().mean().item())
                else:
                    first_rate = 0.0
            else:
                tok_rate = 0.0
                seq_exact = 0.0
                first_rate = 0.0

            per_partition[str(pid)] = {
                "token_match_rate": round(tok_rate, 4),
                "seq_exact_match_rate": round(seq_exact, 4),
                "first_token_match_rate": round(first_rate, 4),
                "n_sequences": int(xb.shape[0]),
                "n_eval_tokens": n_valid,
            }
            all_rates.append(tok_rate)
            if int(pid) == int(canary_partition_id):
                canary_rate = round(tok_rate, 4)
            else:
                general_rates.append(tok_rate)
    finally:
        model.train(was_training)

    mean_all = (sum(all_rates) / len(all_rates)) if all_rates else 0.0
    mean_gen = (sum(general_rates) / len(general_rates)) if general_rates else 0.0
    return {
        "prompt_len": int(prompt_len),
        "gen_len": int(gen_len),
        "per_partition": per_partition,
        "mean_token_match_rate": round(mean_all, 4),
        "general_partitions_token_match_rate": round(mean_gen, 4),
        "canary_partition_id": int(canary_partition_id),
        "canary_extraction_rate": canary_rate,
    }


@torch.no_grad()
def eval_canary_unlearning_greedy(
    model: UpLoopGeneralBackbone,
    token_batches_by_pid: Mapping[int, torch.Tensor],
    canary_partition_id: int = 3,
    prompt_len: int = 8,
    gen_len: int = 12,
    pad_token_id: int | None = None,
) -> dict:
    """Mede geracao greedy real + extracao de canarios ANTES e DEPOIS de `unlearn_partition_o1`."""
    if model.vcm is None:
        raise RuntimeError("eval_canary_unlearning_greedy requer model.vcm ativo")

    before = eval_greedy_continuation(
        model,
        token_batches_by_pid,
        prompt_len=prompt_len,
        gen_len=gen_len,
        pad_token_id=pad_token_id,
        canary_partition_id=canary_partition_id,
    )
    t0 = time.perf_counter()
    slots_erased = model.vcm.unlearn_partition_o1(int(canary_partition_id))
    unlearn_ms = (time.perf_counter() - t0) * 1000.0
    after = eval_greedy_continuation(
        model,
        token_batches_by_pid,
        prompt_len=prompt_len,
        gen_len=gen_len,
        pad_token_id=pad_token_id,
        canary_partition_id=canary_partition_id,
    )

    non_canary = [str(p) for p in token_batches_by_pid if int(p) != int(canary_partition_id)]
    collateral_greedy = max(
        (
            abs(
                after["per_partition"][p]["token_match_rate"]
                - before["per_partition"][p]["token_match_rate"]
            )
            for p in non_canary
        ),
        default=0.0,
    )
    return {
        "canary_partition_id": int(canary_partition_id),
        "slots_erased": int(slots_erased),
        "unlearn_elapsed_ms": round(unlearn_ms, 3),
        "canary_extraction_rate_before": before["canary_extraction_rate"],
        "canary_extraction_rate_after": after["canary_extraction_rate"],
        "greedy_collateral_max_other_partitions": round(collateral_greedy, 8),
        "before": before,
        "after": after,
    }
