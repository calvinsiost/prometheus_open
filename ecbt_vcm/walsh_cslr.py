# -*- coding: utf-8 -*-
r"""walsh_cslr.py — Camada Linear `Walsh-CSLR` Otimizada (Reuso FWHT + Retangular + `bmm` + Fusao de Permutacao).

Otimizacoes reais sobre o prototipo original:
  1. Reusa `fwht` vetorizado de `ecbt_vcm.hadamard_bitcos` (zero duplicacao de codigo);
  2. Suporta projecoes RETANGULARES (`d_in != d_out`, ex.: `1024 -> 2816` FFN ou `d -> 4d`);
  3. Usa `torch.bmm` (cuBLAS nativo + compativel com CUDA Graphs) em vez de `torch.einsum`;
  4. Oferece `fuse_permutations_for_inference()` / `fused_layout=True`, fundindo `perm` em `u_fused`
     para eliminar 100% do overhead de gather/scatter em camadas encadeadas!

Nota honesta de engenharia:
  NAO substitui camadas densas do `ecbt-small` (`a10-Fast 206M`, `d=1024`) em treino ativo
  (invalida os 634M+ tokens do `s4` e em `d=1024` batch=1 e memory-bound). Destinado a ablacoes
  e desenho do `M0 1,3B` (`d=2048/4096`) ou compressao pos-treino CPU/mobile provada por benchmark.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn

from .hadamard_bitcos import fwht


def _next_pow2(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()


class WalshCSLRLinear(nn.Module):
    """Projecao O(d_in * (b_out + r)) com balanceamento diadico Walsh-GF(2) + residuo de baixo posto."""

    def __init__(
        self,
        d_in: int,
        d_out: int | None = None,
        block_size_in: int = 64,
        low_rank: int = 32,
        fused_layout: bool = False,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_in if d_out is None else d_out)
        if self.d_in % block_size_in != 0:
            raise ValueError(f"d_in={self.d_in} deve ser multiplo de block_size_in={block_size_in}")
        self.b_in = int(block_size_in)
        self.num_blocks = self.d_in // self.b_in
        if self.d_out % self.num_blocks != 0:
            raise ValueError(f"d_out={self.d_out} deve ser multiplo de num_blocks={self.num_blocks}")
        self.b_out = self.d_out // self.num_blocks
        self.low_rank = int(low_rank)
        self.fused_layout = bool(fused_layout)

        # Pesos em blocos contiguos para `torch.bmm`: (num_blocks, b_in, b_out)
        self.w_sparse = nn.Parameter(torch.randn(self.num_blocks, self.b_in, self.b_out) * (self.b_in ** -0.5))
        self.u = nn.Parameter(torch.randn(self.d_in, self.low_rank) * (self.d_in ** -0.5))
        self.v = nn.Parameter(torch.zeros(self.d_out, self.low_rank))  # inicia como bloco esparso puro
        self.register_buffer("perm", torch.arange(self.d_in, dtype=torch.long))
        self.register_buffer("inv_perm_out", torch.arange(self.d_out, dtype=torch.long))
        self._u_fused_cache: torch.Tensor | None = None
        self._v_fused_cache: torch.Tensor | None = None

    @property
    def active_params(self) -> int:
        return int(self.w_sparse.numel() + self.u.numel() + self.v.numel())

    @property
    def dense_params(self) -> int:
        return int(self.d_in * self.d_out)

    @property
    def compression_ratio(self) -> float:
        return round(self.dense_params / max(1, self.active_params), 3)

    @torch.no_grad()
    def calibrate_walsh_mixer(self, x_calib: torch.Tensor, num_candidates: int = 64, seed: int = 2026) -> dict[str, float]:
        """Encontra permutacao GF(2) que minimiza variancia de energia de outliers entre blocos (suporta d_in nao-pot2)."""
        energy = (x_calib.float() ** 2).mean(dim=tuple(range(x_calib.ndim - 1)))  # (d_in,)
        var_before = float(energy.view(self.num_blocks, self.b_in).sum(dim=-1).var(unbiased=False).item())

        # Para d_in potencia de 2 (caso exato da prova), usa autocorrelacao Walsh-Hadamard exata em O(d log d)
        is_pow2 = (self.d_in & (self.d_in - 1)) == 0 and (self.num_blocks & (self.num_blocks - 1)) == 0
        dev = x_calib.device
        gen = torch.Generator(device="cpu").manual_seed(seed)

        if is_pow2:
            k = self.d_in.bit_length() - 1
            s = self.num_blocks.bit_length() - 1
            # Reusa `fwht` normalizado de ecbt_vcm.hadamard_bitcos (ortogonal -> escala d_in)
            w_coeff = fwht(energy.unsqueeze(0)).squeeze(0) * math.sqrt(self.d_in)
            autocorr = fwht((w_coeff * w_coeff).unsqueeze(0)).squeeze(0) / math.sqrt(self.d_in)
            autocorr[0] = 0.0

            bits = ((torch.arange(self.d_in, device=dev).unsqueeze(1) >> torch.arange(k, device=dev)) & 1).to(torch.uint8)
            weights = 1 << torch.arange(k, device=dev)
            best_score = float("inf")
            best_perm = torch.arange(self.d_in, device=dev, dtype=torch.long)

            for _ in range(num_candidates):
                A = torch.eye(k, dtype=torch.uint8, device="cpu")
                for _ in range(2 * k):
                    ij = torch.randperm(k, generator=gen)[:2].tolist()
                    A[ij[0]] ^= A[ij[1]]
                A_dev = A.to(dev)
                mapped = (bits @ A_dev.T) & 1
                perm_idx = (mapped * weights).sum(dim=-1)
                # Os s bits MAIS SIGNIFICATIVOS (k-s : k) definem o bloco em .view(num_blocks, b_in)!
                # Colisao no mesmo bloco ocorre exatamente quando (A z)_{k-s:k} == 0.
                block_zero = mapped[:, k - s :].sum(dim=-1) == 0
                score = float(autocorr[block_zero].sum().item())
                if score < best_score:
                    best_score = score
                    best_perm = torch.argsort(perm_idx)
        else:
            # Fallback deterministico para d_in nao-potencia-de-2 (ex.: 2816): snake-partition por energia
            sorted_ch = torch.argsort(energy, descending=True)
            buckets: list[list[int]] = [[] for _ in range(self.num_blocks)]
            for idx_pos, ch in enumerate(sorted_ch.tolist()):
                row = idx_pos // self.num_blocks
                col = idx_pos % self.num_blocks
                b_idx = col if (row % 2 == 0) else (self.num_blocks - 1 - col)
                buckets[b_idx].append(ch)
            best_perm = torch.tensor([c for grp in buckets for c in grp], device=dev, dtype=torch.long)

        self.perm.copy_(best_perm)
        if self.d_in == self.d_out:
            self.inv_perm_out.copy_(torch.argsort(best_perm))
        else:
            self.inv_perm_out.copy_(torch.arange(self.d_out, device=dev, dtype=torch.long))
        self._u_fused_cache = None
        self._v_fused_cache = None

        var_after = float(energy[self.perm].view(self.num_blocks, self.b_in).sum(dim=-1).var(unbiased=False).item())
        reduction_pct = round(100.0 * (1.0 - var_after / max(var_before, 1e-12)), 2)
        return {
            "block_energy_var_before": round(var_before, 6),
            "block_energy_var_after": round(var_after, 6),
            "variance_reduction_pct": reduction_pct,
        }

    @torch.no_grad()
    def enable_fused_inference(self) -> None:
        """Funde `perm` nas linhas de `u` (e `v` quando `d_in == d_out`) para zero gather/scatter em inferencia encadeada."""
        self.fused_layout = True
        self._u_fused_cache = self.u.detach()[self.perm].contiguous()
        if self.d_in == self.d_out:
            self._v_fused_cache = self.v.detach()[self.perm].contiguous()
        else:
            self._v_fused_cache = self.v.detach().contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_prefix = x.shape[:-1]
        x_flat = x.reshape(-1, self.d_in)
        n = x_flat.shape[0]

        if self.fused_layout:
            # Zero gather/scatter em runtime (entrada ja no layout permutado; u/v pre-permutados)
            # Para d_in == d_out: retorna y[:, perm] exato; para d_in != d_out: retorna y natural exato.
            x_blocks = x_flat.view(n, self.num_blocks, self.b_in).transpose(0, 1)  # (B_blk, N, b_in)
            y_sparse = torch.bmm(x_blocks, self.w_sparse).transpose(0, 1).reshape(n, self.d_out)
            u_use = self._u_fused_cache if (not self.training and self._u_fused_cache is not None) else self.u[self.perm]
            if self.d_in == self.d_out:
                v_use = self._v_fused_cache if (not self.training and self._v_fused_cache is not None) else self.v[self.perm]
            else:
                v_use = self._v_fused_cache if (not self.training and self._v_fused_cache is not None) else self.v
            y_lowrank = (x_flat @ u_use) @ v_use.T
            return (y_sparse + y_lowrank).view(*orig_prefix, self.d_out)

        # Layout padrao (entrada/saida na ordem natural de canais)
        x_mixed = x_flat.index_select(1, self.perm).view(n, self.num_blocks, self.b_in).transpose(0, 1)
        y_sparse = torch.bmm(x_mixed, self.w_sparse).transpose(0, 1).reshape(n, self.d_out)
        if self.d_in == self.d_out:
            y_sparse = y_sparse.index_select(1, self.inv_perm_out)
        y_lowrank = (x_flat @ self.u) @ self.v.T
        return (y_sparse + y_lowrank).view(*orig_prefix, self.d_out)
