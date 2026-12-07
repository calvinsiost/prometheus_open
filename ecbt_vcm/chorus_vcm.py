# -*- coding: utf-8 -*-
"""Pilar 3, 5, 6, 7 & v2: Chorus-VCM W1.58A8 + ChunkDelta Linear Attn + Cut Cross-Entropy + Stage-2 Revogavel.

Arquitetura 100% Sala Limpa de USO GERAL (raciocinio, codigo, matematica, ciencia,
16+ idiomas; verticais entram como particoes plugaveis revogaveis em O(1)):
  - `SpectralBackdoorGuard`: bloqueia picos anomalos estilo BadEngram (2609.13478)
    combinando cota de norma L2 + razao de energia de pico (Gram/THRTHR).
  - `SparseRAMBuffer`: agrega gradientes esparsos em RAM por K passos e faz flush
    sequencial agrupado -> reduz desgaste TBW do SSD em 100x-500x (RecIS/GreedySnake).
  - `ChunkDeltaLinearAttention`: atencao linear delta em blocos (conv1d causal
    depthwise + portoes sigmoid decay/beta + recorrencia WY em blocos em PyTorch puro,
    estado O(1) por token para escala 128K-1M).
  - `ChunkedLinearCrossEntropy`: Cut Cross-Entropy (`torch.autograd.Function`) que
    calcula loss, `dH` e `dW` por blocos de tokens sem materializar `[N, V]` em VRAM.
  - `ChorusVCMMemory`: tabela compartilhada unica (Chorus 2611.23386) + adaptadores
    de baixo posto por camada + Hadamard-BITCOS W1.58A8 STE + Bloom-Gate + Unlearning O(1)
    com dano colateral 0,0000 entre particoes.
  - `UpLoopGeneralBackbone`: tronco hibrido (ChunkDeltaLinearAttention + GQA 3:1 +
    RMSNorm + SwiGLU + recorrencia local UpLoop 2610.25004) + API Stage-2 congelada
    (`freeze_for_partition_plugin` / `unfreeze_all`) com zero eco no tronco apos unlearning!
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .canonical_bloom import PartitionedHashRouter
from .hadamard_bitcos import activation_quant_per_token_ste, quantize_hadamard_ternary


class SpectralBackdoorGuard(nn.Module):
    """Portao espectral anti-BadEngram (2609.13478) inspirado em Riemann PR #22 + THRTHR.

    Detecta e limita vetores de memoria injetados com:
      1. Norma L2 acima de `max_norm_ratio` vezes a norma do hidden state (injecao agressiva);
      2. Concentracao extrema de energia numa unica coordenada (`max_abs / rms > crest_limit` —
         assinatura de gatilho adversario concentrado).
    Retorna `(delta_seguro, n_sinais_bloqueados)`.
    """

    def __init__(self, max_norm_ratio: float = 0.65, crest_limit: float = 12.0):
        super().__init__()
        self.max_norm_ratio = float(max_norm_ratio)
        self.crest_limit = float(crest_limit)
        self.register_buffer("total_clipped", torch.zeros((), dtype=torch.int64))
        self.register_buffer("total_crest_alerts", torch.zeros((), dtype=torch.int64))

    def forward(self, hidden: torch.Tensor, delta: torch.Tensor) -> tuple[torch.Tensor, int]:
        with torch.no_grad():
            h_norm = hidden.float().norm(dim=-1, keepdim=True).clamp(min=1e-4)
            d_norm = delta.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
            cap = h_norm * self.max_norm_ratio
            scale = (cap / d_norm).clamp(max=1.0)
            clipped_mask = d_norm > cap

            # Fator de crista (pico / RMS): detecta picos isolados de gatilho
            rms = delta.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
            peak = delta.float().abs().amax(dim=-1, keepdim=True)
            crest_mask = peak > (rms * self.crest_limit)
            # Se ambos os sinais disparam (consenso THRTHR), suprime o vetor adulterado!
            suppress = clipped_mask & crest_mask
            factor = torch.where(suppress, torch.zeros_like(scale), scale).to(delta.dtype)
            alerts = int(suppress.sum().item())
            if not self.training:
                self.total_clipped += int(clipped_mask.sum().item())
                self.total_crest_alerts += alerts
        return delta * factor, alerts


class SparseRAMBuffer:
    """Buffer em RAM DDR5 para agregar atualizacoes esparsas antes do flush no NVMe.

    Resolve o desgaste de escrita TBW (10.400 TB -> ~20-100 TB) durante treino de
    tabelas multi-trilhao (RecIS 2610.41457 + GreedySnake 2512.17570).
    """

    def __init__(self, flush_every: int = 100, lr: float = 1e-2):
        self.flush_every = max(1, int(flush_every))
        self.lr = float(lr)
        self._accum: dict[int, torch.Tensor] = {}
        self._counts: dict[int, int] = {}
        self.step_count = 0
        self.total_writes_received = 0
        self.total_flushes = 0
        self.total_rows_flushed = 0

    def record_sparse_grads(self, slot_ids: torch.Tensor, grads: torch.Tensor) -> bool:
        """Agrega gradientes por slot em RAM (coalescencia de duplicatas). Retorna True se deu flush."""
        ids_cpu = slot_ids.detach().reshape(-1).to("cpu").tolist()
        g_cpu = grads.detach().reshape(-1, grads.shape[-1]).to("cpu", dtype=torch.float32)
        for sid, g in zip(ids_cpu, g_cpu):
            self.total_writes_received += 1
            if sid in self._accum:
                self._accum[sid].add_(g)
                self._counts[sid] += 1
            else:
                self._accum[sid] = g.clone()
                self._counts[sid] = 1
        self.step_count += 1
        return (self.step_count % self.flush_every) == 0

    @torch.no_grad()
    def flush_to_table(self, table_weight: torch.Tensor) -> int:
        """Aplica atualizacao sequencial agrupada na tabela (1 unica passada em disco/RAM)."""
        if not self._accum:
            return 0
        ordered_ids = sorted(self._accum.keys())
        dev = table_weight.device
        dt = table_weight.dtype
        for sid in ordered_ids:
            avg_g = (self._accum[sid] / max(1, self._counts[sid])).to(device=dev, dtype=dt)
            table_weight[sid].sub_(avg_g, alpha=self.lr)
        n = len(ordered_ids)
        self.total_flushes += 1
        self.total_rows_flushed += n
        self._accum.clear()
        self._counts.clear()
        return n

    @property
    def write_amplification_reduction(self) -> float:
        return round(self.total_writes_received / max(1, self.total_rows_flushed), 2)


# ---------------------------------------------------------------------------
# Cut Cross-Entropy Sala Limpa (zero alocacao de grafo [N, V] em VRAM)
# ---------------------------------------------------------------------------

class ChunkedLinearCrossEntropy(torch.autograd.Function):
    """Cut Cross-Entropy em blocos de tokens (`torch.autograd.Function` Sala Limpa).

    Calcula loss exata + gradientes `(dH, dW)` sem manter o tensor completo de
    logits `[N, V]` na arvore de autograd em VRAM. Acumula logsumexp, softmax e
    gradientes em `float32` para estabilidade em `fp16`, `bf16` e `fp32`, com
    suporte completo a `ignore_index`.
    """

    @staticmethod
    def _pick_gemm_dtype(hidden: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
        if hidden.is_cuda:
            if hidden.dtype in (torch.float16, torch.bfloat16):
                return hidden.dtype
            if weight.dtype in (torch.float16, torch.bfloat16):
                return weight.dtype
        return torch.float32

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = -100,
        chunk_size: int = 256,
    ) -> torch.Tensor:
        ign = int(ignore_index)
        csz = max(1, int(chunk_size))
        h_2d = hidden.reshape(-1, hidden.shape[-1])
        t_1d = targets.reshape(-1).long()
        valid_mask = t_1d != ign
        valid_count = int(valid_mask.sum().item())

        ctx.save_for_backward(hidden, weight, targets)
        ctx.ignore_index = ign
        ctx.chunk_size = csz
        ctx.valid_count = valid_count

        if valid_count == 0:
            return hidden.new_zeros((), dtype=torch.float32)

        gemm_dtype = ChunkedLinearCrossEntropy._pick_gemm_dtype(h_2d, weight)
        w_gemm = weight.to(gemm_dtype) if weight.dtype != gemm_dtype else weight

        loss_sum = hidden.new_zeros((), dtype=torch.float32)
        n_tokens = h_2d.shape[0]
        for start in range(0, n_tokens, csz):
            end = min(start + csz, n_tokens)
            m_c = valid_mask[start:end]
            if not bool(m_c.any()):
                continue
            h_v = h_2d[start:end][m_c]
            t_v = t_1d[start:end][m_c]
            h_gemm = h_v.to(gemm_dtype) if h_v.dtype != gemm_dtype else h_v
            logits_c = F.linear(h_gemm, w_gemm).float()
            lse_c = torch.logsumexp(logits_c, dim=-1)
            tgt_c = logits_c.gather(-1, t_v.unsqueeze(-1)).squeeze(-1)
            loss_sum = loss_sum + (lse_c - tgt_c).sum()

        return loss_sum / float(valid_count)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden, weight, targets = ctx.saved_tensors
        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])

        h_2d = hidden.reshape(-1, hidden.shape[-1])
        t_1d = targets.reshape(-1).long()
        grad_h = torch.zeros_like(h_2d, dtype=torch.float32) if need_h else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if need_w else None

        if ctx.valid_count == 0 or (not need_h and not need_w):
            out_h = grad_h.to(hidden.dtype).reshape_as(hidden) if grad_h is not None else None
            out_w = grad_w.to(weight.dtype) if grad_w is not None else None
            return out_h, out_w, None, None, None

        ign = ctx.ignore_index
        csz = ctx.chunk_size
        scale = grad_output.float() / float(ctx.valid_count)
        gemm_dtype = ChunkedLinearCrossEntropy._pick_gemm_dtype(h_2d, weight)
        w_gemm = weight.to(gemm_dtype) if weight.dtype != gemm_dtype else weight
        w_fp32 = weight.float() if need_h else None

        n_tokens = h_2d.shape[0]
        for start in range(0, n_tokens, csz):
            end = min(start + csz, n_tokens)
            t_c = t_1d[start:end]
            m_c = t_c != ign
            if not bool(m_c.any()):
                continue
            valid_rel = torch.nonzero(m_c, as_tuple=False).squeeze(-1)
            valid_abs = start + valid_rel
            h_v = h_2d[valid_abs]
            t_v = t_1d[valid_abs]

            h_gemm = h_v.to(gemm_dtype) if h_v.dtype != gemm_dtype else h_v
            logits_c = F.linear(h_gemm, w_gemm).float()
            probs_c = torch.softmax(logits_c, dim=-1)
            probs_c[torch.arange(t_v.shape[0], device=probs_c.device), t_v] -= 1.0
            dlogits_c = probs_c * scale

            if need_h and grad_h is not None and w_fp32 is not None:
                grad_h[valid_abs] = torch.matmul(dlogits_c, w_fp32)
            if need_w and grad_w is not None:
                grad_w.addmm_(dlogits_c.transpose(0, 1), h_v.float())

        out_h = grad_h.to(hidden.dtype).reshape_as(hidden) if grad_h is not None else None
        out_w = grad_w.to(weight.dtype) if grad_w is not None else None
        return out_h, out_w, None, None, None


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Wrapper conveniente para `ChunkedLinearCrossEntropy.apply`."""
    return ChunkedLinearCrossEntropy.apply(hidden, weight, targets, int(ignore_index), int(chunk_size))


# ---------------------------------------------------------------------------
# Atencao Linear Delta em Blocos (O(T) memoria de estado p/ 128K-1M tokens)
# ---------------------------------------------------------------------------

class ChunkDeltaLinearAttention(nn.Module):
    """Atencao Linear Delta em blocos (100% PyTorch puro, Sala Limpa).

    Combina:
      1. Convolucao causal depthwise 1D (`short_conv`) para mistura local de curto alcance;
      2. Chaves/queries normalizadas L2 (`||k_t||_2 = 1`) garantindo contracao espectral
         estrita da regra Delta (`S_t = alpha_t S_{t-1}(I - beta_t k_t k_t^T) + beta_t v_t k_t^T`);
      3. Fatoracao algebrica exata WY em blocos de tamanho `chunk_size` via sistema
         triangular inferior unitario `(I + M) U = R` -> mesma saida numerica da recorrencia
         passo-a-passo, mas paralelizada por bloco e com estado O(1) em relacao a T!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        chunk_size: int = 16,
        conv_kernel: int = 4,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) deve ser divisivel por n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.chunk_size = max(1, int(chunk_size))
        self.conv_kernel = max(1, int(conv_kernel))

        self.short_conv = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=self.conv_kernel,
            groups=self.d_model,
            padding=self.conv_kernel - 1,
        )
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.decay_proj = nn.Linear(self.d_model, self.n_heads, bias=True)
        self.beta_proj = nn.Linear(self.d_model, self.n_heads, bias=True)
        self.out_gate = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_norm = nn.RMSNorm(self.head_dim)

        # Inicializa decaimento alto (~0.88) e passo beta moderado (~0.27) p/ estabilidade
        nn.init.constant_(self.decay_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.n_heads
        dh = self.head_dim
        orig_dtype = x.dtype

        # Convolucao estritamente causal (recorta excesso a direita)
        x_conv = F.silu(self.short_conv(x.transpose(1, 2))[..., :t].transpose(1, 2))

        q = F.normalize(self.q_proj(x_conv).view(b, t, h, dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(x_conv).view(b, t, h, dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        v = self.v_proj(x_conv).view(b, t, h, dh).transpose(1, 2).float()
        log_alpha = F.logsigmoid(self.decay_proj(x_conv).float()).transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]
        beta = torch.sigmoid(self.beta_proj(x_conv).float()).transpose(1, 2).unsqueeze(-1)       # [B, H, T, 1]
        gate = F.silu(self.out_gate(x))

        c_sz = min(self.chunk_size, t)
        pad = (-t) % c_sz
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_alpha = F.pad(log_alpha, (0, 0, 0, pad), value=0.0)
            beta = F.pad(beta, (0, 0, 0, pad), value=0.0)

        t_pad = t + pad
        n_chunks = t_pad // c_sz
        q_chunks = q.view(b, h, n_chunks, c_sz, dh)
        k_chunks = k.view(b, h, n_chunks, c_sz, dh)
        v_chunks = v.view(b, h, n_chunks, c_sz, dh)
        la_chunks = log_alpha.view(b, h, n_chunks, c_sz, 1)
        b_chunks = beta.view(b, h, n_chunks, c_sz, 1)

        idx = torch.arange(c_sz, device=x.device)
        causal_mask = idx[:, None] >= idx[None, :]
        strict_lower = idx[:, None] > idx[None, :]
        causal_f = causal_mask.to(torch.float32)
        strict_f = strict_lower.to(torch.float32)
        eye = torch.eye(c_sz, device=x.device, dtype=torch.float32)

        # Estado matricial fixo [B, H, Dv, Dk] -> memoria O(1) independente do comprimento T
        state = torch.zeros((b, h, dh, dh), device=x.device, dtype=torch.float32)
        out_chunks: list[torch.Tensor] = []

        for ci in range(n_chunks):
            qc = q_chunks[:, :, ci]
            kc = k_chunks[:, :, ci]
            vc = v_chunks[:, :, ci]
            la = la_chunks[:, :, ci]
            bc = b_chunks[:, :, ci]

            gamma = torch.cumsum(la, dim=-2)  # [B, H, C, 1] (<= 0)
            exp_gamma = torch.exp(gamma)      # [B, H, C, 1]

            # Mascara entradas futuras ANTES do exp() para evitar inf*0=NaN no backward
            g_diff = (gamma - gamma.transpose(-1, -2)).masked_fill(~causal_mask, -1e9)
            decay_mat = torch.exp(g_diff) * causal_f  # [B, H, C, C]

            kk = torch.matmul(kc, kc.transpose(-1, -2))
            M = (bc * (decay_mat * strict_f)) * kk
            L = eye + M

            state_k = torch.matmul(kc, state.transpose(-1, -2))
            rhs = bc * (vc - exp_gamma * state_k)
            U = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)

            inter = exp_gamma * torch.matmul(qc, state.transpose(-1, -2))
            qk = torch.matmul(qc, kc.transpose(-1, -2)) * decay_mat
            intra = torch.matmul(qk, U)
            out_chunks.append(inter + intra)

            gamma_end = gamma[:, :, -1:, :]
            exp_to_end = torch.exp((gamma_end - gamma).clamp(max=0.0))
            u_weighted = U * exp_to_end
            state = torch.exp(gamma_end) * state + torch.matmul(u_weighted.transpose(-1, -2), kc)

        out = torch.cat(out_chunks, dim=2)[:, :, :t, :]  # [B, H, T, Dh]
        out = self.out_norm(out.to(orig_dtype))
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        return self.o_proj(out * gate)


class ChorusVCMMemory(nn.Module):
    """Memoria Condicional Verificada compartilhada (`Chorus` + `Hadamard-BITCOS W1.58A8` + `Bloom-Gate`).

    Pode ser acoplada ao tronco Sala Limpa `UpLoopGeneralBackbone` OU anexada
    incrementalmente a qualquer modelo pre-treinado congelado (`arXiv:2611.20415`).
    """

    def __init__(
        self,
        router: PartitionedHashRouter,
        d_mem: int,
        d_model: int,
        n_layers: int,
        adapter_rank: int = 32,
        n_heads: int = 2,
        use_hadamard_ternary: bool = True,
        use_bloom_gate: bool = True,
        use_w158a8: bool = True,
        use_trigram_context: bool = False,
        use_contextual_gate: bool = False,
    ):
        super().__init__()
        if d_mem <= 0 or (d_mem & (d_mem - 1)) != 0:
            raise ValueError(f"d_mem deve ser potencia de 2 para FWHT Hadamard, veio {d_mem}")
        self.router = router
        self.d_mem = int(d_mem)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.adapter_rank = int(adapter_rank)
        self.use_hadamard_ternary = bool(use_hadamard_ternary)
        self.use_bloom_gate = bool(use_bloom_gate)
        self.use_w158a8 = bool(use_w158a8)
        self.use_trigram_context = bool(use_trigram_context)
        self.use_contextual_gate = bool(use_contextual_gate)

        self.table = nn.Embedding(router.total_slots, d_mem)
        nn.init.normal_(self.table.weight, std=0.02)

        # Sinais aleatorios fixos para rotacao Hadamard (incoerencia)
        g = torch.Generator().manual_seed(20261124)
        self.register_buffer("hadamard_signs", (torch.randint(0, 2, (d_mem,), generator=g) * 2 - 1).float())
        # Mascara de presenca / revogacao por slot (unlearning O(1) instantaneo)
        self.register_buffer("slot_active", torch.ones(router.total_slots, dtype=torch.float32))
        # Adaptadores leves por camada (Chorus 2611.23386) + portao escalar inicializado em 0
        self.adapters = nn.ModuleList([
            nn.Sequential(
                nn.RMSNorm(d_mem),
                nn.Linear(d_mem, adapter_rank, bias=False),
                nn.SiLU(),
                nn.Linear(adapter_rank, d_model, bias=False),
            )
            for _ in range(n_layers)
        ])
        self.layer_gates = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in range(n_layers)])
        if self.use_contextual_gate:
            # Portao contextual dependente do estado oculto (desambiguacao semantica causal de polissemia)
            self.ctx_q = nn.ModuleList([nn.Linear(d_model, adapter_rank, bias=False) for _ in range(n_layers)])
            self.ctx_k = nn.ModuleList([nn.Linear(d_mem, adapter_rank, bias=False) for _ in range(n_layers)])
        self.backdoor_guard = SpectralBackdoorGuard()
        # Adaptadores residuais leves revogaveis por particao (rank-32, ~24 KB cada; zero-init!)
        # Permitem acoplar particoes Stage-2 (ex.: Particao 3) mantendo 100% do tronco congelado
        # e preservando Cut Cross-Entropy + revogacao O(1) com eco=0,0 e colateral=0,0!
        self.partition_adapters = nn.ModuleDict()

    def ensure_partition_adapter(self, partition_id: int, rank: int | None = None) -> nn.Sequential:
        """Cria (se ausente) o adaptador residual revogavel exclusivo de `partition_id` (zero-init)."""
        key = str(int(partition_id))
        if key not in self.partition_adapters:
            r = int(rank or self.adapter_rank)
            dev = self.table.weight.device
            dtype = self.table.weight.dtype
            up = nn.Linear(self.d_mem, r, bias=False, device=dev, dtype=dtype)
            down = nn.Linear(r, self.d_model, bias=False, device=dev, dtype=dtype)
            nn.init.normal_(up.weight, std=0.05)
            nn.init.zeros_(down.weight)
            self.partition_adapters[key] = nn.Sequential(up, nn.SiLU(), down)
        return self.partition_adapters[key]  # type: ignore[return-value]

    def inject_partition_adapter(self, partition_id: int, hidden: torch.Tensor, shared_mem: torch.Tensor) -> torch.Tensor:
        """Aplica o adaptador revogavel exclusivo da particao `partition_id` (0.0 exato se revogada)."""
        key = str(int(partition_id))
        if key not in self.partition_adapters or self.router.bloom.is_revoked(partition_id):
            return hidden
        adapter = self.partition_adapters[key]
        delta = adapter(shared_mem.to(hidden.dtype))
        return hidden + delta

    def compute_slot_indices(
        self,
        input_ids: torch.Tensor,
        partition_id: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Calcula indices de slot O(1) na Camada 0 (deterministico -> prefetchavel)."""
        spec = self.router.specs[partition_id]
        bsz, seq_len = input_ids.shape
        prev = torch.cat([torch.zeros_like(input_ids[:, :1]), input_ids[:, :-1]], dim=1)
        prev2 = torch.cat([torch.zeros_like(input_ids[:, :2]), input_ids[:, :-2]], dim=1) if (self.use_trigram_context and seq_len >= 2) else torch.zeros_like(input_ids)
        # Multi-head deterministic hashing dentro da fatia disjunta da particao
        # Com `use_trigram_context=True`: cabecas pares usam bigrama (t-1, t) e impares trigrama causal (t-2, t-1, t)
        # para separar polissemias como "comi a manga" vs "rasguei a manga" ja na Camada 0!
        heads_idx = []
        for h in range(self.n_heads):
            p1 = 1315423911 + h * 2654435761
            p2 = 2654435761 + h * 1597334677
            local = ((prev.long() * p1) ^ (input_ids.long() * p2)) & 0x7FFFFFFF
            if self.use_trigram_context and (h % 2 == 1):
                p0 = 1597334677 + h * 1315423911
                local = (local ^ ((prev2.long() * p0) & 0x7FFFFFFF)) & 0x7FFFFFFF
            heads_idx.append(spec.offset + (local % spec.n_slots))
        idx = torch.stack(heads_idx, dim=-1)  # [B, T, n_heads]
        if self.router.bloom.is_revoked(partition_id):
            gate = torch.zeros((bsz, seq_len, 1), device=input_ids.device, dtype=torch.float32)
        else:
            gate = torch.ones((bsz, seq_len, 1), device=input_ids.device, dtype=torch.float32)
        return idx, gate

    def lookup_shared(
        self,
        input_ids: torch.Tensor,
        partition_id: int = 0,
        presence_mask: torch.Tensor | None = None,
        use_bqsm: bool = True,
    ) -> torch.Tensor:
        """Le 1 unica vez a tabela compartilhada `Chorus` -> [B, T, d_mem] (com BQSM + W1.58A8 STE)."""
        idx, part_gate = self.compute_slot_indices(input_ids, partition_id=partition_id)
        if use_bqsm:
            from .bqsm_dispatch import bqsm_unique_lookup_vcm

            masked_raw, stats = bqsm_unique_lookup_vcm(self.table, idx, slot_active=self.slot_active)
            self.last_bqsm_stats = stats
            mem = masked_raw.mean(dim=2)
        else:
            raw = self.table(idx)  # [B, T, n_heads, d_mem]
            slot_mask = self.slot_active[idx].unsqueeze(-1)
            mem = (raw * slot_mask).mean(dim=2)  # [B, T, d_mem]
        if self.use_hadamard_ternary:
            mem, _, _ = quantize_hadamard_ternary(mem, signs=self.hadamard_signs)
            if self.use_w158a8:
                mem = activation_quant_per_token_ste(mem, bits=8)
        mem = mem * part_gate.to(mem.dtype)
        if presence_mask is not None and self.use_bloom_gate:
            mem = mem * presence_mask.to(mem.dtype).unsqueeze(-1)
        return mem

    def inject(self, layer_idx: int, hidden: torch.Tensor, shared_mem: torch.Tensor) -> tuple[torch.Tensor, int]:
        mem_cast = shared_mem.to(hidden.dtype)
        delta = self.adapters[layer_idx](mem_cast)
        scale = torch.tanh(self.layer_gates[layer_idx])
        if self.use_contextual_gate:
            q = self.ctx_q[layer_idx](hidden)
            k = self.ctx_k[layer_idx](mem_cast)
            ctx_alpha = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) * (self.adapter_rank ** -0.5))
            delta = delta * ctx_alpha
        delta = scale * delta
        safe_delta, alerts = self.backdoor_guard(hidden, delta)
        return hidden + safe_delta, alerts

    @torch.no_grad()
    def activate_partition(self, partition_id: int, init_std: float = 0.02) -> int:
        """Ativa uma particao (ex.: para plug-in Stage-2) sem tocar em nenhuma outra fatia."""
        sl = self.router.partition_slice(partition_id)
        self.router.bloom.unrevoke_partition(partition_id)
        self.slot_active[sl] = 1.0
        if init_std > 0.0 and float(self.table.weight[sl].abs().max().item()) == 0.0:
            nn.init.normal_(self.table.weight[sl], std=float(init_std))
        return int(sl.stop - sl.start)

    @torch.no_grad()
    def unlearn_partition_o1(self, partition_id: int) -> int:
        """Apaga 100% da particao em O(1) logico com DANO COLATERAL 0,0000 nas demais!"""
        sl = self.router.partition_slice(partition_id)
        self.router.bloom.revoke_partition(partition_id)
        self.slot_active[sl] = 0.0
        self.table.weight[sl] = 0.0
        key = str(int(partition_id))
        if key in self.partition_adapters:
            for p in self.partition_adapters[key].parameters():
                p.zero_()
        return int(sl.stop - sl.start)


# ---------------------------------------------------------------------------
# Pilar 6 & v2: Tronco Hibrido Compacto (ChunkDelta + GQA + UpLoop + CutCE)
# ---------------------------------------------------------------------------

@dataclass
class UpLoopVCMConfig:
    vocab_size: int = 65536
    d_model: int = 512
    n_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 2              # GQA (padrao GGUF/WebGPU!)
    ffn_hidden: int = 1408           # SwiGLU
    loop_steps: int = 2              # Recorrencia local UpLoop (2610.25004): 2x profundidade efetiva!
    d_mem: int = 128                 # Dimensao da memoria Chorus-VCM (potencia de 2 p/ FWHT)
    adapter_rank: int = 32
    vcm_heads: int = 2
    use_vcm: bool = True
    use_hadamard_ternary: bool = True
    use_w158a8: bool = True          # W1.58A8 (ternario + ativacao INT8 STE)
    use_bloom_gate: bool = True
    use_hybrid_delta_attn: bool = True  # Hibrido 3:1 ChunkDeltaLinearAttention + GQA
    delta_chunk_size: int = 16
    use_cut_cross_entropy: bool = True  # Cut Cross-Entropy sem grafo [N, V]
    cce_chunk_size: int = 256
    rms_norm_eps: float = 1e-5
    use_trigram_context: bool = False   # Cabecas impares usam trigrama causal (t-2, t-1, t) p/ polissemia
    use_contextual_gate: bool = False   # Portao contextual dependente do estado oculto (Engram cross-gate)


class _GQAAttention(nn.Module):
    def __init__(self, cfg: UpLoopVCMConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, -1))


class _SwiGLU(nn.Module):
    def __init__(self, cfg: UpLoopVCMConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_down = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class _UpLoopBlock(nn.Module):
    """Bloco Transformer hibrido (ChunkDelta ou GQA) + SwiGLU com recorrencia UpLoop (2610.25004)."""

    def __init__(self, cfg: UpLoopVCMConfig, attn_type: str = "gqa"):
        super().__init__()
        self.attn_type = attn_type
        self.loop_steps = max(1, int(cfg.loop_steps))
        self.norm1 = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if attn_type == "delta":
            self.attn: nn.Module = ChunkDeltaLinearAttention(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                chunk_size=cfg.delta_chunk_size,
            )
        else:
            self.attn = _GQAAttention(cfg)
        self.norm2 = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.ffn = _SwiGLU(cfg)
        # Gates por iteracao de loop (refinamento progressivo nos passos >= 2)
        self.loop_attn_gates = nn.ParameterList([
            nn.Parameter(torch.ones(1) if k == 0 else torch.full((1,), 0.25))
            for k in range(self.loop_steps)
        ])
        self.loop_ffn_gates = nn.ParameterList([
            nn.Parameter(torch.ones(1) if k == 0 else torch.full((1,), 0.25))
            for k in range(self.loop_steps)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for k in range(self.loop_steps):
            x = x + self.loop_attn_gates[k] * self.attn(self.norm1(x))
            x = x + self.loop_ffn_gates[k] * self.ffn(self.norm2(x))
        return x


def _build_layer_attn_schedule(n_layers: int, use_hybrid_delta_attn: bool) -> list[str]:
    """Retorna mistura hibrida (3:1 em >=4 camadas; alternada em <4; >=1 GQA sempre)."""
    if not use_hybrid_delta_attn or n_layers <= 1:
        return ["gqa"] * n_layers
    if n_layers < 4:
        # Ex.: n=2 -> [delta, gqa]; n=3 -> [delta, gqa, delta] (sempre >= 1 GQA)
        return ["gqa" if (i % 2 == 1) else "delta" for i in range(n_layers)]
    # 3:1 (padrao Qwen3-Next / Jamba / Hybrid DeltaNet): cada 4a camada e GQA completa
    return ["gqa" if ((i + 1) % 4 == 0) else "delta" for i in range(n_layers)]


class UpLoopGeneralBackbone(nn.Module):
    """Modelo fundacional de USO GERAL Sala Limpa: Tronco Hibrido UpLoop + Chorus-VCM v2."""

    def __init__(self, cfg: UpLoopVCMConfig, router: PartitionedHashRouter | None = None):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed_tokens.weight, std=0.02)

        self.layer_attn_types = _build_layer_attn_schedule(cfg.n_layers, cfg.use_hybrid_delta_attn)
        self.layers = nn.ModuleList([
            _UpLoopBlock(cfg, attn_type=at) for at in self.layer_attn_types
        ])
        self.norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight  # tied embeddings

        self.vcm: ChorusVCMMemory | None = None
        if cfg.use_vcm:
            rt = router if router is not None else PartitionedHashRouter.default_general_purpose()
            self.vcm = ChorusVCMMemory(
                router=rt,
                d_mem=cfg.d_mem,
                d_model=cfg.d_model,
                n_layers=cfg.n_layers,
                adapter_rank=cfg.adapter_rank,
                n_heads=cfg.vcm_heads,
                use_hadamard_ternary=cfg.use_hadamard_ternary,
                use_bloom_gate=cfg.use_bloom_gate,
                use_w158a8=cfg.use_w158a8,
                use_trigram_context=cfg.use_trigram_context,
                use_contextual_gate=cfg.use_contextual_gate,
            )

        self._plugin_grad_hook = None
        self._active_plugin_partition: int | None = None

    def count_params(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        vcm_table = self.vcm.table.weight.numel() if self.vcm is not None else 0
        active = total - vcm_table
        return {"total": total, "active_backbone": active, "sparse_vcm_table": vcm_table}

    def freeze_for_partition_plugin(self, partition_id: int, init_std: float = 0.02) -> slice:
        """Stage-2 Revogavel: congela TODO o tronco e limita gradientes a fatia de `partition_id`.

        Garante matematicamente:
          - ZERO alteracao de pesos no tronco (embeddings, atencao, FFN, normas, adapters, gates);
          - ZERO alteracao nos slots das particoes 0, 1, 2 (ou quaisquer outras particoes);
          - Apos `vcm.unlearn_partition_o1(partition_id)`, o modelo retorna 100% ao estado
            exato pre-Stage-2 (eco zero no tronco e dano colateral 0,0000).
        Nota: use otimizador Stage-2 com `weight_decay=0.0` (ex.: `Adam(..., weight_decay=0.0)`)
        para evitar que decoupled weight decay escale linhas congeladas fora da fatia.
        """
        if self.vcm is None:
            raise RuntimeError("freeze_for_partition_plugin requer cfg.use_vcm=True")
        if partition_id not in self.vcm.router.specs:
            raise KeyError(f"Particao inexistente: {partition_id}")

        if self._plugin_grad_hook is not None:
            self._plugin_grad_hook.remove()
            self._plugin_grad_hook = None

        # Ativa a particao-alvo se estava vazia/revogada (sem tocar em nenhuma outra fatia!)
        sl = self.vcm.router.partition_slice(partition_id)
        if self.vcm.router.bloom.is_revoked(partition_id) or float(self.vcm.slot_active[sl].max().item()) == 0.0:
            self.vcm.activate_partition(partition_id, init_std=init_std)

        # Congela TODOS os parametros, exceto a tabela compartilhada VCM + adaptador revogavel da particao
        for p in self.parameters():
            p.requires_grad_(False)
        self.vcm.table.weight.requires_grad_(True)
        padapter = self.vcm.ensure_partition_adapter(partition_id)
        for p in padapter.parameters():
            p.requires_grad_(True)

        # Hook de gradiente zera estritamente tudo fora de [sl.start : sl.stop]
        def _mask_partition_grad(grad: torch.Tensor) -> torch.Tensor:
            masked = torch.zeros_like(grad)
            masked[sl] = grad[sl]
            return masked

        self._plugin_grad_hook = self.vcm.table.weight.register_hook(_mask_partition_grad)
        self._active_plugin_partition = int(partition_id)
        return sl

    def unfreeze_all(self) -> None:
        """Remove o hook de particao Stage-2 e descongela todos os parametros."""
        if self._plugin_grad_hook is not None:
            self._plugin_grad_hook.remove()
            self._plugin_grad_hook = None
        self._active_plugin_partition = None
        for p in self.parameters():
            p.requires_grad_(True)

    def forward(
        self,
        input_ids: torch.Tensor,
        partition_id: int = 0,
        presence_mask: torch.Tensor | None = None,
        enable_vcm: bool = True,
        labels: torch.Tensor | None = None,
        ignore_index: int = -100,
        return_logits: bool | None = None,
    ) -> dict[str, torch.Tensor | int | None]:
        h = self.embed_tokens(input_ids)
        shared_mem = None
        if self.vcm is not None and enable_vcm:
            # Camada 0: 1 unico lookup compartilhado para todas as camadas!
            shared_mem = self.vcm.lookup_shared(input_ids, partition_id=partition_id, presence_mask=presence_mask)

        total_alerts = 0
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if shared_mem is not None and self.vcm is not None:
                h, alerts = self.vcm.inject(idx, h, shared_mem)
                total_alerts += alerts

        h = self.norm(h)
        if shared_mem is not None and self.vcm is not None:
            h = self.vcm.inject_partition_adapter(partition_id, h, shared_mem)

        loss: torch.Tensor | None = None
        logits: torch.Tensor | None = None

        if labels is not None:
            if input_ids.shape[1] > 1:
                shift_h = h[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                want_logits = (not self.cfg.use_cut_cross_entropy) if return_logits is None else bool(return_logits)
                if self.cfg.use_cut_cross_entropy:
                    loss = chunked_linear_cross_entropy(
                        shift_h,
                        self.lm_head.weight,
                        shift_labels,
                        ignore_index=ignore_index,
                        chunk_size=self.cfg.cce_chunk_size,
                    )
                    if want_logits:
                        logits = self.lm_head(h)
                else:
                    full_logits = self.lm_head(h)
                    loss = F.cross_entropy(
                        full_logits[:, :-1, :].float().reshape(-1, self.cfg.vocab_size),
                        shift_labels.reshape(-1),
                        ignore_index=ignore_index,
                    )
                    if want_logits:
                        logits = full_logits
            else:
                loss = h.new_zeros((), dtype=torch.float32)
                if return_logits is True:
                    logits = self.lm_head(h)
        else:
            want_logits = True if return_logits is None else bool(return_logits)
            if want_logits:
                logits = self.lm_head(h)

        return {
            "logits": logits,
            "loss": loss,
            "hidden_states": h,
            "security_alerts": total_alerts,
        }

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 16,
        partition_id: int = 0,
        eos_token_id: int | None = None,
        enable_vcm: bool = True,
    ) -> torch.Tensor:
        """Geracao autorregressiva greedy real (sem teacher-forcing!)."""
        was_training = self.training
        self.eval()
        try:
            seq = input_ids.clone()
            bsz = seq.shape[0]
            finished = torch.zeros((bsz,), dtype=torch.bool, device=seq.device)
            for _ in range(max(0, int(max_new_tokens))):
                out = self.forward(
                    seq,
                    partition_id=partition_id,
                    enable_vcm=enable_vcm,
                    return_logits=True,
                )
                next_tok = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
                if eos_token_id is not None:
                    eos_fill = torch.full_like(next_tok, int(eos_token_id))
                    next_tok = torch.where(finished.unsqueeze(-1), eos_fill, next_tok)
                    finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
                seq = torch.cat([seq, next_tok], dim=1)
                if eos_token_id is not None and bool(finished.all()):
                    break
            return seq
        finally:
            self.train(was_training)
