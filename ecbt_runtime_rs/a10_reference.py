# -*- coding: utf-8 -*-
"""a10_reference.py - Portable forward-only PyTorch reference implementation for ECBT a10-Fast.

Strictly inference-only (zero training loops, zero optimizers, zero loss/backprop utilities).
Matches `ecbt_runtime_rs/src/model_a10.rs` tensor names, shapes, and forward math 1:1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class A10AttentionConfig:
    num_attention_heads: int = 16
    q_lora_rank: int = 256
    kv_lora_rank: int = 128
    qk_nope_head_dim: int = 64
    qk_rope_head_dim: int = 32
    v_head_dim: int = 64
    qk_norm: bool = False


@dataclass
class A10MoEConfig:
    n_routed_experts: int = 1
    num_experts_per_tok: int = 1
    moe_intermediate_size: int = 2816
    routed_expert_hidden_size: int | None = 512
    latent_moe_use_norm: bool = True
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0


@dataclass
class A10RopeConfig:
    rope_theta: float = 10000.0
    rope_type: str = "yarn"
    factor: float = 32.0
    original_max_position_embeddings: int = 4096
    beta_fast: float = 1.0
    beta_slow: float = 1.0
    mscale: float = 1.0
    mscale_all_dim: float = 1.0


@dataclass
class A10BlockConfig:
    full_attention_layers_per_group: int = 16
    linear_attention_layers_per_group: int = 0
    recurrent_attention_layers_per_group: int = 0


@dataclass
class ECBTConfig:
    vocab_size: int = 65536
    hidden_size: int = 1024
    intermediate_size: int = 2816
    num_hidden_layers: int = 16
    max_position_embeddings: int = 8192
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    attention: A10AttentionConfig = field(default_factory=A10AttentionConfig)
    moe: A10MoEConfig = field(default_factory=A10MoEConfig)
    rope: A10RopeConfig = field(default_factory=A10RopeConfig)
    block: A10BlockConfig = field(default_factory=A10BlockConfig)

    @classmethod
    def student_a10_dense(cls) -> "ECBTConfig":
        """Canonical 206M a10-Fast architecture configuration."""
        return cls()

    @classmethod
    def from_ecbtq4_dict(cls, data: dict[str, Any]) -> "ECBTConfig":
        """Build an ECBTConfig from an ECBTQ4 header config dictionary."""
        base = cls.student_a10_dense()
        re_hidden = data.get("routed_expert_hidden_size", base.moe.routed_expert_hidden_size)
        return cls(
            vocab_size=int(data.get("vocab_size", base.vocab_size)),
            hidden_size=int(data.get("hidden_size", base.hidden_size)),
            intermediate_size=int(data.get("moe_intermediate_size", base.intermediate_size)),
            num_hidden_layers=int(data.get("num_hidden_layers", base.num_hidden_layers)),
            max_position_embeddings=int(data.get("max_position_embeddings", base.max_position_embeddings)),
            rms_norm_eps=float(data.get("rms_norm_eps", base.rms_norm_eps)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", base.tie_word_embeddings)),
            attention=A10AttentionConfig(
                num_attention_heads=int(data.get("num_attention_heads", base.attention.num_attention_heads)),
                q_lora_rank=int(data.get("q_lora_rank", base.attention.q_lora_rank)),
                kv_lora_rank=int(data.get("kv_lora_rank", base.attention.kv_lora_rank)),
                qk_nope_head_dim=int(data.get("qk_nope_head_dim", base.attention.qk_nope_head_dim)),
                qk_rope_head_dim=int(data.get("qk_rope_head_dim", base.attention.qk_rope_head_dim)),
                v_head_dim=int(data.get("v_head_dim", base.attention.v_head_dim)),
                qk_norm=bool(data.get("qk_norm", base.attention.qk_norm)),
            ),
            moe=A10MoEConfig(
                n_routed_experts=int(data.get("n_routed_experts", base.moe.n_routed_experts)),
                num_experts_per_tok=int(data.get("num_experts_per_tok", base.moe.num_experts_per_tok)),
                moe_intermediate_size=int(data.get("moe_intermediate_size", base.moe.moe_intermediate_size)),
                routed_expert_hidden_size=(int(re_hidden) if re_hidden is not None else None),
                latent_moe_use_norm=bool(data.get("latent_moe_use_norm", base.moe.latent_moe_use_norm)),
                norm_topk_prob=bool(data.get("norm_topk_prob", base.moe.norm_topk_prob)),
                routed_scaling_factor=float(data.get("routed_scaling_factor", base.moe.routed_scaling_factor)),
            ),
            rope=A10RopeConfig(
                rope_theta=float(data.get("rope_theta", base.rope.rope_theta)),
                rope_type=str(data.get("rope_type", base.rope.rope_type)),
                factor=float(data.get("rope_factor", base.rope.factor)),
                original_max_position_embeddings=int(
                    data.get("rope_orig_max_pos", base.rope.original_max_position_embeddings)
                ),
                beta_fast=float(data.get("rope_beta_fast", base.rope.beta_fast)),
                beta_slow=float(data.get("rope_beta_slow", base.rope.beta_slow)),
                mscale=float(data.get("rope_mscale", base.rope.mscale)),
                mscale_all_dim=float(data.get("rope_mscale_all_dim", base.rope.mscale_all_dim)),
            ),
            block=A10BlockConfig(
                full_attention_layers_per_group=int(data.get("num_hidden_layers", base.num_hidden_layers)),
                linear_attention_layers_per_group=0,
                recurrent_attention_layers_per_group=0,
            ),
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight.float()).to(dtype=x.dtype)


class YarnRotaryEmbedding(nn.Module):
    """Precomputed cos/sin rotary tables matching `RopeCache::new` in `model_a10.rs`."""

    def __init__(self, cfg: ECBTConfig, cache_len: int | None = None) -> None:
        super().__init__()
        dim = int(cfg.attention.qk_rope_head_dim)
        if dim <= 0 or dim % 2 != 0:
            raise ValueError(f"qk_rope_head_dim must be positive even, got {dim}")
        half = dim // 2
        max_seq_len = max(1, int(cache_len if cache_len is not None else min(cfg.max_position_embeddings, 2048)))

        if cfg.rope.rope_type == "none":
            cos = torch.ones((max_seq_len, dim), dtype=torch.float32)
            sin = torch.zeros((max_seq_len, dim), dtype=torch.float32)
        else:
            inv_freq = torch.zeros(half, dtype=torch.float32)
            mscale = 1.0
            theta = float(cfg.rope.rope_theta)
            if cfg.rope.rope_type == "yarn":
                low_raw = math.floor(
                    dim
                    * math.log(float(cfg.rope.original_max_position_embeddings) / (2.0 * math.pi * float(cfg.rope.beta_slow)))
                    / (2.0 * math.log(theta))
                )
                high_raw = math.ceil(
                    dim
                    * math.log(float(cfg.rope.original_max_position_embeddings) / (2.0 * math.pi * float(cfg.rope.beta_fast)))
                    / (2.0 * math.log(theta))
                )
                low = max(0, int(low_raw))
                high = min(half, max(0, int(high_raw)))
                span = float(max(1, high - low))
                for i in range(half):
                    ar = float(2 * i)
                    freq_extra = 1.0 / (theta ** (ar / float(dim)))
                    freq_inter = 1.0 / (theta ** ((ar / float(dim)) * float(cfg.rope.factor)))
                    ramp = min(1.0, max(0.0, (float(i) - float(low)) / span))
                    inv_freq[i] = float(freq_extra * (1.0 - ramp) + freq_inter * ramp)
                if cfg.rope.mscale != 1.0 or cfg.rope.mscale_all_dim != 1.0:
                    if cfg.rope.mscale_all_dim == 0.0:
                        mscale = 0.1 * float(cfg.rope.mscale) * math.log(float(cfg.rope.factor)) + 1.0
                    else:
                        mscale = float(cfg.rope.mscale)
            else:
                for i in range(half):
                    ar = float(2 * i)
                    inv_freq[i] = float(1.0 / (theta ** (ar / float(dim))))

            positions = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
            angles = positions * inv_freq.unsqueeze(0)
            c_half = torch.cos(angles) * mscale
            s_half = torch.sin(angles) * mscale
            cos = torch.cat([c_half, c_half], dim=-1)
            sin = torch.cat([s_half, s_half], dim=-1)

        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def forward(self, start_pos: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self.cos_cached[start_pos : start_pos + seq_len]
        sin = self.sin_cached[start_pos : start_pos + seq_len]
        return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    out0 = x0 * cos[..., :half] - x1 * sin[..., :half]
    out1 = x1 * cos[..., half:] + x0 * sin[..., half:]
    return torch.cat([out0, out1], dim=-1)


class GatedMLA(nn.Module):
    def __init__(self, cfg: ECBTConfig) -> None:
        super().__init__()
        h = int(cfg.hidden_size)
        nh = int(cfg.attention.num_attention_heads)
        self.num_heads = nh
        self.q_lora_rank = int(cfg.attention.q_lora_rank)
        self.kv_lora_rank = int(cfg.attention.kv_lora_rank)
        self.qk_nope_head_dim = int(cfg.attention.qk_nope_head_dim)
        self.qk_rope_head_dim = int(cfg.attention.qk_rope_head_dim)
        self.head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = int(cfg.attention.v_head_dim)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_a_proj = nn.Linear(h, self.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=cfg.rms_norm_eps)
        self.q_b_proj = nn.Linear(self.q_lora_rank, nh * self.head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(h, self.kv_lora_rank + self.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=cfg.rms_norm_eps)
        self.kv_b_proj = nn.Linear(self.kv_lora_rank, nh * (self.qk_nope_head_dim + self.v_head_dim), bias=False)

        self.o_proj = nn.Linear(nh * self.v_head_dim, h, bias=False)
        self.g_proj = nn.Linear(h, nh * self.v_head_dim, bias=False)
        self.g_norm = RMSNorm(self.v_head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        x_norm: torch.Tensor,
        rope: YarnRotaryEmbedding,
        past_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x_norm.shape
        past_len = 0 if past_kv is None else int(past_kv[0].shape[2])

        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x_norm)))
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        cos, sin = rope(past_len, seq_len)
        cos = cos.to(device=x_norm.device, dtype=x_norm.dtype)
        sin = sin.to(device=x_norm.device, dtype=x_norm.dtype)
        q_pe = apply_rope(q_pe, cos, sin)

        kv_raw = self.kv_a_proj_with_mqa(x_norm)
        kv_c_raw, k_pe_raw = kv_raw.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_c = self.kv_a_layernorm(kv_c_raw)
        k_pe = apply_rope(k_pe_raw.unsqueeze(1), cos, sin)

        kv_b = self.kv_b_proj(kv_c).view(
            bsz, seq_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        ).transpose(1, 2)
        k_nope, v = kv_b.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        if past_kv is not None:
            k_nope = torch.cat([past_kv[0], k_nope], dim=2)
            k_pe = torch.cat([past_kv[1], k_pe], dim=2)
            v = torch.cat([past_kv[2], v], dim=2)

        present_kv = (k_nope, k_pe, v) if use_cache else None

        q_full = torch.cat([q_nope, q_pe], dim=-1)
        k_full = torch.cat([k_nope, k_pe.expand(-1, self.num_heads, -1, -1)], dim=-1)
        scores = torch.matmul(q_full, k_full.transpose(-2, -1)) * self.scale

        total_len = k_full.shape[2]
        q_pos = torch.arange(past_len, past_len + seq_len, device=x_norm.device).unsqueeze(1)
        k_pos = torch.arange(total_len, device=x_norm.device).unsqueeze(0)
        causal_mask = k_pos > q_pos
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_w = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn_w, v).transpose(1, 2)

        gate_raw = self.g_proj(x_norm).view(bsz, seq_len, self.num_heads, self.v_head_dim)
        gate = torch.sigmoid(self.g_norm(gate_raw))
        ctx = (ctx * gate).reshape(bsz, seq_len, self.num_heads * self.v_head_dim)
        return self.o_proj(ctx), present_kv


class BlockAttentionResidual(nn.Module):
    def __init__(self, hidden_size: int, num_streams: int = 3) -> None:
        super().__init__()
        self.gates = nn.ParameterList(
            [nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32)) for _ in range(num_streams)]
        )

    def forward(self, hidden: torch.Tensor, residual_streams: list[torch.Tensor]) -> torch.Tensor:
        out = hidden
        for s_idx, stream in enumerate(residual_streams):
            out = out + torch.sigmoid(self.gates[s_idx]).to(dtype=hidden.dtype) * stream
        return out


class SwiGLUExpert(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LatentMoELayer(nn.Module):
    def __init__(self, cfg: ECBTConfig) -> None:
        super().__init__()
        h = int(cfg.hidden_size)
        moe_h = int(cfg.moe.routed_expert_hidden_size) if cfg.moe.routed_expert_hidden_size is not None else h
        self.n_routed_experts = int(cfg.moe.n_routed_experts)
        self.num_experts_per_tok = int(cfg.moe.num_experts_per_tok)
        self.norm_topk_prob = bool(cfg.moe.norm_topk_prob)
        self.routed_scaling_factor = float(cfg.moe.routed_scaling_factor)

        self.router = nn.Linear(h, self.n_routed_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(moe_h, int(cfg.moe.moe_intermediate_size)) for _ in range(self.n_routed_experts)]
        )
        if cfg.moe.routed_expert_hidden_size is not None:
            self.routed_expert_down_proj: nn.Linear | None = nn.Linear(h, moe_h, bias=False)
            self.routed_expert_up_proj: nn.Linear | None = nn.Linear(moe_h, h, bias=False)
            self.routed_expert_norm: RMSNorm | None = (
                RMSNorm(moe_h, eps=cfg.rms_norm_eps) if cfg.moe.latent_moe_use_norm else None
            )
        else:
            self.routed_expert_down_proj = None
            self.routed_expert_up_proj = None
            self.routed_expert_norm = None

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        r_scores = torch.sigmoid(self.router(x_norm))
        topk_vals, topk_idx = torch.topk(r_scores, k=self.num_experts_per_tok, dim=-1)
        if self.norm_topk_prob:
            topk_vals = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-8)
        topk_vals = topk_vals * self.routed_scaling_factor

        moe_in = self.routed_expert_down_proj(x_norm) if self.routed_expert_down_proj is not None else x_norm
        moe_acc = torch.zeros_like(moe_in)

        if self.n_routed_experts == 1:
            moe_acc = self.experts[0](moe_in) * topk_vals
        else:
            for eid, expert in enumerate(self.experts):
                mask = topk_idx == eid
                if mask.any():
                    weight = (topk_vals * mask.to(dtype=topk_vals.dtype)).sum(dim=-1, keepdim=True)
                    moe_acc = moe_acc + expert(moe_in) * weight

        if self.routed_expert_up_proj is not None:
            if self.routed_expert_norm is not None:
                return self.routed_expert_up_proj(self.routed_expert_norm(moe_acc))
            return self.routed_expert_up_proj(moe_acc)
        return moe_acc


class A10DecoderLayer(nn.Module):
    def __init__(self, cfg: ECBTConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attention = GatedMLA(cfg)
        self.block_residual = BlockAttentionResidual(cfg.hidden_size, num_streams=3)
        self.moe_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.moe = LatentMoELayer(cfg)


class A10ModelBackbone(nn.Module):
    def __init__(self, cfg: ECBTConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([A10DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rope = YarnRotaryEmbedding(cfg)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        hidden = self.embed_tokens(input_ids)
        residual_streams: list[torch.Tensor] = []
        next_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for idx, layer in enumerate(self.layers):
            past_kv = None if past_key_values is None else past_key_values[idx]
            x_norm = layer.attn_norm(hidden)
            attn_out, present_kv = layer.attention(x_norm, self.rope, past_kv=past_kv, use_cache=use_cache)
            if use_cache and present_kv is not None:
                next_cache.append(present_kv)

            hidden = hidden + attn_out
            hidden = layer.block_residual(hidden, residual_streams)
            residual_streams.append(attn_out)
            if len(residual_streams) > 3:
                residual_streams.pop(0)

            moe_out = layer.moe(layer.moe_norm(hidden))
            hidden = hidden + moe_out

        hidden = self.norm(hidden)
        if use_cache:
            return hidden, next_cache
        return hidden


class ECBTForCausalLM(nn.Module):
    """Forward-only reference PyTorch model for ECBT a10-Fast."""

    def __init__(self, cfg: ECBTConfig) -> None:
        super().__init__()
        self.config = cfg
        self.model = A10ModelBackbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self._init_reference_weights()
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def _init_reference_weights(self) -> None:
        with torch.no_grad():
            for mod in self.modules():
                if isinstance(mod, nn.Linear):
                    nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                elif isinstance(mod, nn.Embedding):
                    nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        if use_cache:
            hidden, next_cache = self.model(input_ids, past_key_values=past_key_values, use_cache=True)
            return self.lm_head(hidden), next_cache
        hidden = self.model(input_ids, past_key_values=past_key_values, use_cache=False)
        return self.lm_head(hidden)
