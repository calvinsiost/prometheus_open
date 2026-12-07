//! Clean-room faithful Rust forward pass for ECBT `a10-Fast` (`ECBTConfig.student_a10_dense()`, 206M params).
//!
//! Matches PyTorch `ECBTForCausalLM` (`ecbt/models/{ecbt_model,language_model,attention/gated_mla,
//! attention/block_residual,attention/rope,blocks/rmsnorm,blocks/full_attn_block,moe/moe_layer}.py`)
//! supporting BOTH exact FP32 (for `< 1e-4` PyTorch parity) and symmetric group-32 Q4_0 weights.

use std::f64::consts::PI;
use std::path::Path;

use crate::json::JsonValue;
use crate::quant_q4::{
    matvec_f32, matvec_q4, matvec_q4_q8, matvec_q4_q8_scalar, matvec_q4_scalar, EcbtQ4Archive,
    Q4Matrix, TensorDtype,
};

#[derive(Clone, Debug)]
pub struct A10Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,

    // GatedMLA
    pub num_attention_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub qk_norm: bool,

    // Latent dense FFN / MoELayer
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub routed_expert_hidden_size: Option<usize>,
    pub latent_moe_use_norm: bool,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,

    // RoPE (YaRN / standard / none)
    pub rope_theta: f32,
    pub rope_type: String,
    pub rope_factor: f32,
    pub rope_orig_max_pos: usize,
    pub rope_beta_fast: f32,
    pub rope_beta_slow: f32,
    pub rope_mscale: f32,
    pub rope_mscale_all_dim: f32,
}

impl A10Config {
    /// Exact `ECBTConfig.student_a10_dense()` (206,161,920 params).
    pub fn student_a10_dense() -> Self {
        Self {
            vocab_size: 65536,
            hidden_size: 1024,
            num_hidden_layers: 16,
            max_position_embeddings: 8192,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
            num_attention_heads: 16,
            q_lora_rank: 256,
            kv_lora_rank: 128,
            qk_nope_head_dim: 64,
            qk_rope_head_dim: 32,
            v_head_dim: 64,
            qk_norm: false,
            n_routed_experts: 1,
            num_experts_per_tok: 1,
            moe_intermediate_size: 2816,
            routed_expert_hidden_size: Some(512),
            latent_moe_use_norm: true,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            rope_theta: 10000.0,
            rope_type: "yarn".to_string(),
            rope_factor: 32.0,
            rope_orig_max_pos: 4096,
            rope_beta_fast: 1.0,
            rope_beta_slow: 1.0,
            rope_mscale: 1.0,
            rope_mscale_all_dim: 1.0,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn moe_hidden_size(&self) -> usize {
        self.routed_expert_hidden_size.unwrap_or(self.hidden_size)
    }

    pub fn from_json(j: &JsonValue) -> Result<Self, String> {
        let get_u = |k: &str, def: usize| -> usize {
            j.get(k).and_then(|v| v.as_usize()).unwrap_or(def)
        };
        let get_f = |k: &str, def: f32| -> f32 {
            j.get(k).and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(def)
        };
        let get_b = |k: &str, def: bool| -> bool {
            j.get(k).and_then(|v| v.as_bool()).unwrap_or(def)
        };
        let def = Self::student_a10_dense();
        let routed_expert_hidden_size = match j.get("routed_expert_hidden_size") {
            Some(JsonValue::Null) => None,
            Some(v) => v.as_usize(),
            None => def.routed_expert_hidden_size,
        };
        Ok(Self {
            vocab_size: get_u("vocab_size", def.vocab_size),
            hidden_size: get_u("hidden_size", def.hidden_size),
            num_hidden_layers: get_u("num_hidden_layers", def.num_hidden_layers),
            max_position_embeddings: get_u("max_position_embeddings", def.max_position_embeddings),
            rms_norm_eps: get_f("rms_norm_eps", def.rms_norm_eps),
            tie_word_embeddings: get_b("tie_word_embeddings", def.tie_word_embeddings),
            num_attention_heads: get_u("num_attention_heads", def.num_attention_heads),
            q_lora_rank: get_u("q_lora_rank", def.q_lora_rank),
            kv_lora_rank: get_u("kv_lora_rank", def.kv_lora_rank),
            qk_nope_head_dim: get_u("qk_nope_head_dim", def.qk_nope_head_dim),
            qk_rope_head_dim: get_u("qk_rope_head_dim", def.qk_rope_head_dim),
            v_head_dim: get_u("v_head_dim", def.v_head_dim),
            qk_norm: get_b("qk_norm", def.qk_norm),
            n_routed_experts: get_u("n_routed_experts", def.n_routed_experts),
            num_experts_per_tok: get_u("num_experts_per_tok", def.num_experts_per_tok),
            moe_intermediate_size: get_u("moe_intermediate_size", def.moe_intermediate_size),
            routed_expert_hidden_size,
            latent_moe_use_norm: get_b("latent_moe_use_norm", def.latent_moe_use_norm),
            norm_topk_prob: get_b("norm_topk_prob", def.norm_topk_prob),
            routed_scaling_factor: get_f("routed_scaling_factor", def.routed_scaling_factor),
            rope_theta: get_f("rope_theta", def.rope_theta),
            rope_type: j
                .get("rope_type")
                .and_then(|v| v.as_str())
                .unwrap_or(&def.rope_type)
                .to_string(),
            rope_factor: get_f("rope_factor", def.rope_factor),
            rope_orig_max_pos: get_u("rope_orig_max_pos", def.rope_orig_max_pos),
            rope_beta_fast: get_f("rope_beta_fast", def.rope_beta_fast),
            rope_beta_slow: get_f("rope_beta_slow", def.rope_beta_slow),
            rope_mscale: get_f("rope_mscale", def.rope_mscale),
            rope_mscale_all_dim: get_f("rope_mscale_all_dim", def.rope_mscale_all_dim),
        })
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("vocab_size", JsonValue::Number(self.vocab_size as f64)),
            ("hidden_size", JsonValue::Number(self.hidden_size as f64)),
            ("num_hidden_layers", JsonValue::Number(self.num_hidden_layers as f64)),
            ("max_position_embeddings", JsonValue::Number(self.max_position_embeddings as f64)),
            ("rms_norm_eps", JsonValue::Number(self.rms_norm_eps as f64)),
            ("tie_word_embeddings", JsonValue::Bool(self.tie_word_embeddings)),
            ("num_attention_heads", JsonValue::Number(self.num_attention_heads as f64)),
            ("q_lora_rank", JsonValue::Number(self.q_lora_rank as f64)),
            ("kv_lora_rank", JsonValue::Number(self.kv_lora_rank as f64)),
            ("qk_nope_head_dim", JsonValue::Number(self.qk_nope_head_dim as f64)),
            ("qk_rope_head_dim", JsonValue::Number(self.qk_rope_head_dim as f64)),
            ("v_head_dim", JsonValue::Number(self.v_head_dim as f64)),
            ("qk_norm", JsonValue::Bool(self.qk_norm)),
            ("n_routed_experts", JsonValue::Number(self.n_routed_experts as f64)),
            ("num_experts_per_tok", JsonValue::Number(self.num_experts_per_tok as f64)),
            ("moe_intermediate_size", JsonValue::Number(self.moe_intermediate_size as f64)),
            (
                "routed_expert_hidden_size",
                match self.routed_expert_hidden_size {
                    Some(v) => JsonValue::Number(v as f64),
                    None => JsonValue::Null,
                },
            ),
            ("latent_moe_use_norm", JsonValue::Bool(self.latent_moe_use_norm)),
            ("norm_topk_prob", JsonValue::Bool(self.norm_topk_prob)),
            ("routed_scaling_factor", JsonValue::Number(self.routed_scaling_factor as f64)),
            ("rope_theta", JsonValue::Number(self.rope_theta as f64)),
            ("rope_type", JsonValue::String(self.rope_type.clone())),
            ("rope_factor", JsonValue::Number(self.rope_factor as f64)),
            ("rope_orig_max_pos", JsonValue::Number(self.rope_orig_max_pos as f64)),
            ("rope_beta_fast", JsonValue::Number(self.rope_beta_fast as f64)),
            ("rope_beta_slow", JsonValue::Number(self.rope_beta_slow as f64)),
            ("rope_mscale", JsonValue::Number(self.rope_mscale as f64)),
            ("rope_mscale_all_dim", JsonValue::Number(self.rope_mscale_all_dim as f64)),
        ])
    }
}

/// Linear weight matrix stored either as FP32 (for exact PyTorch parity) or Q4_0 (for fast CPU inference).
#[derive(Clone, Debug)]
pub enum WeightMatrix {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Q4(Q4Matrix),
}

impl WeightMatrix {
    pub fn rows(&self) -> usize {
        match self {
            WeightMatrix::F32 { rows, .. } => *rows,
            WeightMatrix::Q4(m) => m.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            WeightMatrix::F32 { cols, .. } => *cols,
            WeightMatrix::Q4(m) => m.cols,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            WeightMatrix::F32 { data, .. } => data.len() * 4,
            WeightMatrix::Q4(m) => m.data.len(),
        }
    }

    pub fn param_count(&self) -> usize {
        self.rows() * self.cols()
    }

    pub fn from_f32(rows: usize, cols: usize, data: Vec<f32>, quantize_q4: bool) -> Self {
        assert_eq!(data.len(), rows * cols);
        if quantize_q4 {
            WeightMatrix::Q4(Q4Matrix::quantize_row_major(&data, rows, cols))
        } else {
            WeightMatrix::F32 { rows, cols, data }
        }
    }

    pub fn from_archive(arc: &EcbtQ4Archive, name: &str) -> Result<Self, String> {
        let meta = arc
            .find(name)
            .ok_or_else(|| format!("missing weight tensor '{}'", name))?;
        if meta.shape.len() != 2 {
            return Err(format!("weight tensor '{}' must be 2D, got {:?}", name, meta.shape));
        }
        match meta.dtype {
            TensorDtype::F32 => Ok(WeightMatrix::F32 {
                rows: meta.shape[0],
                cols: meta.shape[1],
                data: arc.get_f32(name)?,
            }),
            TensorDtype::Q4_0 => Ok(WeightMatrix::Q4(arc.get_q4(name)?)),
        }
    }

    #[inline]
    pub fn matvec(&self, x: &[f32], out: &mut [f32], n_threads: usize, use_q8_act: bool, force_scalar: bool) {
        match self {
            WeightMatrix::F32 { rows, cols, data } => {
                matvec_f32(data, *rows, *cols, x, out, n_threads);
            }
            WeightMatrix::Q4(m) => {
                if use_q8_act {
                    if force_scalar {
                        matvec_q4_q8_scalar(m, x, out, n_threads);
                    } else {
                        matvec_q4_q8(m, x, out, n_threads);
                    }
                } else if force_scalar {
                    matvec_q4_scalar(m, x, out, n_threads);
                } else {
                    matvec_q4(m, x, out, n_threads);
                }
            }
        }
    }

    #[inline]
    pub fn embed_row(&self, row: usize, out: &mut [f32]) {
        match self {
            WeightMatrix::F32 { cols, data, .. } => {
                let s = row * *cols;
                out[..*cols].copy_from_slice(&data[s..s + *cols]);
            }
            WeightMatrix::Q4(m) => {
                m.dequantize_row(row, out);
            }
        }
    }
}

#[inline]
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv_rms = 1.0 / (sum_sq / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Precomputed Rotary Position Embeddings matching `ecbt/models/attention/rope.py`.
#[derive(Clone, Debug)]
pub struct RopeCache {
    pub dim: usize,
    pub max_seq_len: usize,
    pub cos: Vec<f32>, // [max_seq_len * dim]
    pub sin: Vec<f32>, // [max_seq_len * dim]
}

impl RopeCache {
    pub fn new(cfg: &A10Config, cache_len: usize) -> Self {
        let dim = cfg.qk_rope_head_dim;
        assert!(dim > 0 && dim % 2 == 0, "qk_rope_head_dim must be positive even");
        let half = dim / 2;
        let max_seq_len = cache_len.max(1);

        if cfg.rope_type == "none" {
            return Self {
                dim,
                max_seq_len,
                cos: vec![1.0f32; max_seq_len * dim],
                sin: vec![0.0f32; max_seq_len * dim],
            };
        }

        let mut inv_freq = vec![0.0f32; half];
        let mut mscale = 1.0f32;
        let base = cfg.rope_theta as f64;

        if cfg.rope_type == "yarn" {
            let low_raw = ((dim as f64)
                * ((cfg.rope_orig_max_pos as f64) / (2.0 * PI * (cfg.rope_beta_slow as f64))).ln()
                / (2.0 * base.ln()))
            .floor() as isize;
            let high_raw = ((dim as f64)
                * ((cfg.rope_orig_max_pos as f64) / (2.0 * PI * (cfg.rope_beta_fast as f64))).ln()
                / (2.0 * base.ln()))
            .ceil() as isize;
            let low = low_raw.max(0) as usize;
            let high = (high_raw.max(0) as usize).min(half);
            let span = high.saturating_sub(low).max(1) as f32;

            for i in 0..half {
                let ar = (2 * i) as f32;
                let freq_extra = 1.0 / cfg.rope_theta.powf(ar / (dim as f32));
                let freq_inter = 1.0 / cfg.rope_theta.powf((ar / (dim as f32)) * cfg.rope_factor);
                let ramp = ((i as f32 - low as f32) / span).clamp(0.0, 1.0);
                inv_freq[i] = freq_extra * (1.0 - ramp) + freq_inter * ramp;
            }
            if cfg.rope_mscale != 1.0 || cfg.rope_mscale_all_dim != 1.0 {
                mscale = if cfg.rope_mscale_all_dim == 0.0 {
                    0.1 * cfg.rope_mscale * cfg.rope_factor.ln() + 1.0
                } else {
                    cfg.rope_mscale
                };
            }
        } else {
            for i in 0..half {
                let ar = (2 * i) as f32;
                inv_freq[i] = 1.0 / cfg.rope_theta.powf(ar / (dim as f32));
            }
        }

        let mut cos = vec![0.0f32; max_seq_len * dim];
        let mut sin = vec![0.0f32; max_seq_len * dim];
        for pos in 0..max_seq_len {
            let p = pos as f32;
            let base_idx = pos * dim;
            for i in 0..half {
                let angle = p * inv_freq[i];
                let c = angle.cos() * mscale;
                let s = angle.sin() * mscale;
                cos[base_idx + i] = c;
                cos[base_idx + half + i] = c;
                sin[base_idx + i] = s;
                sin[base_idx + half + i] = s;
            }
        }

        Self {
            dim,
            max_seq_len,
            cos,
            sin,
        }
    }

    #[inline]
    pub fn cos_at(&self, pos: usize) -> &[f32] {
        &self.cos[pos * self.dim..(pos + 1) * self.dim]
    }

    #[inline]
    pub fn sin_at(&self, pos: usize) -> &[f32] {
        &self.sin[pos * self.dim..(pos + 1) * self.dim]
    }
}

/// In-place RoPE rotation matching `GatedMLA._apply_rope_q` / `_apply_rope_k` (`_rotate_half`).
#[inline]
pub fn apply_rope_inplace(vec: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = vec.len() / 2;
    for j in 0..half {
        let x0 = vec[j];
        let x1 = vec[half + j];
        vec[j] = x0 * cos[j] - x1 * sin[j];
        vec[half + j] = x1 * cos[half + j] + x0 * sin[half + j];
    }
}

#[derive(Clone, Debug)]
pub struct ExpertWeights {
    pub gate_proj: WeightMatrix, // [moe_intermediate, moe_hidden]
    pub up_proj: WeightMatrix,   // [moe_intermediate, moe_hidden]
    pub down_proj: WeightMatrix, // [moe_hidden, moe_intermediate]
}

impl ExpertWeights {
    pub fn memory_bytes(&self) -> usize {
        self.gate_proj.memory_bytes() + self.up_proj.memory_bytes() + self.down_proj.memory_bytes()
    }
    pub fn param_count(&self) -> usize {
        self.gate_proj.param_count() + self.up_proj.param_count() + self.down_proj.param_count()
    }
}

#[derive(Clone, Debug)]
pub struct A10Layer {
    pub attn_norm: Vec<f32>,
    // GatedMLA
    pub q_a_proj: WeightMatrix,
    pub q_a_layernorm: Vec<f32>,
    pub q_b_proj: WeightMatrix,
    pub kv_a_proj_with_mqa: WeightMatrix,
    pub kv_a_layernorm: Vec<f32>,
    pub kv_b_proj: WeightMatrix,
    pub o_proj: WeightMatrix,
    pub g_proj: WeightMatrix,
    pub g_norm: Vec<f32>,
    // BlockAttentionResidual (3 streams)
    pub block_res_gates: [Vec<f32>; 3],
    // MoELayer (Latent Dense FFN)
    pub moe_norm: Vec<f32>,
    pub router_weight: Vec<f32>, // [n_routed_experts * hidden_size]
    pub experts: Vec<ExpertWeights>,
    pub routed_expert_down_proj: Option<WeightMatrix>,
    pub routed_expert_up_proj: Option<WeightMatrix>,
    pub routed_expert_norm: Option<Vec<f32>>,
}

impl A10Layer {
    pub fn memory_bytes(&self) -> usize {
        let mut b = (self.attn_norm.len()
            + self.q_a_layernorm.len()
            + self.kv_a_layernorm.len()
            + self.g_norm.len()
            + self.moe_norm.len()
            + self.router_weight.len()
            + self.block_res_gates.iter().map(|g| g.len()).sum::<usize>()
            + self.routed_expert_norm.as_ref().map_or(0, |v| v.len()))
            * 4;
        b += self.q_a_proj.memory_bytes()
            + self.q_b_proj.memory_bytes()
            + self.kv_a_proj_with_mqa.memory_bytes()
            + self.kv_b_proj.memory_bytes()
            + self.o_proj.memory_bytes()
            + self.g_proj.memory_bytes();
        for e in &self.experts {
            b += e.memory_bytes();
        }
        if let Some(m) = &self.routed_expert_down_proj {
            b += m.memory_bytes();
        }
        if let Some(m) = &self.routed_expert_up_proj {
            b += m.memory_bytes();
        }
        b
    }

    pub fn param_count(&self) -> usize {
        let mut p = self.attn_norm.len()
            + self.q_a_layernorm.len()
            + self.kv_a_layernorm.len()
            + self.g_norm.len()
            + self.moe_norm.len()
            + self.router_weight.len()
            + self.block_res_gates.iter().map(|g| g.len()).sum::<usize>()
            + self.routed_expert_norm.as_ref().map_or(0, |v| v.len());
        p += self.q_a_proj.param_count()
            + self.q_b_proj.param_count()
            + self.kv_a_proj_with_mqa.param_count()
            + self.kv_b_proj.param_count()
            + self.o_proj.param_count()
            + self.g_proj.param_count();
        for e in &self.experts {
            p += e.param_count();
        }
        if let Some(m) = &self.routed_expert_down_proj {
            p += m.param_count();
        }
        if let Some(m) = &self.routed_expert_up_proj {
            p += m.param_count();
        }
        p
    }
}

/// Incremental per-layer MLA KV cache (stores pre-expanded `k_nope`/`v` + shared `k_pe` for O(1) decode steps,
/// mathematically identical to re-applying `kv_b_proj` over cached `kv_compressed`).
#[derive(Clone, Debug)]
pub struct LayerKvCache {
    pub len: usize,
    pub k_nope: Vec<f32>, // [len * num_heads * qk_nope_head_dim]
    pub k_pe: Vec<f32>,   // [len * qk_rope_head_dim]
    pub v: Vec<f32>,      // [len * num_heads * v_head_dim]
}

impl LayerKvCache {
    pub fn new() -> Self {
        Self {
            len: 0,
            k_nope: Vec::new(),
            k_pe: Vec::new(),
            v: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
        self.k_nope.clear();
        self.k_pe.clear();
        self.v.clear();
    }
}

impl Default for LayerKvCache {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Debug)]
pub struct A10KvCache {
    pub layers: Vec<LayerKvCache>,
}

impl A10KvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: (0..num_layers).map(|_| LayerKvCache::new()).collect(),
        }
    }

    pub fn seq_len(&self) -> usize {
        self.layers.first().map_or(0, |l| l.len)
    }

    pub fn clear(&mut self) {
        for l in &mut self.layers {
            l.clear();
        }
    }
}

pub struct A10Model {
    pub config: A10Config,
    pub embed_tokens: WeightMatrix,
    pub lm_head: Option<WeightMatrix>, // None when tie_word_embeddings == true
    pub layers: Vec<A10Layer>,
    pub final_norm: Vec<f32>,
    pub rope: RopeCache,
    pub use_q8_activations: bool,
    pub force_scalar: bool,
    pub n_threads: usize,
}

impl A10Model {
    pub fn memory_bytes(&self) -> usize {
        let mut b = self.embed_tokens.memory_bytes()
            + self.lm_head.as_ref().map_or(0, |m| m.memory_bytes())
            + self.final_norm.len() * 4;
        for l in &self.layers {
            b += l.memory_bytes();
        }
        b
    }

    pub fn param_count(&self) -> usize {
        let mut p = self.embed_tokens.param_count()
            + self.lm_head.as_ref().map_or(0, |m| m.param_count())
            + self.final_norm.len();
        for l in &self.layers {
            p += l.param_count();
        }
        p
    }

    pub fn from_ecbtq4_path(path: &Path) -> Result<(Self, String), String> {
        let arc = EcbtQ4Archive::load_verified(path)?;
        let sha = arc.sha256_hex.clone();
        let model = Self::from_ecbtq4_archive(&arc)?;
        Ok((model, sha))
    }

    pub fn from_ecbtq4_archive(arc: &EcbtQ4Archive) -> Result<Self, String> {
        let cfg = A10Config::from_json(&arc.config)?;
        let embed_tokens = WeightMatrix::from_archive(arc, "model.embed_tokens.weight")?;
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(WeightMatrix::from_archive(arc, "lm_head.weight")?)
        };
        let final_norm = arc.get_f32("model.norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{}", i);
            let mut experts = Vec::with_capacity(cfg.n_routed_experts);
            for e in 0..cfg.n_routed_experts {
                experts.push(ExpertWeights {
                    gate_proj: WeightMatrix::from_archive(arc, &format!("{}.moe.experts.{}.gate_proj.weight", p, e))?,
                    up_proj: WeightMatrix::from_archive(arc, &format!("{}.moe.experts.{}.up_proj.weight", p, e))?,
                    down_proj: WeightMatrix::from_archive(arc, &format!("{}.moe.experts.{}.down_proj.weight", p, e))?,
                });
            }
            let (down_proj, up_proj, latent_norm) = if cfg.routed_expert_hidden_size.is_some() {
                (
                    Some(WeightMatrix::from_archive(arc, &format!("{}.moe.routed_expert_down_proj.weight", p))?),
                    Some(WeightMatrix::from_archive(arc, &format!("{}.moe.routed_expert_up_proj.weight", p))?),
                    if cfg.latent_moe_use_norm {
                        Some(arc.get_f32(&format!("{}.moe.routed_expert_norm.weight", p))?)
                    } else {
                        None
                    },
                )
            } else {
                (None, None, None)
            };

            layers.push(A10Layer {
                attn_norm: arc.get_f32(&format!("{}.attn_norm.weight", p))?,
                q_a_proj: WeightMatrix::from_archive(arc, &format!("{}.attention.q_a_proj.weight", p))?,
                q_a_layernorm: arc.get_f32(&format!("{}.attention.q_a_layernorm.weight", p))?,
                q_b_proj: WeightMatrix::from_archive(arc, &format!("{}.attention.q_b_proj.weight", p))?,
                kv_a_proj_with_mqa: WeightMatrix::from_archive(arc, &format!("{}.attention.kv_a_proj_with_mqa.weight", p))?,
                kv_a_layernorm: arc.get_f32(&format!("{}.attention.kv_a_layernorm.weight", p))?,
                kv_b_proj: WeightMatrix::from_archive(arc, &format!("{}.attention.kv_b_proj.weight", p))?,
                o_proj: WeightMatrix::from_archive(arc, &format!("{}.attention.o_proj.weight", p))?,
                g_proj: WeightMatrix::from_archive(arc, &format!("{}.attention.g_proj.weight", p))?,
                g_norm: arc.get_f32(&format!("{}.attention.g_norm.weight", p))?,
                block_res_gates: [
                    arc.get_f32(&format!("{}.block_residual.gates.0", p))?,
                    arc.get_f32(&format!("{}.block_residual.gates.1", p))?,
                    arc.get_f32(&format!("{}.block_residual.gates.2", p))?,
                ],
                moe_norm: arc.get_f32(&format!("{}.moe_norm.weight", p))?,
                router_weight: arc.get_f32(&format!("{}.moe.router.weight", p))?,
                experts,
                routed_expert_down_proj: down_proj,
                routed_expert_up_proj: up_proj,
                routed_expert_norm: latent_norm,
            });
        }

        let rope_len = cfg.max_position_embeddings.min(8192);
        let rope = RopeCache::new(&cfg, rope_len);
        Ok(Self {
            config: cfg,
            embed_tokens,
            lm_head,
            layers,
            final_norm,
            rope,
            use_q8_activations: false,
            force_scalar: false,
            n_threads: 2,
        })
    }

    /// Build from a JSON parity fixture exported by `export_pt_to_ecbtq4.py`.
    pub fn from_json_weights(cfg_json: &JsonValue, weights: &JsonValue, quantize_q4: bool) -> Result<Self, String> {
        let cfg = A10Config::from_json(cfg_json)?;
        let get_vec = |name: &str| -> Result<Vec<f32>, String> {
            weights
                .get(name)
                .ok_or_else(|| format!("missing weight '{}' in JSON fixture", name))?
                .as_f32_vec()
        };
        let get_mat = |name: &str, rows: usize, cols: usize| -> Result<WeightMatrix, String> {
            let v = get_vec(name)?;
            if v.len() != rows * cols {
                return Err(format!("shape mismatch for '{}': got {}, expected {}x{}", name, v.len(), rows, cols));
            }
            Ok(WeightMatrix::from_f32(rows, cols, v, quantize_q4))
        };

        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim();
        let moe_h = cfg.moe_hidden_size();

        let embed_tokens = get_mat("model.embed_tokens.weight", cfg.vocab_size, h)?;
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(get_mat("lm_head.weight", cfg.vocab_size, h)?)
        };
        let final_norm = get_vec("model.norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{}", i);
            let mut experts = Vec::with_capacity(cfg.n_routed_experts);
            for e in 0..cfg.n_routed_experts {
                experts.push(ExpertWeights {
                    gate_proj: get_mat(&format!("{}.moe.experts.{}.gate_proj.weight", p, e), cfg.moe_intermediate_size, moe_h)?,
                    up_proj: get_mat(&format!("{}.moe.experts.{}.up_proj.weight", p, e), cfg.moe_intermediate_size, moe_h)?,
                    down_proj: get_mat(&format!("{}.moe.experts.{}.down_proj.weight", p, e), moe_h, cfg.moe_intermediate_size)?,
                });
            }
            let (down_proj, up_proj, latent_norm) = if cfg.routed_expert_hidden_size.is_some() {
                (
                    Some(get_mat(&format!("{}.moe.routed_expert_down_proj.weight", p), moe_h, h)?),
                    Some(get_mat(&format!("{}.moe.routed_expert_up_proj.weight", p), h, moe_h)?),
                    if cfg.latent_moe_use_norm {
                        Some(get_vec(&format!("{}.moe.routed_expert_norm.weight", p))?)
                    } else {
                        None
                    },
                )
            } else {
                (None, None, None)
            };

            layers.push(A10Layer {
                attn_norm: get_vec(&format!("{}.attn_norm.weight", p))?,
                q_a_proj: get_mat(&format!("{}.attention.q_a_proj.weight", p), cfg.q_lora_rank, h)?,
                q_a_layernorm: get_vec(&format!("{}.attention.q_a_layernorm.weight", p))?,
                q_b_proj: get_mat(&format!("{}.attention.q_b_proj.weight", p), nh * hd, cfg.q_lora_rank)?,
                kv_a_proj_with_mqa: get_mat(&format!("{}.attention.kv_a_proj_with_mqa.weight", p), cfg.kv_lora_rank + cfg.qk_rope_head_dim, h)?,
                kv_a_layernorm: get_vec(&format!("{}.attention.kv_a_layernorm.weight", p))?,
                kv_b_proj: get_mat(&format!("{}.attention.kv_b_proj.weight", p), nh * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank)?,
                o_proj: get_mat(&format!("{}.attention.o_proj.weight", p), h, nh * cfg.v_head_dim)?,
                g_proj: get_mat(&format!("{}.attention.g_proj.weight", p), nh * cfg.v_head_dim, h)?,
                g_norm: get_vec(&format!("{}.attention.g_norm.weight", p))?,
                block_res_gates: [
                    get_vec(&format!("{}.block_residual.gates.0", p))?,
                    get_vec(&format!("{}.block_residual.gates.1", p))?,
                    get_vec(&format!("{}.block_residual.gates.2", p))?,
                ],
                moe_norm: get_vec(&format!("{}.moe_norm.weight", p))?,
                router_weight: get_vec(&format!("{}.moe.router.weight", p))?,
                experts,
                routed_expert_down_proj: down_proj,
                routed_expert_up_proj: up_proj,
                routed_expert_norm: latent_norm,
            });
        }

        let rope = RopeCache::new(&cfg, cfg.max_position_embeddings.min(2048));
        Ok(Self {
            config: cfg,
            embed_tokens,
            lm_head,
            layers,
            final_norm,
            rope,
            use_q8_activations: false,
            force_scalar: false,
            n_threads: 2,
        })
    }

    /// Construct a fast deterministic synthetic `A10Model` (for honest architectural benchmarks without giant files).
    pub fn new_synthetic(cfg: A10Config, quantize_q4: bool, seed: u64) -> Self {
        let mut st = seed;
        let mut next_mat = |rows: usize, cols: usize, scale: f32| -> WeightMatrix {
            if quantize_q4 {
                // Fill Q4_0 blocks directly without allocating giant temporary FP32 buffer!
                let bpr = cols.div_ceil(crate::quant_q4::Q4_BLOCK_SIZE);
                let mut data = vec![0u8; rows * bpr * crate::quant_q4::Q4_BLOCK_BYTES];
                let scale_h = crate::quant_q4::f32_to_f16(scale / 7.0).to_le_bytes();
                for r in 0..rows {
                    let row_off = r * bpr * crate::quant_q4::Q4_BLOCK_BYTES;
                    for b in 0..bpr {
                        let off = row_off + b * crate::quant_q4::Q4_BLOCK_BYTES;
                        data[off] = scale_h[0];
                        data[off + 1] = scale_h[1];
                        for k in 0..16 {
                            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            let u0 = (((st >> 32) % 15) as u8) + 1;
                            let u1 = (((st >> 40) % 15) as u8) + 1;
                            data[off + 2 + k] = (u0 & 0x0f) | ((u1 & 0x0f) << 4);
                        }
                    }
                }
                WeightMatrix::Q4(Q4Matrix {
                    rows,
                    cols,
                    blocks_per_row: bpr,
                    data,
                })
            } else {
                let mut v = vec![0.0f32; rows * cols];
                for x in &mut v {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = ((st >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
                    *x = u * scale;
                }
                WeightMatrix::F32 { rows, cols, data: v }
            }
        };

        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim();
        let moe_h = cfg.moe_hidden_size();

        let embed_tokens = next_mat(cfg.vocab_size, h, 0.02);
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(next_mat(cfg.vocab_size, h, 0.02))
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            let mut experts = Vec::with_capacity(cfg.n_routed_experts);
            for _ in 0..cfg.n_routed_experts {
                experts.push(ExpertWeights {
                    gate_proj: next_mat(cfg.moe_intermediate_size, moe_h, 0.02),
                    up_proj: next_mat(cfg.moe_intermediate_size, moe_h, 0.02),
                    down_proj: next_mat(moe_h, cfg.moe_intermediate_size, 0.02),
                });
            }
            let (down_proj, up_proj, latent_norm) = if cfg.routed_expert_hidden_size.is_some() {
                (
                    Some(next_mat(moe_h, h, 0.02)),
                    Some(next_mat(h, moe_h, 0.02)),
                    if cfg.latent_moe_use_norm {
                        Some(vec![1.0f32; moe_h])
                    } else {
                        None
                    },
                )
            } else {
                (None, None, None)
            };

            layers.push(A10Layer {
                attn_norm: vec![1.0f32; h],
                q_a_proj: next_mat(cfg.q_lora_rank, h, 0.02),
                q_a_layernorm: vec![1.0f32; cfg.q_lora_rank],
                q_b_proj: next_mat(nh * hd, cfg.q_lora_rank, 0.02),
                kv_a_proj_with_mqa: next_mat(cfg.kv_lora_rank + cfg.qk_rope_head_dim, h, 0.02),
                kv_a_layernorm: vec![1.0f32; cfg.kv_lora_rank],
                kv_b_proj: next_mat(nh * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank, 0.02),
                o_proj: next_mat(h, nh * cfg.v_head_dim, 0.02),
                g_proj: next_mat(nh * cfg.v_head_dim, h, 0.02),
                g_norm: vec![1.0f32; cfg.v_head_dim],
                block_res_gates: [vec![0.0f32; h], vec![0.0f32; h], vec![0.0f32; h]],
                moe_norm: vec![1.0f32; h],
                router_weight: vec![0.01f32; cfg.n_routed_experts * h],
                experts,
                routed_expert_down_proj: down_proj,
                routed_expert_up_proj: up_proj,
                routed_expert_norm: latent_norm,
            });
        }

        let rope = RopeCache::new(&cfg, cfg.max_position_embeddings.min(2048));
        Self {
            config: cfg,
            embed_tokens,
            lm_head,
            layers,
            final_norm: vec![1.0f32; h],
            rope,
            use_q8_activations: false,
            force_scalar: false,
            n_threads: 2,
        }
    }

    /// Forward pass returning final hidden states `[seq_len * hidden_size]` (updating optional KV cache).
    pub fn forward_hidden(
        &self,
        input_ids: &[usize],
        mut cache: Option<&mut A10KvCache>,
    ) -> Vec<f32> {
        let seq_len = input_ids.len();
        let h = self.config.hidden_size;
        let nh = self.config.num_attention_heads;
        let qk_nope = self.config.qk_nope_head_dim;
        let qk_rope = self.config.qk_rope_head_dim;
        let hd = qk_nope + qk_rope;
        let vd = self.config.v_head_dim;
        let eps = self.config.rms_norm_eps;
        let scale = 1.0 / (hd as f32).sqrt();
        let moe_h = self.config.moe_hidden_size();
        let moe_inter = self.config.moe_intermediate_size;
        let nt = self.n_threads;
        let q8 = self.use_q8_activations;
        let fs = self.force_scalar;

        let past_len = cache.as_ref().map_or(0, |c| c.seq_len());

        let mut hidden = vec![0.0f32; seq_len * h];
        for (t, &tid) in input_ids.iter().enumerate() {
            self.embed_tokens.embed_row(tid, &mut hidden[t * h..(t + 1) * h]);
        }

        // Reusable scratch buffers
        let mut x_norm = vec![0.0f32; h];
        let mut q_a = vec![0.0f32; self.config.q_lora_rank];
        let mut q_a_norm = vec![0.0f32; self.config.q_lora_rank];
        let mut q_full = vec![0.0f32; nh * hd];
        let mut kv_raw = vec![0.0f32; self.config.kv_lora_rank + qk_rope];
        let mut kv_c_norm = vec![0.0f32; self.config.kv_lora_rank];
        let mut kv_b = vec![0.0f32; nh * (qk_nope + vd)];
        let mut gate_raw = vec![0.0f32; nh * vd];
        let mut gate_head = vec![0.0f32; vd];
        let mut ctx_flat = vec![0.0f32; nh * vd];
        let mut attn_tok_out = vec![0.0f32; h];
        let mut attn_out_seq = vec![0.0f32; seq_len * h];
        let mut scores = Vec::new();

        // MoE scratch
        let mut moe_in = vec![0.0f32; moe_h];
        let mut moe_acc = vec![0.0f32; moe_h];
        let mut moe_normed = vec![0.0f32; moe_h];
        let mut moe_out = vec![0.0f32; h];
        let mut gate_buf = vec![0.0f32; moe_inter];
        let mut up_buf = vec![0.0f32; moe_inter];
        let mut exp_out = vec![0.0f32; moe_h];

        // BlockAttentionResidual stream history (capped to last 3 layers)
        let mut residual_streams: Vec<Vec<f32>> = Vec::with_capacity(4);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Prepare layer KV storage (either persistent cache or ephemeral local cache)
            let mut ephemeral_kv = if cache.is_none() {
                Some(LayerKvCache::new())
            } else {
                None
            };
            let kv_store: &mut LayerKvCache = match cache.as_deref_mut() {
                Some(c) => &mut c.layers[layer_idx],
                None => ephemeral_kv.as_mut().unwrap(),
            };

            // 1. Attention over seq_len tokens (causal with incremental KV cache)
            for t in 0..seq_len {
                let pos = past_len + t;
                let h_tok = &hidden[t * h..(t + 1) * h];
                rms_norm(h_tok, &layer.attn_norm, eps, &mut x_norm);

                // Q projection + RoPE
                layer.q_a_proj.matvec(&x_norm, &mut q_a, nt, q8, fs);
                rms_norm(&q_a, &layer.q_a_layernorm, eps, &mut q_a_norm);
                layer.q_b_proj.matvec(&q_a_norm, &mut q_full, nt, q8, fs);
                let cos_p = self.rope.cos_at(pos);
                let sin_p = self.rope.sin_at(pos);
                for head in 0..nh {
                    let q_pe = &mut q_full[head * hd + qk_nope..(head + 1) * hd];
                    apply_rope_inplace(q_pe, cos_p, sin_p);
                }

                // KV compressed + MQA k_pe + RoPE
                layer.kv_a_proj_with_mqa.matvec(&x_norm, &mut kv_raw, nt, q8, fs);
                rms_norm(&kv_raw[..self.config.kv_lora_rank], &layer.kv_a_layernorm, eps, &mut kv_c_norm);
                let mut k_pe_tok = kv_raw[self.config.kv_lora_rank..].to_vec();
                apply_rope_inplace(&mut k_pe_tok, cos_p, sin_p);

                // Expand kv_b for this token and append to KV cache
                layer.kv_b_proj.matvec(&kv_c_norm, &mut kv_b, nt, q8, fs);
                kv_store.k_nope.reserve(nh * qk_nope);
                kv_store.v.reserve(nh * vd);
                for head in 0..nh {
                    let base = head * (qk_nope + vd);
                    kv_store.k_nope.extend_from_slice(&kv_b[base..base + qk_nope]);
                    kv_store.v.extend_from_slice(&kv_b[base + qk_nope..base + qk_nope + vd]);
                }
                kv_store.k_pe.extend_from_slice(&k_pe_tok);
                kv_store.len += 1;

                let kv_len = kv_store.len; // == pos + 1
                scores.resize(kv_len, 0.0f32);

                // Causal scaled dot-product attention per head
                for head in 0..nh {
                    let q_h = &q_full[head * hd..(head + 1) * hd];
                    let q_nope_h = &q_h[..qk_nope];
                    let q_pe_h = &q_h[qk_nope..];

                    let mut max_score = f32::NEG_INFINITY;
                    for s in 0..kv_len {
                        let kn_off = (s * nh + head) * qk_nope;
                        let kn = &kv_store.k_nope[kn_off..kn_off + qk_nope];
                        let kp = &kv_store.k_pe[s * qk_rope..(s + 1) * qk_rope];
                        let mut dot = 0.0f32;
                        for j in 0..qk_nope {
                            dot += q_nope_h[j] * kn[j];
                        }
                        for j in 0..qk_rope {
                            dot += q_pe_h[j] * kp[j];
                        }
                        let sc = dot * scale;
                        scores[s] = sc;
                        if sc > max_score {
                            max_score = sc;
                        }
                    }

                    let mut sum_exp = 0.0f32;
                    for sc in &mut scores[..kv_len] {
                        *sc = (*sc - max_score).exp();
                        sum_exp += *sc;
                    }
                    let inv_sum = 1.0 / sum_exp;

                    let ctx_h = &mut ctx_flat[head * vd..(head + 1) * vd];
                    ctx_h.fill(0.0f32);
                    for s in 0..kv_len {
                        let w = scores[s] * inv_sum;
                        let v_off = (s * nh + head) * vd;
                        let v_sh = &kv_store.v[v_off..v_off + vd];
                        for j in 0..vd {
                            ctx_h[j] += w * v_sh[j];
                        }
                    }
                }

                // Gated output: sigmoid(g_norm(g_proj(x_norm))) * ctx
                layer.g_proj.matvec(&x_norm, &mut gate_raw, nt, q8, fs);
                for head in 0..nh {
                    let g_src = &gate_raw[head * vd..(head + 1) * vd];
                    rms_norm(g_src, &layer.g_norm, eps, &mut gate_head);
                    let ctx_h = &mut ctx_flat[head * vd..(head + 1) * vd];
                    for j in 0..vd {
                        ctx_h[j] *= sigmoid(gate_head[j]);
                    }
                }

                layer.o_proj.matvec(&ctx_flat, &mut attn_tok_out, nt, q8, fs);
                attn_out_seq[t * h..(t + 1) * h].copy_from_slice(&attn_tok_out);
            }

            // Residual add + BlockAttentionResidual
            for i in 0..(seq_len * h) {
                hidden[i] += attn_out_seq[i];
            }
            for (s_idx, stream) in residual_streams.iter().enumerate() {
                let gate_w = &layer.block_res_gates[s_idx];
                for t in 0..seq_len {
                    let off = t * h;
                    for d in 0..h {
                        hidden[off + d] += sigmoid(gate_w[d]) * stream[off + d];
                    }
                }
            }
            residual_streams.push(attn_out_seq.clone());
            if residual_streams.len() > 3 {
                residual_streams.remove(0);
            }

            // 2. MoE / Latent Dense FFN
            for t in 0..seq_len {
                let off = t * h;
                rms_norm(&hidden[off..off + h], &layer.moe_norm, eps, &mut x_norm);

                // Router: sigmoid + top-k + norm_topk_prob + scaling
                let n_exp = self.config.n_routed_experts;
                let topk = self.config.num_experts_per_tok;
                let mut r_scores: Vec<(usize, f32)> = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    let rw = &layer.router_weight[e * h..(e + 1) * h];
                    let mut logit = 0.0f32;
                    for d in 0..h {
                        logit += rw[d] * x_norm[d];
                    }
                    r_scores.push((e, sigmoid(logit)));
                }
                if n_exp > 1 {
                    r_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                }
                r_scores.truncate(topk);
                if self.config.norm_topk_prob {
                    let denom: f32 = r_scores.iter().map(|x| x.1).sum::<f32>() + 1e-8;
                    for pair in &mut r_scores {
                        pair.1 /= denom;
                    }
                }
                for pair in &mut r_scores {
                    pair.1 *= self.config.routed_scaling_factor;
                }

                // Latent compression
                if let Some(down) = &layer.routed_expert_down_proj {
                    down.matvec(&x_norm, &mut moe_in, nt, q8, fs);
                } else {
                    moe_in.copy_from_slice(&x_norm);
                }

                moe_acc.fill(0.0f32);
                for &(eid, weight) in &r_scores {
                    let exp = &layer.experts[eid];
                    exp.gate_proj.matvec(&moe_in, &mut gate_buf, nt, q8, fs);
                    exp.up_proj.matvec(&moe_in, &mut up_buf, nt, q8, fs);
                    for j in 0..moe_inter {
                        gate_buf[j] = silu(gate_buf[j]) * up_buf[j];
                    }
                    exp.down_proj.matvec(&gate_buf, &mut exp_out, nt, q8, fs);
                    for j in 0..moe_h {
                        moe_acc[j] += exp_out[j] * weight;
                    }
                }

                // Latent RMSNorm + up projection
                if let Some(up) = &layer.routed_expert_up_proj {
                    if let Some(lnorm) = &layer.routed_expert_norm {
                        rms_norm(&moe_acc, lnorm, eps, &mut moe_normed);
                        up.matvec(&moe_normed, &mut moe_out, nt, q8, fs);
                    } else {
                        up.matvec(&moe_acc, &mut moe_out, nt, q8, fs);
                    }
                } else {
                    moe_out.copy_from_slice(&moe_acc);
                }

                for d in 0..h {
                    hidden[off + d] += moe_out[d];
                }
            }
        }

        // Final RMSNorm
        for t in 0..seq_len {
            let off = t * h;
            let mut normed = vec![0.0f32; h];
            rms_norm(&hidden[off..off + h], &self.final_norm, eps, &mut normed);
            hidden[off..off + h].copy_from_slice(&normed);
        }
        hidden
    }

    /// Forward pass returning logits `[seq_len * vocab_size]`.
    pub fn forward_logits(
        &self,
        input_ids: &[usize],
        cache: Option<&mut A10KvCache>,
    ) -> Vec<f32> {
        let hidden = self.forward_hidden(input_ids, cache);
        let seq_len = input_ids.len();
        let h = self.config.hidden_size;
        let v = self.config.vocab_size;
        let head = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        let mut logits = vec![0.0f32; seq_len * v];
        for t in 0..seq_len {
            head.matvec(
                &hidden[t * h..(t + 1) * h],
                &mut logits[t * v..(t + 1) * v],
                self.n_threads,
                self.use_q8_activations,
                self.force_scalar,
            );
        }
        logits
    }

    /// Forward pass computing logits ONLY for the last token (fast autoregressive decode).
    pub fn forward_last_logits(
        &self,
        input_ids: &[usize],
        cache: Option<&mut A10KvCache>,
    ) -> Vec<f32> {
        let hidden = self.forward_hidden(input_ids, cache);
        let h = self.config.hidden_size;
        let v = self.config.vocab_size;
        let last_off = (input_ids.len() - 1) * h;
        let head = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        let mut logits = vec![0.0f32; v];
        head.matvec(
            &hidden[last_off..last_off + h],
            &mut logits,
            self.n_threads,
            self.use_q8_activations,
            self.force_scalar,
        );
        logits
    }

    /// Greedy autoregressive generation using incremental KV cache.
    pub fn generate_greedy(&self, prompt: &[usize], max_new_tokens: usize) -> Vec<usize> {
        let mut out = prompt.to_vec();
        if prompt.is_empty() || max_new_tokens == 0 {
            return out;
        }
        let mut cache = A10KvCache::new(self.config.num_hidden_layers);
        let mut logits = self.forward_last_logits(prompt, Some(&mut cache));
        for _ in 0..max_new_tokens {
            let next_id = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            out.push(next_id);
            logits = self.forward_last_logits(&[next_id], Some(&mut cache));
        }
        out
    }
}

/// Run PyTorch-vs-Rust forward parity check on a `mini_a10_parity.json` fixture.
pub fn run_parity_fixture(path: &Path) -> Result<ParityReport, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read fixture {}: {}", path.display(), e))?;
    let root = crate::json::parse_json(&raw)?;
    let cfg_json = root.get("config").ok_or("missing config")?;
    let weights_json = root.get("weights").ok_or("missing weights")?;
    let input_ids: Vec<usize> = root
        .get("input_ids")
        .ok_or("missing input_ids")?
        .as_array()
        .ok_or("input_ids not array")?
        .iter()
        .map(|v| v.as_usize().ok_or_else(|| "bad token id".to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let pt_logits = root
        .get("expected_logits")
        .ok_or("missing expected_logits")?
        .as_f32_vec()?;
    let pt_hidden = root
        .get("expected_hidden")
        .ok_or("missing expected_hidden")?
        .as_f32_vec()?;

    let model_f32 = A10Model::from_json_weights(cfg_json, weights_json, false)?;
    let rs_hidden = model_f32.forward_hidden(&input_ids, None);
    let rs_logits = model_f32.forward_logits(&input_ids, None);

    // Also test incremental KV-cache decode: prefill [..n-1] then decode [n-1]
    let mut cache = A10KvCache::new(model_f32.config.num_hidden_layers);
    let n = input_ids.len();
    let _ = model_f32.forward_hidden(&input_ids[..n - 1], Some(&mut cache));
    let rs_last_cached = model_f32.forward_last_logits(&[input_ids[n - 1]], Some(&mut cache));
    let v = model_f32.config.vocab_size;
    let pt_last = &pt_logits[(n - 1) * v..n * v];

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
    let hidden_max_diff = max_diff(&rs_hidden, &pt_hidden);
    let logits_max_diff = max_diff(&rs_logits, &pt_logits);
    let kv_cache_max_diff = max_diff(&rs_last_cached, pt_last);

    // Also evaluate Q4_0 cosine similarity vs PyTorch FP32 logits
    let model_q4 = A10Model::from_json_weights(cfg_json, weights_json, true)?;
    let q4_logits = model_q4.forward_logits(&input_ids, None);
    let dot: f64 = q4_logits.iter().zip(pt_logits.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
    let na: f64 = q4_logits.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = pt_logits.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
    let q4_cos_sim = dot / (na * nb).max(1e-12);

    Ok(ParityReport {
        hidden_max_abs_diff: hidden_max_diff,
        logits_max_abs_diff: logits_max_diff,
        kv_cache_max_abs_diff: kv_cache_max_diff,
        q4_logits_cosine_sim: q4_cos_sim,
        passed: hidden_max_diff < 1e-4 && logits_max_diff < 1e-4 && kv_cache_max_diff < 1e-4 && q4_cos_sim > 0.95,
    })
}

#[derive(Clone, Debug)]
pub struct ParityReport {
    pub hidden_max_abs_diff: f32,
    pub logits_max_abs_diff: f32,
    pub kv_cache_max_abs_diff: f32,
    pub q4_logits_cosine_sim: f64,
    pub passed: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_prefill_equals_incremental_kv_cache() {
        let mut cfg = A10Config::student_a10_dense();
        cfg.vocab_size = 64;
        cfg.hidden_size = 64;
        cfg.num_hidden_layers = 2;
        cfg.num_attention_heads = 4;
        cfg.q_lora_rank = 32;
        cfg.kv_lora_rank = 16;
        cfg.qk_nope_head_dim = 8;
        cfg.qk_rope_head_dim = 8;
        cfg.v_head_dim = 8;
        cfg.moe_intermediate_size = 96;
        cfg.routed_expert_hidden_size = Some(32);
        cfg.max_position_embeddings = 128;

        let model = A10Model::new_synthetic(cfg, false, 777);
        let ids = [1, 5, 9, 13, 21];
        let full = model.forward_logits(&ids, None);

        let mut cache = A10KvCache::new(model.config.num_hidden_layers);
        let _ = model.forward_hidden(&ids[..4], Some(&mut cache));
        let step = model.forward_last_logits(&[ids[4]], Some(&mut cache));

        let v = model.config.vocab_size;
        let max_d = full[4 * v..5 * v]
            .iter()
            .zip(step.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_d < 1e-5, "KV cache parity failed: max_diff={}", max_d);
    }

    #[test]
    fn pytorch_vs_rust_mini_a10_parity() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("mini_a10_parity.json");
        assert!(
            fixture.is_file(),
            "Missing mandatory synthetic PyTorch-vs-Rust parity fixture: {}",
            fixture.display()
        );
        let rep = run_parity_fixture(&fixture).expect("run_parity_fixture failed");
        println!(
            "RUST_PYTORCH_PARITY_MEASURED hidden_max_abs_diff={:.6e} logits_max_abs_diff={:.6e} kv_cache_max_abs_diff={:.6e} q4_logits_cosine_sim={:.6}",
            rep.hidden_max_abs_diff,
            rep.logits_max_abs_diff,
            rep.kv_cache_max_abs_diff,
            rep.q4_logits_cosine_sim
        );
        assert!(
            rep.hidden_max_abs_diff < 1e-4,
            "hidden_max_abs_diff exceeded 1e-4: {:?}",
            rep
        );
        assert!(
            rep.logits_max_abs_diff < 1e-4,
            "logits_max_abs_diff exceeded 1e-4: {:?}",
            rep
        );
        assert!(
            rep.kv_cache_max_abs_diff < 1e-4,
            "kv_cache_max_abs_diff exceeded 1e-4: {:?}",
            rep
        );
        assert!(
            rep.q4_logits_cosine_sim > 0.95,
            "q4_logits_cosine_sim below 0.95: {:?}",
            rep
        );
        assert!(
            rep.passed,
            "PyTorch vs Rust parity failed: {:?}",
            rep
        );
    }
}
