//! Symmetric Group-32 Q4_0 Quantization, AVX2+FMA SIMD CPU MatVec (Q4_0, Q4xQ8, F32),
//! Persistent 2-Thread Worker Pool (zero per-matvec thread-spawn overhead), and ECBTQ4 Binary Format with SHA-256.
//!
//! Q4_0 block layout (32 weights -> 18 bytes = 0.5625 bytes/weight, 7.11x raw vs FP32):
//!   - bytes[0..2]: IEEE 754 binary16 (f16) little-endian scale (`max_abs / 7.0`)
//!   - bytes[2..18]: 16 packed bytes, each storing 2 biased 4-bit signed integers `q in [-7, +7]` as `u = (q + 8) in [1, 15]`:
//!       low nibble  = element `2*k`
//!       high nibble = element `2*k + 1`
//!
//! Zero external crates (`std` + `std::arch::x86_64` only).

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::{Condvar, Mutex, OnceLock};

use crate::json::{parse_json, JsonValue};
use crate::sha256::{sha256_bytes, to_hex, Sha256};

pub const Q4_BLOCK_SIZE: usize = 32;
pub const Q4_BLOCK_BYTES: usize = 18;
pub const ECBTQ4_MAGIC: &[u8; 8] = b"ECBTQ4\x00\x01";
pub const ECBTQ4_HEADER_BYTES: usize = 64;
pub const MAX_RUNTIME_THREADS: usize = 2;

/// Clamp requested thread count to hardware-safe CPU ceiling (<= 2 threads).
#[inline]
pub fn safe_threads(requested: usize) -> usize {
    let env_cap = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(MAX_RUNTIME_THREADS);
    requested.max(1).min(env_cap.max(1)).min(MAX_RUNTIME_THREADS)
}

/// Detect whether AVX2 + FMA SIMD acceleration is active on this CPU.
#[inline]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// ---------------------------------------------------------------------------
// Persistent 2-Thread Fork-Join Pool (main thread + 1 persistent worker -> strictly <= 2 threads!)
// Eliminates ~176 OS thread spawns per decoded token on Windows.
// ---------------------------------------------------------------------------

struct WorkerJob {
    func: fn(usize),
    ctx: usize,
}

struct PoolInner {
    job: Option<WorkerJob>,
    done: bool,
}

struct PersistentTwoThreadPool {
    lock: Mutex<PoolInner>,
    wake_worker: Condvar,
    wake_main: Condvar,
}

static TWO_THREAD_POOL: OnceLock<&'static PersistentTwoThreadPool> = OnceLock::new();

fn get_pool() -> &'static PersistentTwoThreadPool {
    *TWO_THREAD_POOL.get_or_init(|| {
        let pool: &'static PersistentTwoThreadPool = Box::leak(Box::new(PersistentTwoThreadPool {
            lock: Mutex::new(PoolInner {
                job: None,
                done: true,
            }),
            wake_worker: Condvar::new(),
            wake_main: Condvar::new(),
        }));
        let _ = std::thread::Builder::new()
            .name("ecbt-worker-1".to_string())
            .spawn(move || loop {
                let job = {
                    let mut g = pool.lock.lock().unwrap();
                    while g.job.is_none() {
                        g = pool.wake_worker.wait(g).unwrap();
                    }
                    g.job.take().unwrap()
                };
                (job.func)(job.ctx);
                {
                    let mut g = pool.lock.lock().unwrap();
                    g.done = true;
                    pool.wake_main.notify_one();
                }
            });
        pool
    })
}

/// Run `f0` on the persistent worker thread and `f1` concurrently on the calling thread (strictly 2 threads total).
pub fn join_two<F0, F1>(f0: F0, f1: F1)
where
    F0: FnOnce() + Send,
    F1: FnOnce(),
{
    fn trampoline<F: FnOnce()>(ptr: usize) {
        let opt = unsafe { &mut *(ptr as *mut Option<F>) };
        if let Some(f) = opt.take() {
            f();
        }
    }

    let pool = get_pool();
    let mut slot = Some(f0);
    let ctx = (&mut slot as *mut Option<F0>) as usize;

    {
        let mut g = pool.lock.lock().unwrap();
        while !g.done {
            g = pool.wake_main.wait(g).unwrap();
        }
        g.done = false;
        g.job = Some(WorkerJob {
            func: trampoline::<F0>,
            ctx,
        });
        pool.wake_worker.notify_one();
    }

    f1();

    {
        let mut g = pool.lock.lock().unwrap();
        while !g.done {
            g = pool.wake_main.wait(g).unwrap();
        }
    }
}

/// Fast 64K-entry lookup table for `f16 -> f32` (instant L1/L2 cached lookup, zero bit-twiddling per block).
static F16_LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();

#[inline]
pub fn f16_lut() -> &'static [f32; 65536] {
    F16_LUT.get_or_init(|| {
        let mut v = vec![0.0f32; 65536].into_boxed_slice();
        for i in 0..65536u32 {
            v[i as usize] = f16_to_f32_scalar(i as u16);
        }
        v.try_into().unwrap()
    })
}

/// Convert IEEE 754 f32 to binary16 (f16) with round-to-nearest-even.
#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        if frac != 0 {
            return sign | 0x7e00 | ((frac >> 13) as u16).max(1);
        }
        return sign | 0x7c00;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let rounded = (mant >> shift) + ((mant >> (shift - 1)) & 1);
        return sign | (rounded as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let mut h_frac = (frac >> 13) as u16;
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0) {
        h_frac += 1;
        if h_frac == 0x0400 {
            return sign | (h_exp + 0x0400);
        }
    }
    sign | h_exp | h_frac
}

/// Scalar IEEE 754 binary16 (f16) bits to f32.
#[inline]
pub fn f16_to_f32_scalar(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e: i32 = -14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03ff;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (f << 13));
    }
    if exp == 31 {
        let f32_frac = if frac != 0 { (frac << 13) | 0x0040_0000 } else { 0 };
        return f32::from_bits(sign | 0x7f80_0000 | f32_frac);
    }

    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (frac << 13))
}

/// Fast IEEE 754 binary16 -> f32 via LUT.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    f16_lut()[h as usize]
}

/// Row-major Q4_0 quantized 2D weight matrix `[rows, cols]`.
#[derive(Clone, Debug)]
pub struct Q4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    pub data: Vec<u8>,
}

impl Q4Matrix {
    pub fn from_raw(rows: usize, cols: usize, data: Vec<u8>) -> Result<Self, String> {
        let blocks_per_row = cols.div_ceil(Q4_BLOCK_SIZE);
        let expected = rows * blocks_per_row * Q4_BLOCK_BYTES;
        if data.len() != expected {
            return Err(format!(
                "Q4Matrix byte length mismatch: got {}, expected {} ({}x{})",
                data.len(),
                expected,
                rows,
                cols
            ));
        }
        Ok(Self {
            rows,
            cols,
            blocks_per_row,
            data,
        })
    }

    pub fn quantize_row_major(weights: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(weights.len(), rows * cols, "weight length must equal rows*cols");
        let blocks_per_row = cols.div_ceil(Q4_BLOCK_SIZE);
        let mut data = vec![0u8; rows * blocks_per_row * Q4_BLOCK_BYTES];

        for r in 0..rows {
            let row_w = &weights[r * cols..(r + 1) * cols];
            let row_dst = &mut data[r * blocks_per_row * Q4_BLOCK_BYTES..(r + 1) * blocks_per_row * Q4_BLOCK_BYTES];
            for b in 0..blocks_per_row {
                let start = b * Q4_BLOCK_SIZE;
                let end = (start + Q4_BLOCK_SIZE).min(cols);
                let mut max_abs = 0.0f32;
                for &v in &row_w[start..end] {
                    let av = v.abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
                let raw_scale = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
                let scale_h = f32_to_f16(raw_scale);
                let scale = f16_to_f32(scale_h);
                let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };

                let blk = &mut row_dst[b * Q4_BLOCK_BYTES..(b + 1) * Q4_BLOCK_BYTES];
                blk[0..2].copy_from_slice(&scale_h.to_le_bytes());

                for k in 0..16 {
                    let i0 = start + 2 * k;
                    let i1 = i0 + 1;
                    let v0 = if i0 < cols { row_w[i0] } else { 0.0 };
                    let v1 = if i1 < cols { row_w[i1] } else { 0.0 };
                    let q0 = (v0 * inv_scale).round().clamp(-7.0, 7.0) as i32;
                    let q1 = (v1 * inv_scale).round().clamp(-7.0, 7.0) as i32;
                    let u0 = (q0 + 8) as u8;
                    let u1 = (q1 + 8) as u8;
                    blk[2 + k] = (u0 & 0x0f) | ((u1 & 0x0f) << 4);
                }
            }
        }

        Self {
            rows,
            cols,
            blocks_per_row,
            data,
        }
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.blocks_per_row * Q4_BLOCK_BYTES
    }

    pub fn bytes_per_weight(&self) -> f64 {
        let n = (self.rows * self.cols).max(1);
        self.data.len() as f64 / n as f64
    }

    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.rows && out.len() >= self.cols);
        let rb = self.row_bytes();
        let row_src = &self.data[row * rb..(row + 1) * rb];
        let lut = f16_lut();
        for b in 0..self.blocks_per_row {
            let blk = &row_src[b * Q4_BLOCK_BYTES..(b + 1) * Q4_BLOCK_BYTES];
            let scale = lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
            let base = b * Q4_BLOCK_SIZE;
            for k in 0..16 {
                let byte = blk[2 + k];
                let q0 = ((byte & 0x0f) as i32 - 8) as f32;
                let q1 = ((byte >> 4) as i32 - 8) as f32;
                let i0 = base + 2 * k;
                let i1 = i0 + 1;
                if i0 < self.cols {
                    out[i0] = q0 * scale;
                }
                if i1 < self.cols {
                    out[i1] = q1 * scale;
                }
            }
        }
    }

    pub fn dequantize_all(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.dequantize_row(r, &mut out[r * self.cols..(r + 1) * self.cols]);
        }
        out
    }
}

/// Fast Q8_0 dynamic quantization of an activation vector `x` (group size 32) for AVX2 `maddubs` dot acceleration.
/// Stores precomputed `minus8_xsum_scaled[b] = -8.0 * sum(q_x[b]) * x_scale[b]` so the AVX2 inner loop uses
/// biased unsigned nibbles `w_u8 = w + 8` directly without subtracting 8 or transferring signs!
pub struct QuantizedVecQ8 {
    pub scales: Vec<f32>,
    pub minus8_xsum_scaled: Vec<f32>,
    pub qs: Vec<i8>,
}

impl QuantizedVecQ8 {
    pub fn from_f32(x: &[f32]) -> Self {
        let blocks = x.len().div_ceil(Q4_BLOCK_SIZE);
        let mut scales = vec![0.0f32; blocks];
        let mut minus8_xsum_scaled = vec![0.0f32; blocks];
        let mut qs = vec![0i8; blocks * Q4_BLOCK_SIZE];
        for b in 0..blocks {
            let start = b * Q4_BLOCK_SIZE;
            let end = (start + Q4_BLOCK_SIZE).min(x.len());
            let mut max_abs = 0.0f32;
            for &v in &x[start..end] {
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            let s = max_abs / 127.0;
            scales[b] = s;
            let inv = if s == 0.0 { 0.0 } else { 1.0 / s };
            let qdst = &mut qs[b * Q4_BLOCK_SIZE..(b + 1) * Q4_BLOCK_SIZE];
            let mut qsum = 0i32;
            for (i, &v) in x[start..end].iter().enumerate() {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                qdst[i] = q;
                qsum += q as i32;
            }
            minus8_xsum_scaled[b] = (-8.0 * (qsum as f32)) * s;
        }
        Self {
            scales,
            minus8_xsum_scaled,
            qs,
        }
    }
}

// ===========================================================================
// Scalar Fallback Dot Products
// ===========================================================================

/// Scalar dot product of one Q4_0 row against an f32 input vector (exact vs dequantized weights).
#[inline]
pub fn dot_q4_f32_row_scalar(row_bytes: &[u8], x: &[f32], blocks_per_row: usize, cols: usize) -> f32 {
    let lut = f16_lut();
    let mut total = 0.0f32;
    let full_blocks = cols / Q4_BLOCK_SIZE;

    for b in 0..full_blocks {
        let blk = &row_bytes[b * Q4_BLOCK_BYTES..(b + 1) * Q4_BLOCK_BYTES];
        let scale = lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
        let xb = &x[b * Q4_BLOCK_SIZE..(b + 1) * Q4_BLOCK_SIZE];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let packed = &blk[2..18];
        for g in 0..4 {
            let p0 = packed[g * 4];
            let p1 = packed[g * 4 + 1];
            let p2 = packed[g * 4 + 2];
            let p3 = packed[g * 4 + 3];
            let xi = g * 8;
            s0 += (((p0 & 0x0f) as i32 - 8) as f32) * xb[xi]
                + (((p0 >> 4) as i32 - 8) as f32) * xb[xi + 1];
            s1 += (((p1 & 0x0f) as i32 - 8) as f32) * xb[xi + 2]
                + (((p1 >> 4) as i32 - 8) as f32) * xb[xi + 3];
            s2 += (((p2 & 0x0f) as i32 - 8) as f32) * xb[xi + 4]
                + (((p2 >> 4) as i32 - 8) as f32) * xb[xi + 5];
            s3 += (((p3 & 0x0f) as i32 - 8) as f32) * xb[xi + 6]
                + (((p3 >> 4) as i32 - 8) as f32) * xb[xi + 7];
        }
        total += scale * ((s0 + s1) + (s2 + s3));
    }

    if full_blocks < blocks_per_row {
        let b = full_blocks;
        let blk = &row_bytes[b * Q4_BLOCK_BYTES..(b + 1) * Q4_BLOCK_BYTES];
        let scale = lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
        let base = b * Q4_BLOCK_SIZE;
        let mut s = 0.0f32;
        for k in 0..16 {
            let byte = blk[2 + k];
            let i0 = base + 2 * k;
            let i1 = i0 + 1;
            if i0 < cols {
                s += (((byte & 0x0f) as i32 - 8) as f32) * x[i0];
            }
            if i1 < cols {
                s += (((byte >> 4) as i32 - 8) as f32) * x[i1];
            }
        }
        total += scale * s;
    }
    total
}

/// Scalar integer-dot Q4_0 x Q8_0 row product.
#[inline]
pub fn dot_q4_q8_row_scalar(row_bytes: &[u8], xq: &QuantizedVecQ8, blocks_per_row: usize) -> f32 {
    let lut = f16_lut();
    let mut total = 0.0f32;
    for b in 0..blocks_per_row {
        let blk = &row_bytes[b * Q4_BLOCK_BYTES..(b + 1) * Q4_BLOCK_BYTES];
        let w_scale = lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
        let x_scale = xq.scales[b];
        let x_blk = &xq.qs[b * Q4_BLOCK_SIZE..(b + 1) * Q4_BLOCK_SIZE];
        let packed = &blk[2..18];
        let mut acc = 0i32;
        for k in 0..16 {
            let byte = packed[k];
            let w0 = (byte & 0x0f) as i32 - 8;
            let w1 = (byte >> 4) as i32 - 8;
            acc += w0 * (x_blk[2 * k] as i32) + w1 * (x_blk[2 * k + 1] as i32);
        }
        total += (acc as f32) * (w_scale * x_scale);
    }
    total
}

/// Scalar unrolled f32 dot product.
#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let chunks = n / 8;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    for c in 0..chunks {
        let i = c * 8;
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
    }
    let mut acc = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for i in (chunks * 8)..n {
        acc += a[i] * b[i];
    }
    acc
}

// ===========================================================================
// Explicit x86_64 AVX2 + FMA SIMD Kernels (zero external crates!)
// ===========================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let res = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(res)
}

/// Unpack 16 packed Q4_0 bytes into 32 unsigned bytes `w_u8 = (w_i + 8) in [0..15]` in exact element order `0..32`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack_q4_block_u8_avx2(
    packed_ptr: *const u8,
    mask0f: std::arch::x86_64::__m128i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let raw = _mm_loadu_si128(packed_ptr as *const __m128i);
    let lo = _mm_and_si128(raw, mask0f);
    let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    let p_lo = _mm_unpacklo_epi8(lo, hi);
    let p_hi = _mm_unpackhi_epi8(lo, hi);
    _mm256_set_m128i(p_hi, p_lo)
}

/// Explicit AVX2 + FMA `Q4_0 x Q8_0` kernel using `_mm256_maddubs_epi16` (32 MACs / instruction!)
/// with algebraic bias correction `sum((w+8)*x) - 8*sum(x)` -> ZERO sign-transfer overhead!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_q8_row_avx2(row_bytes: &[u8], xq: &QuantizedVecQ8, blocks_per_row: usize) -> f32 {
    use std::arch::x86_64::*;
    let lut = f16_lut().as_ptr();
    let mask0f = _mm_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc_v = _mm256_setzero_ps();
    let mut bias_acc = 0.0f32;

    let rptr = row_bytes.as_ptr();
    let xptr = xq.qs.as_ptr();
    let xscales = xq.scales.as_ptr();
    let xbias = xq.minus8_xsum_scaled.as_ptr();

    for b in 0..blocks_per_row {
        let blk_ptr = rptr.add(b * Q4_BLOCK_BYTES);
        let h_bits = (blk_ptr as *const u16).read_unaligned() as usize;
        let w_scale = *lut.add(h_bits);
        let d = w_scale * (*xscales.add(b));
        bias_acc += w_scale * (*xbias.add(b));

        let w_u8 = unpack_q4_block_u8_avx2(blk_ptr.add(2), mask0f);
        let x_i8 = _mm256_loadu_si256(xptr.add(b * Q4_BLOCK_SIZE) as *const __m256i);
        let prod16 = _mm256_maddubs_epi16(w_u8, x_i8);
        let prod32 = _mm256_madd_epi16(prod16, ones16);
        acc_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod32), _mm256_set1_ps(d), acc_v);
    }

    hsum256_ps(acc_v) + bias_acc
}

/// 4-row register-blocked AVX2 + FMA `Q4_0 x Q8_0` kernel: reuses each 32-byte `x_i8` register across 4 weight rows!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matvec_q4_q8_chunk_avx2(
    data: &[u8],
    rb: usize,
    bpr: usize,
    xq: &QuantizedVecQ8,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let lut = f16_lut().as_ptr();
    let mask0f = _mm_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);
    let xptr = xq.qs.as_ptr();
    let xscales = xq.scales.as_ptr();
    let xbias = xq.minus8_xsum_scaled.as_ptr();
    let base_ptr = data.as_ptr();

    let nrows = out.len();
    let mut r = 0usize;
    while r + 4 <= nrows {
        let p0 = base_ptr.add(r * rb);
        let p1 = p0.add(rb);
        let p2 = p1.add(rb);
        let p3 = p2.add(rb);

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;

        for b in 0..bpr {
            let off = b * Q4_BLOCK_BYTES;
            let xs = *xscales.add(b);
            let xb = *xbias.add(b);
            let x_i8 = _mm256_loadu_si256(xptr.add(b * Q4_BLOCK_SIZE) as *const __m256i);

            let bp0 = p0.add(off);
            let ws0 = *lut.add((bp0 as *const u16).read_unaligned() as usize);
            b0 += ws0 * xb;
            let w0 = unpack_q4_block_u8_avx2(bp0.add(2), mask0f);
            let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x_i8), ones16);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(ws0 * xs), acc0);

            let bp1 = p1.add(off);
            let ws1 = *lut.add((bp1 as *const u16).read_unaligned() as usize);
            b1 += ws1 * xb;
            let w1 = unpack_q4_block_u8_avx2(bp1.add(2), mask0f);
            let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x_i8), ones16);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(ws1 * xs), acc1);

            let bp2 = p2.add(off);
            let ws2 = *lut.add((bp2 as *const u16).read_unaligned() as usize);
            b2 += ws2 * xb;
            let w2 = unpack_q4_block_u8_avx2(bp2.add(2), mask0f);
            let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(w2, x_i8), ones16);
            acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(ws2 * xs), acc2);

            let bp3 = p3.add(off);
            let ws3 = *lut.add((bp3 as *const u16).read_unaligned() as usize);
            b3 += ws3 * xb;
            let w3 = unpack_q4_block_u8_avx2(bp3.add(2), mask0f);
            let d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(w3, x_i8), ones16);
            acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_set1_ps(ws3 * xs), acc3);
        }

        out[r] = hsum256_ps(acc0) + b0;
        out[r + 1] = hsum256_ps(acc1) + b1;
        out[r + 2] = hsum256_ps(acc2) + b2;
        out[r + 3] = hsum256_ps(acc3) + b3;
        r += 4;
    }

    while r < nrows {
        out[r] = dot_q4_q8_row_avx2(&data[r * rb..(r + 1) * rb], xq, bpr);
        r += 1;
    }
}

/// Explicit AVX2 + FMA exact-activation `Q4_0 x F32` row dot product (matches scalar `dot_q4_f32_row` within `<= 1e-5`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_f32_row_avx2(row_bytes: &[u8], x: &[f32], blocks_per_row: usize, cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let lut = f16_lut().as_ptr();
    let mask0f = _mm_set1_epi8(0x0f);
    let bias8 = _mm_set1_epi8(8);
    let mut acc = _mm256_setzero_ps();
    let full_blocks = cols / Q4_BLOCK_SIZE;
    let rptr = row_bytes.as_ptr();
    let xptr = x.as_ptr();

    for b in 0..full_blocks {
        let blk_ptr = rptr.add(b * Q4_BLOCK_BYTES);
        let scale = _mm256_set1_ps(*lut.add((blk_ptr as *const u16).read_unaligned() as usize));
        let raw = _mm_loadu_si128(blk_ptr.add(2) as *const __m128i);
        let lo = _mm_and_si128(raw, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        let q_0_15 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), bias8);
        let q_16_31 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), bias8);

        let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_0_15));
        let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_0_15, 8)));
        let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_16_31));
        let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_16_31, 8)));

        let xb = xptr.add(b * Q4_BLOCK_SIZE);
        let mut s = _mm256_mul_ps(w0, _mm256_loadu_ps(xb));
        s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb.add(8)), s);
        s = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb.add(16)), s);
        s = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb.add(24)), s);
        acc = _mm256_fmadd_ps(s, scale, acc);
    }

    let mut total = hsum256_ps(acc);
    if full_blocks < blocks_per_row {
        let b = full_blocks;
        let blk = &row_bytes[b * Q4_BLOCK_BYTES..(b + 1) * Q4_BLOCK_BYTES];
        let scale = *lut.add(u16::from_le_bytes([blk[0], blk[1]]) as usize);
        let base = b * Q4_BLOCK_SIZE;
        let mut s = 0.0f32;
        for k in 0..16 {
            let byte = blk[2 + k];
            let i0 = base + 2 * k;
            let i1 = i0 + 1;
            if i0 < cols {
                s += (((byte & 0x0f) as i32 - 8) as f32) * x[i0];
            }
            if i1 < cols {
                s += (((byte >> 4) as i32 - 8) as f32) * x[i1];
            }
        }
        total += scale * s;
    }
    total
}

/// Explicit AVX2 + FMA FP32 dot product (32 floats per iteration).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 16)), _mm256_loadu_ps(bp.add(i + 16)), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 24)), _mm256_loadu_ps(bp.add(i + 24)), s3);
        i += 32;
    }
    while i + 8 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
        i += 8;
    }
    let sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    let mut acc = hsum256_ps(sum);
    while i < n {
        acc += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    acc
}

// ===========================================================================
// Public Dispatched MatVec API (AVX2+FMA with Safe Scalar Fallback)
// ===========================================================================

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

#[inline]
pub fn dot_q4_f32_row(row_bytes: &[u8], x: &[f32], blocks_per_row: usize, cols: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_q4_f32_row_avx2(row_bytes, x, blocks_per_row, cols) };
        }
    }
    dot_q4_f32_row_scalar(row_bytes, x, blocks_per_row, cols)
}

#[inline]
pub fn dot_q4_q8_row(row_bytes: &[u8], xq: &QuantizedVecQ8, blocks_per_row: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_q4_q8_row_avx2(row_bytes, xq, blocks_per_row) };
        }
    }
    dot_q4_q8_row_scalar(row_bytes, xq, blocks_per_row)
}

/// Exact-activation Q4_0 matrix-vector multiplication `out = mat @ x` (AVX2+FMA + persistent 2-thread pool).
pub fn matvec_q4(mat: &Q4Matrix, x: &[f32], out: &mut [f32], n_threads: usize) {
    matvec_q4_impl(mat, x, out, n_threads, has_avx2_fma());
}

/// Scalar-forced Q4_0 matrix-vector multiplication (for AVX2-vs-scalar parity tests and honest speedup measurement).
pub fn matvec_q4_scalar(mat: &Q4Matrix, x: &[f32], out: &mut [f32], n_threads: usize) {
    matvec_q4_impl(mat, x, out, n_threads, false);
}

fn matvec_q4_impl(mat: &Q4Matrix, x: &[f32], out: &mut [f32], n_threads: usize, use_avx2: bool) {
    assert_eq!(x.len(), mat.cols);
    assert_eq!(out.len(), mat.rows);
    let rb = mat.row_bytes();
    let bpr = mat.blocks_per_row;
    let cols = mat.cols;
    let threads = safe_threads(n_threads);

    let run_slice = |data: &[u8], dst: &mut [f32]| {
        if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            {
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = unsafe { dot_q4_f32_row_avx2(&data[i * rb..(i + 1) * rb], x, bpr, cols) };
                }
                return;
            }
        }
        for (i, d) in dst.iter_mut().enumerate() {
            *d = dot_q4_f32_row_scalar(&data[i * rb..(i + 1) * rb], x, bpr, cols);
        }
    };

    if threads > 1 && mat.rows >= 64 && mat.rows * mat.cols >= 65_536 {
        let mid = (mat.rows / 2) & !3;
        let (out0, out1) = out.split_at_mut(mid);
        let data0 = &mat.data[..mid * rb];
        let data1 = &mat.data[mid * rb..];
        join_two(|| run_slice(data0, out0), || run_slice(data1, out1));
    } else {
        run_slice(&mat.data, out);
    }
}

/// Ultra-fast Q4_0 x Q8_0 integer-accumulated matrix-vector multiplication `out = mat @ x` (AVX2+FMA 4-row blocked + 2t pool).
pub fn matvec_q4_q8(mat: &Q4Matrix, x: &[f32], out: &mut [f32], n_threads: usize) {
    matvec_q4_q8_impl(mat, x, out, n_threads, has_avx2_fma());
}

/// Scalar-forced Q4_0 x Q8_0 matrix-vector multiplication (for AVX2-vs-scalar parity & speedup benchmarking).
pub fn matvec_q4_q8_scalar(mat: &Q4Matrix, x: &[f32], out: &mut [f32], n_threads: usize) {
    matvec_q4_q8_impl(mat, x, out, n_threads, false);
}

fn matvec_q4_q8_impl(mat: &Q4Matrix, x: &[f32], out: &mut [f32], n_threads: usize, use_avx2: bool) {
    assert_eq!(x.len(), mat.cols);
    assert_eq!(out.len(), mat.rows);
    let xq = QuantizedVecQ8::from_f32(x);
    let rb = mat.row_bytes();
    let bpr = mat.blocks_per_row;
    let threads = safe_threads(n_threads);

    let run_slice = |data: &[u8], dst: &mut [f32]| {
        if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            {
                unsafe { matvec_q4_q8_chunk_avx2(data, rb, bpr, &xq, dst) };
                return;
            }
        }
        for (i, d) in dst.iter_mut().enumerate() {
            *d = dot_q4_q8_row_scalar(&data[i * rb..(i + 1) * rb], &xq, bpr);
        }
    };

    if threads > 1 && mat.rows >= 64 && mat.rows * mat.cols >= 65_536 {
        let mid = (mat.rows / 2) & !3;
        let (out0, out1) = out.split_at_mut(mid);
        let data0 = &mat.data[..mid * rb];
        let data1 = &mat.data[mid * rb..];
        join_two(|| run_slice(data0, out0), || run_slice(data1, out1));
    } else {
        run_slice(&mat.data, out);
    }
}

/// Fast FP32 matrix-vector multiplication `out = weights @ x` (AVX2+FMA + persistent 2-thread pool).
pub fn matvec_f32(weights: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32], n_threads: usize) {
    assert_eq!(weights.len(), rows * cols);
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), rows);
    let threads = safe_threads(n_threads);

    let run_slice = |w: &[f32], dst: &mut [f32]| {
        for (i, d) in dst.iter_mut().enumerate() {
            *d = dot_f32(&w[i * cols..(i + 1) * cols], x);
        }
    };

    if threads > 1 && rows >= 64 && rows * cols >= 65_536 {
        let mid = rows / 2;
        let (out0, out1) = out.split_at_mut(mid);
        let w0 = &weights[..mid * cols];
        let w1 = &weights[mid * cols..];
        join_two(|| run_slice(w0, out0), || run_slice(w1, out1));
    } else {
        run_slice(weights, out);
    }
}

// ---------------------------------------------------------------------------
// ECBTQ4 Binary Format Writer & Fail-Closed SHA-256 Reader
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorDtype {
    F32,
    Q4_0,
}

impl TensorDtype {
    pub fn as_str(&self) -> &'static str {
        match self {
            TensorDtype::F32 => "F32",
            TensorDtype::Q4_0 => "Q4_0",
        }
    }

    pub fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(TensorDtype::F32),
            "Q4_0" => Ok(TensorDtype::Q4_0),
            _ => Err(format!("unsupported dtype: {}", s)),
        }
    }
}

#[derive(Clone, Debug)]
pub struct EcbtQ4TensorMeta {
    pub name: String,
    pub dtype: TensorDtype,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
}

pub struct EcbtQ4Writer {
    config: JsonValue,
    flags: u32,
    metas: Vec<EcbtQ4TensorMeta>,
    payload: Vec<u8>,
}

impl EcbtQ4Writer {
    pub fn new(config: JsonValue, flags: u32) -> Self {
        Self {
            config,
            flags,
            metas: Vec::new(),
            payload: Vec::new(),
        }
    }

    fn align32(&mut self) {
        let rem = self.payload.len() % 32;
        if rem != 0 {
            self.payload.resize(self.payload.len() + (32 - rem), 0);
        }
    }

    pub fn add_f32(&mut self, name: &str, shape: Vec<usize>, data: &[f32]) {
        self.align32();
        let offset = self.payload.len() as u64;
        self.payload.reserve(data.len() * 4);
        for &v in data {
            self.payload.extend_from_slice(&v.to_le_bytes());
        }
        let nbytes = (data.len() * 4) as u64;
        self.metas.push(EcbtQ4TensorMeta {
            name: name.to_string(),
            dtype: TensorDtype::F32,
            shape,
            offset,
            nbytes,
        });
    }

    pub fn add_q4(&mut self, name: &str, mat: &Q4Matrix) {
        self.align32();
        let offset = self.payload.len() as u64;
        self.payload.extend_from_slice(&mat.data);
        let nbytes = mat.data.len() as u64;
        self.metas.push(EcbtQ4TensorMeta {
            name: name.to_string(),
            dtype: TensorDtype::Q4_0,
            shape: vec![mat.rows, mat.cols],
            offset,
            nbytes,
        });
    }

    pub fn write_to_path(&self, path: &Path) -> io::Result<String> {
        let tensor_arr: Vec<JsonValue> = self
            .metas
            .iter()
            .map(|m| {
                JsonValue::object(vec![
                    ("name", JsonValue::String(m.name.clone())),
                    ("dtype", JsonValue::String(m.dtype.as_str().to_string())),
                    (
                        "shape",
                        JsonValue::Array(m.shape.iter().map(|&d| JsonValue::Number(d as f64)).collect()),
                    ),
                    ("offset", JsonValue::Number(m.offset as f64)),
                    ("nbytes", JsonValue::Number(m.nbytes as f64)),
                ])
            })
            .collect();

        let header_obj = JsonValue::object(vec![
            ("format", JsonValue::String("ECBTQ4".to_string())),
            ("version", JsonValue::Number(1.0)),
            ("config", self.config.clone()),
            ("tensors", JsonValue::Array(tensor_arr)),
        ]);
        let header_json_bytes = header_obj.to_json_string().into_bytes();

        let mut hasher = Sha256::new();
        hasher.update(&header_json_bytes);
        hasher.update(&self.payload);
        let digest = hasher.finalize();

        let mut f = File::create(path)?;
        f.write_all(ECBTQ4_MAGIC)?;
        f.write_all(&(header_json_bytes.len() as u32).to_le_bytes())?;
        f.write_all(&(self.payload.len() as u64).to_le_bytes())?;
        f.write_all(&self.flags.to_le_bytes())?;
        f.write_all(&0u64.to_le_bytes())?;
        f.write_all(&digest)?;
        f.write_all(&header_json_bytes)?;
        f.write_all(&self.payload)?;
        f.flush()?;
        Ok(to_hex(&digest))
    }
}

pub struct EcbtQ4Archive {
    pub flags: u32,
    pub sha256_hex: String,
    pub config: JsonValue,
    pub metas: Vec<EcbtQ4TensorMeta>,
    payload: Vec<u8>,
}

impl EcbtQ4Archive {
    pub fn load_verified(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("failed to open {}: {}", path.display(), e))?;
        let mut raw = Vec::new();
        f.read_to_end(&mut raw)
            .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;

        if raw.len() < ECBTQ4_HEADER_BYTES {
            return Err("ECBTQ4 file too short for 64-byte header".to_string());
        }
        if &raw[0..8] != ECBTQ4_MAGIC {
            return Err("invalid ECBTQ4 magic bytes".to_string());
        }
        let header_json_len = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let payload_len = u64::from_le_bytes(raw[12..20].try_into().unwrap()) as usize;
        let flags = u32::from_le_bytes(raw[20..24].try_into().unwrap());
        let expected_sha: [u8; 32] = raw[32..64].try_into().unwrap();

        let expected_total = ECBTQ4_HEADER_BYTES
            .checked_add(header_json_len)
            .and_then(|x| x.checked_add(payload_len))
            .ok_or_else(|| "ECBTQ4 size overflow".to_string())?;
        if raw.len() != expected_total {
            return Err(format!(
                "ECBTQ4 file size mismatch: got {}, expected {}",
                raw.len(),
                expected_total
            ));
        }

        let actual_sha = sha256_bytes(&raw[ECBTQ4_HEADER_BYTES..]);
        if actual_sha != expected_sha {
            return Err(format!(
                "ECBTQ4 SHA-256 TAMPER DETECTED: expected {}, got {}",
                to_hex(&expected_sha),
                to_hex(&actual_sha)
            ));
        }

        let header_str = std::str::from_utf8(&raw[ECBTQ4_HEADER_BYTES..ECBTQ4_HEADER_BYTES + header_json_len])
            .map_err(|_| "invalid UTF-8 in ECBTQ4 JSON header".to_string())?;
        let root = parse_json(header_str)?;
        let config = root
            .get("config")
            .ok_or_else(|| "missing config in ECBTQ4 header".to_string())?
            .clone();
        let tensors_json = root
            .get("tensors")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "missing tensors array in ECBTQ4 header".to_string())?;

        let mut metas = Vec::with_capacity(tensors_json.len());
        for t in tensors_json {
            let name = t
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "tensor missing name".to_string())?
                .to_string();
            let dtype = TensorDtype::from_str(
                t.get("dtype")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "tensor missing dtype".to_string())?,
            )?;
            let shape_arr = t
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| "tensor missing shape".to_string())?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for d in shape_arr {
                shape.push(d.as_usize().ok_or_else(|| "invalid shape dim".to_string())?);
            }
            let offset = t
                .get("offset")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| "tensor missing offset".to_string())?;
            let nbytes = t
                .get("nbytes")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| "tensor missing nbytes".to_string())?;
            if (offset as usize)
                .checked_add(nbytes as usize)
                .map_or(true, |end| end > payload_len)
            {
                return Err(format!("tensor '{}' out of payload bounds", name));
            }
            metas.push(EcbtQ4TensorMeta {
                name,
                dtype,
                shape,
                offset,
                nbytes,
            });
        }

        let payload = raw[ECBTQ4_HEADER_BYTES + header_json_len..].to_vec();
        Ok(Self {
            flags,
            sha256_hex: to_hex(&actual_sha),
            config,
            metas,
            payload,
        })
    }

    pub fn find(&self, name: &str) -> Option<&EcbtQ4TensorMeta> {
        self.metas.iter().find(|m| m.name == name)
    }

    pub fn tensor_bytes(&self, meta: &EcbtQ4TensorMeta) -> &[u8] {
        let s = meta.offset as usize;
        let e = s + meta.nbytes as usize;
        &self.payload[s..e]
    }

    pub fn get_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let meta = self
            .find(name)
            .ok_or_else(|| format!("missing tensor '{}'", name))?;
        if meta.dtype != TensorDtype::F32 {
            return Err(format!("tensor '{}' is {:?}, expected F32", name, meta.dtype));
        }
        let bytes = self.tensor_bytes(meta);
        if bytes.len() % 4 != 0 {
            return Err(format!("tensor '{}' F32 byte length not multiple of 4", name));
        }
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    pub fn get_q4(&self, name: &str) -> Result<Q4Matrix, String> {
        let meta = self
            .find(name)
            .ok_or_else(|| format!("missing tensor '{}'", name))?;
        if meta.dtype != TensorDtype::Q4_0 {
            return Err(format!("tensor '{}' is {:?}, expected Q4_0", name, meta.dtype));
        }
        if meta.shape.len() != 2 {
            return Err(format!("Q4_0 tensor '{}' must be 2D", name));
        }
        Q4Matrix::from_raw(meta.shape[0], meta.shape[1], self.tensor_bytes(meta).to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_roundtrip() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 3.140625, 0.00012207031, 65504.0, -12.375] {
            let h = f32_to_f16(v);
            let r = f16_to_f32(h);
            assert!(
                (v - r).abs() <= v.abs() * 1e-3 + 1e-6,
                "f16 roundtrip failed for {}: got {}",
                v,
                r
            );
        }
    }

    #[test]
    fn q4_quantize_dequantize_and_matvec_accuracy() {
        let rows = 128;
        let cols = 256;
        let mut w = vec![0.0f32; rows * cols];
        let mut seed = 20261125u64;
        for v in &mut w {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
            *v = u * 0.25;
        }
        let q = Q4Matrix::quantize_row_major(&w, rows, cols);
        assert!((q.bytes_per_weight() - 0.5625).abs() < 1e-6);

        let deq = q.dequantize_all();
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for (&a, &b) in w.iter().zip(deq.iter()) {
            sq_err += ((a - b) as f64).powi(2);
            sq_ref += (a as f64).powi(2);
        }
        let rel_rmse = (sq_err / sq_ref).sqrt();
        assert!(rel_rmse < 0.08, "Q4_0 relative RMSE too high: {}", rel_rmse);

        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.037).sin()).collect();
        let mut y_q4 = vec![0.0f32; rows];
        let mut y_q4_q8 = vec![0.0f32; rows];
        let mut y_deq = vec![0.0f32; rows];
        let mut y_fp32 = vec![0.0f32; rows];
        matvec_q4(&q, &x, &mut y_q4, 2);
        matvec_q4_q8(&q, &x, &mut y_q4_q8, 2);
        matvec_f32(&deq, rows, cols, &x, &mut y_deq, 2);
        matvec_f32(&w, rows, cols, &x, &mut y_fp32, 2);

        let max_q4_vs_deq = y_q4
            .iter()
            .zip(y_deq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_q4_vs_deq < 1e-5, "matvec_q4 vs dequant mismatch: {}", max_q4_vs_deq);

        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb)
        };
        assert!(cos_sim(&y_q4, &y_fp32) > 0.995);
        assert!(cos_sim(&y_q4_q8, &y_fp32) > 0.994);
    }

    #[test]
    fn avx2_vs_scalar_strict_parity() {
        let rows = 131; // non-multiple of 4 to test tail rows too!
        let cols = 512;
        let mut w = vec![0.0f32; rows * cols];
        let mut seed = 99991u64;
        for v in &mut w {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = (((seed >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0) * 0.4;
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.17).cos() * 1.5).collect();
        let q = Q4Matrix::quantize_row_major(&w, rows, cols);

        let mut y_q4_simd = vec![0.0f32; rows];
        let mut y_q4_scal = vec![0.0f32; rows];
        matvec_q4(&q, &x, &mut y_q4_simd, 2);
        matvec_q4_scalar(&q, &x, &mut y_q4_scal, 2);
        let diff_q4 = y_q4_simd
            .iter()
            .zip(y_q4_scal.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_q4 <= 1e-4, "AVX2 vs scalar matvec_q4 diff={} > 1e-4", diff_q4);

        let mut y_q8_simd = vec![0.0f32; rows];
        let mut y_q8_scal = vec![0.0f32; rows];
        matvec_q4_q8(&q, &x, &mut y_q8_simd, 2);
        matvec_q4_q8_scalar(&q, &x, &mut y_q8_scal, 2);
        let diff_q8 = y_q8_simd
            .iter()
            .zip(y_q8_scal.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_q8 <= 1e-4, "AVX2 vs scalar matvec_q4_q8 diff={} > 1e-4", diff_q8);

        let mut y_f32_simd = vec![0.0f32; rows];
        let mut y_f32_scal = vec![0.0f32; rows];
        matvec_f32(&w, rows, cols, &x, &mut y_f32_simd, 2);
        for r in 0..rows {
            y_f32_scal[r] = dot_f32_scalar(&w[r * cols..(r + 1) * cols], &x);
        }
        let diff_f32 = y_f32_simd
            .iter()
            .zip(y_f32_scal.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_f32 <= 1e-4, "AVX2 vs scalar dot_f32 diff={} > 1e-4", diff_f32);
    }

    #[test]
    fn ecbtq4_binary_sha256_and_tamper_detection() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("ecbt_test_q4_archive.ecbtq4");
        let w = vec![0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8].repeat(16);
        let q = Q4Matrix::quantize_row_major(&w, 4, 32);
        let mut wr = EcbtQ4Writer::new(JsonValue::object(vec![("hidden_size", JsonValue::Number(32.0))]), 1);
        wr.add_q4("w0", &q);
        wr.add_f32("norm", vec![4], &[1.0, 1.0, 1.0, 1.0]);
        let sha = wr.write_to_path(&p).unwrap();

        let arc = EcbtQ4Archive::load_verified(&p).unwrap();
        assert_eq!(arc.sha256_hex, sha);
        assert_eq!(arc.get_f32("norm").unwrap(), vec![1.0, 1.0, 1.0, 1.0]);
        assert_eq!(arc.get_q4("w0").unwrap().data, q.data);

        let mut bytes = std::fs::read(&p).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        std::fs::write(&p, &bytes).unwrap();
        let err = EcbtQ4Archive::load_verified(&p).err().unwrap();
        assert!(err.contains("TAMPER"), "unexpected error: {}", err);
        let _ = std::fs::remove_file(&p);
    }
}
