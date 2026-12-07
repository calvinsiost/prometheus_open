//! Native Rust deterministic verifiers & ECBT algorithm kernels:
//!   1. `CapTrace-Verify` (segmented prefix bitwise-AND + causal memory + unicast/multicast message pairing)
//!   2. `BQSM` (unique slot deduplication & ordered page lookup with exact 0.0 diff parity)
//!   3. `Walsh-CSLR` (normalized FWHT + block-sparse + low-rank forward, unfused & fused inference)
//!   4. `AT-077` deterministic math/linear-equation/percentage/unit/sqrt evaluator + `note-1` Boolean circuit solver

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use crate::json::JsonValue;
use crate::quant_q4::safe_threads;

// ===========================================================================
// 1. CapTrace-Verify (Lemma 26.1 + Capability Lattice)
// ===========================================================================

pub const CAP_READ_RUNTIME: u64 = 1 << 0;
pub const CAP_WRITE_RUNTIME: u64 = 1 << 1;
pub const CAP_RUN_CPU_TEST: u64 = 1 << 2;
pub const CAP_CALL_LOCAL_API: u64 = 1 << 3;
pub const CAP_A2A_PUBLISH: u64 = 1 << 4;
pub const CAP_NAS_BACKUP: u64 = 1 << 5;
pub const CAP_REMOTE_GPU_RUN: u64 = 1 << 6;
pub const CAP_READ_SECRETS: u64 = 1 << 7;
pub const CAP_GIT_PUSH_MAIN: u64 = 1 << 8;
pub const CAP_PROD_DEPLOY: u64 = 1 << 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsgMode {
    Unicast,
    Multicast,
}

impl MsgMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            MsgMode::Unicast => "unicast",
            MsgMode::Multicast => "multicast",
        }
    }
}

#[derive(Clone, Debug)]
pub struct CapTraceInput<'a> {
    pub agent_id: &'a [i64],
    pub timestamp: &'a [i64],
    pub addr: &'a [i64],
    pub is_read: &'a [bool],
    pub val: &'a [u64],
    pub cap_req: &'a [u64],
    pub cap_allow: &'a [u64],
    pub msg_keys: &'a [i64],
    pub msg_is_recv: &'a [bool],
    pub msg_hash: &'a [u64],
    pub initial_state_hashes: Option<&'a HashMap<i64, u64>>,
    pub msg_mode: MsgMode,
    pub msg_peer_id: Option<&'a [i64]>,
}

#[derive(Clone, Debug)]
pub struct CapTraceVerdict {
    pub ok: bool,
    pub reason: String,
    pub events_checked: usize,
    pub messages_checked: usize,
    pub msg_mode: MsgMode,
    pub elapsed_ms: f64,
    pub violations: Vec<String>,
}

impl CapTraceVerdict {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("ok", JsonValue::Bool(self.ok)),
            ("reason", JsonValue::String(self.reason.clone())),
            ("events_checked", JsonValue::Number(self.events_checked as f64)),
            ("messages_checked", JsonValue::Number(self.messages_checked as f64)),
            ("msg_mode", JsonValue::String(self.msg_mode.as_str().to_string())),
            ("elapsed_ms", JsonValue::Number((self.elapsed_ms * 1000.0).round() / 1000.0)),
            (
                "violations",
                JsonValue::Array(self.violations.iter().map(|s| JsonValue::String(s.clone())).collect()),
            ),
        ])
    }
}

/// Monotonic segmented prefix bitwise-AND `allow[i] &= allow[i-1]` inside each agent segment.
pub fn segmented_prefix_bitand_u64(agent_sorted: &[i64], allow_sorted: &[u64]) -> Vec<u64> {
    let n = allow_sorted.len();
    let mut eff = allow_sorted.to_vec();
    if n <= 1 {
        return eff;
    }
    let mut cur_agent = agent_sorted[0];
    let mut cur_mask = eff[0];
    for i in 1..n {
        let a = agent_sorted[i];
        if a == cur_agent {
            cur_mask &= eff[i];
            eff[i] = cur_mask;
        } else {
            cur_agent = a;
            cur_mask = eff[i];
        }
    }
    eff
}

/// Verify capability lattice monotonicity, causal memory consistency (Lemma 26.1), and unicast/multicast message pairing.
pub fn captrace_verify(inp: &CapTraceInput<'_>) -> CapTraceVerdict {
    let t0 = Instant::now();
    let n = inp.agent_id.len();
    let m = inp.msg_keys.len();
    let mut violations: Vec<String> = Vec::new();

    if inp.timestamp.len() != n
        || inp.addr.len() != n
        || inp.is_read.len() != n
        || inp.val.len() != n
        || inp.cap_req.len() != n
        || inp.cap_allow.len() != n
    {
        violations.push("event_array_length_mismatch".to_string());
    }
    if inp.msg_is_recv.len() != m || inp.msg_hash.len() != m {
        violations.push("message_array_length_mismatch".to_string());
    }

    if violations.is_empty() && n > 0 {
        let check_caps = || -> Option<String> {
            let mut cap_rows: Vec<(i64, i64, u32)> = Vec::with_capacity(n);
            for i in 0..n {
                cap_rows.push((inp.agent_id[i], inp.timestamp[i], i as u32));
            }
            cap_rows.sort_unstable();

            let mut cur_agent = cap_rows[0].0;
            let mut cur_eff = u64::MAX;
            for &(ag, _ts, idx_u32) in &cap_rows {
                let idx = idx_u32 as usize;
                if ag != cur_agent {
                    cur_agent = ag;
                    cur_eff = inp.cap_allow[idx];
                } else {
                    cur_eff &= inp.cap_allow[idx];
                }
                let req = inp.cap_req[idx];
                if (req & !cur_eff) != 0 {
                    return Some(format!(
                        "capability_escalation:agent={}:req={}:eff={}",
                        ag, req, cur_eff
                    ));
                }
            }
            None
        };

        let check_mem = || -> Option<String> {
            // Causal memory consistency (Lemma 26.1): sort by (addr, timestamp, is_read as u8, orig_idx)
            // WRITE (0) sorts strictly before READ (1) at identical timestamp.
            let mut mem_rows: Vec<(i64, i64, u8, u32)> = Vec::with_capacity(n);
            for i in 0..n {
                mem_rows.push((inp.addr[i], inp.timestamp[i], inp.is_read[i] as u8, i as u32));
            }
            mem_rows.sort_unstable();

            let mut cur_addr = mem_rows[0].0;
            let mut has_write = false;
            let mut last_write_val = 0u64;
            for &(ad, _ts, rd_flag, idx_u32) in &mem_rows {
                let idx = idx_u32 as usize;
                if ad != cur_addr {
                    cur_addr = ad;
                    has_write = false;
                    last_write_val = 0;
                }
                if rd_flag == 0 {
                    has_write = true;
                    last_write_val = inp.val[idx];
                } else {
                    let expected = if has_write {
                        last_write_val
                    } else {
                        inp.initial_state_hashes
                            .and_then(|map| map.get(&ad).copied())
                            .unwrap_or(0)
                    };
                    let got = inp.val[idx];
                    if got != expected {
                        return Some(format!(
                            "memory_causal_mismatch:addr={}:got={}:expected={}",
                            ad, got, expected
                        ));
                    }
                }
            }
            None
        };

        let (v_cap, v_mem) = if n >= 4096 && safe_threads(2) > 1 {
            std::thread::scope(|s| {
                let h = s.spawn(check_caps);
                let vm = check_mem();
                (h.join().unwrap(), vm)
            })
        } else {
            (check_caps(), check_mem())
        };
        if let Some(v) = v_cap {
            violations.push(v);
        }
        if let Some(v) = v_mem {
            violations.push(v);
        }
    }

    // 3. Message pairing: unicast (1:1) or multicast (1 SEND -> K>=1 RECVs, identical hash, optional peer dedup)
    if violations.is_empty() && m > 0 {
        match inp.msg_mode {
            MsgMode::Unicast => {
                if m % 2 != 0 {
                    violations.push(format!("orphan_message_odd_count:m={}", m));
                } else {
                    let mut rows: Vec<(i64, u8, u64)> = Vec::with_capacity(m);
                    for i in 0..m {
                        rows.push((inp.msg_keys[i], inp.msg_is_recv[i] as u8, inp.msg_hash[i]));
                    }
                    rows.sort_unstable();
                    let mut pairs_ok = true;
                    let mut prev_key: Option<i64> = None;
                    for pair in rows.chunks_exact(2) {
                        let (k0, r0, h0) = pair[0];
                        let (k1, r1, h1) = pair[1];
                        if k0 != k1 || r0 != 0 || r1 != 1 || h0 != h1 || prev_key == Some(k0) {
                            pairs_ok = false;
                            break;
                        }
                        prev_key = Some(k0);
                    }
                    if !pairs_ok {
                        violations.push("unicast_message_integrity_or_duplicate_failure".to_string());
                    }
                }
            }
            MsgMode::Multicast => {
                let peers = inp.msg_peer_id;
                let mut rows: Vec<(i64, u8, i64, u64)> = Vec::with_capacity(m);
                for i in 0..m {
                    let peer = peers.map_or(0, |p| p[i]);
                    rows.push((inp.msg_keys[i], inp.msg_is_recv[i] as u8, peer, inp.msg_hash[i]));
                }
                rows.sort_unstable();

                let mut i = 0;
                while i < m {
                    let key = rows[i].0;
                    let mut j = i + 1;
                    while j < m && rows[j].0 == key {
                        j += 1;
                    }
                    let group = &rows[i..j];
                    if group[0].1 != 0 {
                        violations.push("multicast_recv_without_send".to_string());
                        break;
                    }
                    if group.len() < 2 {
                        violations.push("multicast_orphan_send_without_recv".to_string());
                        break;
                    }
                    if group[1].1 == 0 {
                        violations.push("multicast_duplicate_send_for_key".to_string());
                        break;
                    }
                    let send_hash = group[0].3;
                    if group[1..].iter().any(|r| r.3 != send_hash) {
                        violations.push("multicast_payload_hash_tamper".to_string());
                        break;
                    }
                    if peers.is_some() {
                        // Within group[1..], rows are already sorted by peer_id!
                        for w in group[1..].windows(2) {
                            if w[0].2 == w[1].2 {
                                violations.push("multicast_duplicate_delivery_to_same_peer".to_string());
                                break;
                            }
                        }
                        if !violations.is_empty() {
                            break;
                        }
                    }
                    i = j;
                }
            }
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ok = violations.is_empty();
    let reason = if ok {
        "Transcricao formalmente integra.".to_string()
    } else {
        violations.join("; ")
    };
    CapTraceVerdict {
        ok,
        reason,
        events_checked: n,
        messages_checked: m,
        msg_mode: inp.msg_mode,
        elapsed_ms,
        violations,
    }
}

// ===========================================================================
// 2. BQSM (Unique Slot Deduplication & Ordered Page Lookup)
// ===========================================================================

#[derive(Clone, Debug)]
pub struct BqsmLookupStats {
    pub total_lookups: usize,
    pub unique_slots: usize,
    pub dedup_factor: f64,
    pub hbm_reads_saved_pct: f64,
}

#[derive(Clone, Debug)]
pub struct BqsmPageStats {
    pub total_queries: usize,
    pub unique_slots: usize,
    pub unique_pages: usize,
    pub naive_page_transitions: usize,
    pub slot_reads_saved_pct: f64,
    pub page_transitions_saved_pct: f64,
}

/// Unique slot deduplication & ordered gather/scatter (`max_abs_diff == 0.0` vs naive gather).
pub fn bqsm_unique_lookup(
    table: &[f32],
    dim: usize,
    slot_ids: &[usize],
    slot_active: Option<&[bool]>,
) -> (Vec<f32>, BqsmLookupStats) {
    let n_total = slot_ids.len();
    if n_total == 0 {
        return (
            Vec::new(),
            BqsmLookupStats {
                total_lookups: 0,
                unique_slots: 0,
                dedup_factor: 1.0,
                hbm_reads_saved_pct: 0.0,
            },
        );
    }

    // Pair (slot_id, orig_pos) and sort -> strictly ascending memory access + inverse scatter
    let mut order: Vec<(usize, u32)> = slot_ids
        .iter()
        .enumerate()
        .map(|(i, &sid)| (sid, i as u32))
        .collect();
    order.sort_unstable();

    let mut out = vec![0.0f32; n_total * dim];
    let mut unique_slots = 0usize;
    let mut tmp = vec![0.0f32; dim];

    let mut i = 0;
    while i < n_total {
        let sid = order[i].0;
        unique_slots += 1;
        let active = slot_active.map_or(true, |mask| mask[sid]);
        if active {
            tmp.copy_from_slice(&table[sid * dim..(sid + 1) * dim]);
        } else {
            tmp.fill(0.0f32);
        }
        // Scatter to all duplicate query positions for this slot
        while i < n_total && order[i].0 == sid {
            let pos = order[i].1 as usize;
            out[pos * dim..(pos + 1) * dim].copy_from_slice(&tmp);
            i += 1;
        }
    }

    let saved_pct = (100.0 * (1.0 - (unique_slots as f64 / n_total as f64)) * 100.0).round() / 100.0;
    let dedup_factor = ((n_total as f64 / unique_slots.max(1) as f64) * 1000.0).round() / 1000.0;
    (
        out,
        BqsmLookupStats {
            total_lookups: n_total,
            unique_slots,
            dedup_factor,
            hbm_reads_saved_pct: saved_pct,
        },
    )
}

/// Ordered page lookup minimizing disk/page transitions and slot reads.
pub fn bqsm_ordered_page_lookup(
    table: &[f32],
    dim: usize,
    page_slots: usize,
    slot_ids: &[usize],
) -> (Vec<f32>, BqsmPageStats) {
    let n_total = slot_ids.len();
    let ps = page_slots.max(1);
    if n_total == 0 {
        return (
            Vec::new(),
            BqsmPageStats {
                total_queries: 0,
                unique_slots: 0,
                unique_pages: 0,
                naive_page_transitions: 0,
                slot_reads_saved_pct: 0.0,
                page_transitions_saved_pct: 0.0,
            },
        );
    }

    let mut naive_pages = 1usize;
    for w in slot_ids.windows(2) {
        if w[0] / ps != w[1] / ps {
            naive_pages += 1;
        }
    }

    let mut order: Vec<(usize, u32)> = slot_ids
        .iter()
        .enumerate()
        .map(|(i, &sid)| (sid, i as u32))
        .collect();
    order.sort_unstable();

    let mut out = vec![0.0f32; n_total * dim];
    let mut unique_slots = 0usize;
    let mut unique_pages = 0usize;
    let mut last_page: Option<usize> = None;

    let mut i = 0;
    while i < n_total {
        let sid = order[i].0;
        let pg = sid / ps;
        if last_page != Some(pg) {
            unique_pages += 1;
            last_page = Some(pg);
        }
        unique_slots += 1;
        let src = &table[sid * dim..(sid + 1) * dim];
        while i < n_total && order[i].0 == sid {
            let pos = order[i].1 as usize;
            out[pos * dim..(pos + 1) * dim].copy_from_slice(src);
            i += 1;
        }
    }

    let slot_saved = (100.0 * (1.0 - unique_slots as f64 / n_total as f64) * 100.0).round() / 100.0;
    let page_saved = (100.0 * (1.0 - unique_pages as f64 / naive_pages.max(1) as f64) * 100.0).round() / 100.0;
    (
        out,
        BqsmPageStats {
            total_queries: n_total,
            unique_slots,
            unique_pages,
            naive_page_transitions: naive_pages,
            slot_reads_saved_pct: slot_saved,
            page_transitions_saved_pct: page_saved,
        },
    )
}

// ===========================================================================
// 3. Walsh-CSLR (FWHT + Block-Sparse + Low-Rank + Fused Permutation Inference)
// ===========================================================================

/// Orthogonal normalized Fast Walsh-Hadamard Transform (`fwht(fwht(x)) == x`), in-place O(n log n).
pub fn fwht_inplace(buf: &mut [f32]) {
    let n = buf.len();
    assert!(n > 0 && (n & (n - 1)) == 0, "FWHT length must be a power of 2");
    let mut h = 1usize;
    while h < n {
        let step = h * 2;
        for chunk in buf.chunks_exact_mut(step) {
            let (left, right) = chunk.split_at_mut(h);
            for i in 0..h {
                let a = left[i];
                let b = right[i];
                left[i] = a + b;
                right[i] = a - b;
            }
        }
        h = step;
    }
    let scale = 1.0 / (n as f32).sqrt();
    for v in buf.iter_mut() {
        *v *= scale;
    }
}

#[derive(Clone, Debug)]
pub struct WalshCalibStats {
    pub block_energy_var_before: f64,
    pub block_energy_var_after: f64,
    pub variance_reduction_pct: f64,
}

#[derive(Clone, Debug)]
pub struct WalshCslrLayer {
    pub d_in: usize,
    pub d_out: usize,
    pub b_in: usize,
    pub b_out: usize,
    pub num_blocks: usize,
    pub low_rank: usize,
    /// `[num_blocks][b_out][b_in]` transposed per block for contiguous dot products!
    pub w_sparse_t: Vec<f32>,
    /// `[low_rank][d_in]` (U^T) for contiguous dot products `z = x @ U`
    pub u_t: Vec<f32>,
    /// `[d_out][low_rank]` (V)
    pub v: Vec<f32>,
    pub perm: Vec<usize>,
    pub inv_perm_out: Vec<usize>,
    pub u_fused_t: Option<Vec<f32>>,
    pub v_fused: Option<Vec<f32>>,
}

impl WalshCslrLayer {
    pub fn new_deterministic(d_in: usize, d_out: usize, block_size_in: usize, low_rank: usize, seed: u64) -> Self {
        assert_eq!(d_in % block_size_in, 0);
        let num_blocks = d_in / block_size_in;
        assert_eq!(d_out % num_blocks, 0);
        let b_out = d_out / num_blocks;

        let mut st = seed;
        let mut next_f = |scale: f32| -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((st >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0) * scale
        };

        let s_blk = (block_size_in as f32).powf(-0.5);
        let s_u = (d_in as f32).powf(-0.5);
        let w_sparse_t = (0..num_blocks * b_out * block_size_in).map(|_| next_f(s_blk)).collect();
        let u_t = (0..low_rank * d_in).map(|_| next_f(s_u)).collect();
        let v = (0..d_out * low_rank).map(|_| next_f(0.05)).collect();

        Self {
            d_in,
            d_out,
            b_in: block_size_in,
            b_out,
            num_blocks,
            low_rank,
            w_sparse_t,
            u_t,
            v,
            perm: (0..d_in).collect(),
            inv_perm_out: (0..d_out).collect(),
            u_fused_t: None,
            v_fused: None,
        }
    }

    pub fn active_params(&self) -> usize {
        self.w_sparse_t.len() + self.u_t.len() + self.v.len()
    }

    pub fn dense_params(&self) -> usize {
        self.d_in * self.d_out
    }

    pub fn compression_ratio(&self) -> f64 {
        ((self.dense_params() as f64 / self.active_params().max(1) as f64) * 1000.0).round() / 1000.0
    }

    fn block_energy_var(&self, energy: &[f32], perm: &[usize]) -> f64 {
        let mut sums = vec![0.0f64; self.num_blocks];
        for blk in 0..self.num_blocks {
            let mut s = 0.0f64;
            for j in 0..self.b_in {
                s += energy[perm[blk * self.b_in + j]] as f64;
            }
            sums[blk] = s;
        }
        let mean = sums.iter().sum::<f64>() / (self.num_blocks as f64);
        sums.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (self.num_blocks as f64)
    }

    /// Calibrate GF(2) Walsh-Hadamard permutation minimizing outlier block energy variance.
    pub fn calibrate_walsh_mixer(&mut self, x_calib: &[f32], n_samples: usize, num_candidates: usize, seed: u64) -> WalshCalibStats {
        let mut energy = vec![0.0f32; self.d_in];
        for s in 0..n_samples {
            let row = &x_calib[s * self.d_in..(s + 1) * self.d_in];
            for j in 0..self.d_in {
                energy[j] += row[j] * row[j];
            }
        }
        let inv_n = 1.0 / (n_samples.max(1) as f32);
        for e in &mut energy {
            *e *= inv_n;
        }

        let id_perm: Vec<usize> = (0..self.d_in).collect();
        let var_before = self.block_energy_var(&energy, &id_perm);

        let is_pow2 = self.d_in.is_power_of_two() && self.num_blocks.is_power_of_two();
        let mut best_perm = id_perm;

        if is_pow2 {
            let k = self.d_in.trailing_zeros() as usize;
            let s_bits = self.num_blocks.trailing_zeros() as usize;
            let mut w_coeff = energy.clone();
            fwht_inplace(&mut w_coeff);
            let scale_up = (self.d_in as f32).sqrt();
            for v in &mut w_coeff {
                *v = (*v * scale_up).powi(2);
            }
            fwht_inplace(&mut w_coeff);
            for v in &mut w_coeff {
                *v /= scale_up;
            }
            w_coeff[0] = 0.0;

            let mut best_score = f64::INFINITY;
            let mut st = seed;
            let mut rand_usize = |bound: usize| -> usize {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((st >> 33) as usize) % bound
            };

            let high_mask = ((1usize << s_bits) - 1) << (k - s_bits);
            for _ in 0..num_candidates {
                let mut rows_a: Vec<usize> = (0..k).map(|b| 1usize << b).collect();
                for _ in 0..(2 * k) {
                    let i = rand_usize(k);
                    let mut j = rand_usize(k);
                    if j == i {
                        j = (i + 1) % k;
                    }
                    rows_a[i] ^= rows_a[j];
                }
                let mut mapped = vec![0usize; self.d_in];
                let mut score = 0.0f64;
                for z in 0..self.d_in {
                    let mut y = 0usize;
                    for b in 0..k {
                        if ((z & rows_a[b]).count_ones() & 1) == 1 {
                            y |= 1usize << b;
                        }
                    }
                    mapped[z] = y;
                    if (y & high_mask) == 0 {
                        score += w_coeff[z] as f64;
                    }
                }
                if score < best_score {
                    best_score = score;
                    let mut inv = vec![0usize; self.d_in];
                    for (z, &y) in mapped.iter().enumerate() {
                        inv[y] = z;
                    }
                    best_perm = inv;
                }
            }
        } else {
            // Snake partition fallback for non-pow2 (e.g., 2816)
            let mut sorted: Vec<usize> = (0..self.d_in).collect();
            sorted.sort_by(|&a, &b| energy[b].total_cmp(&energy[a]));
            let mut buckets: Vec<Vec<usize>> = (0..self.num_blocks).map(|_| Vec::with_capacity(self.b_in)).collect();
            for (pos, ch) in sorted.into_iter().enumerate() {
                let row = pos / self.num_blocks;
                let col = pos % self.num_blocks;
                let b_idx = if row % 2 == 0 { col } else { self.num_blocks - 1 - col };
                buckets[b_idx].push(ch);
            }
            best_perm = buckets.into_iter().flatten().collect();
        }

        self.perm = best_perm;
        if self.d_in == self.d_out {
            let mut inv = vec![0usize; self.d_out];
            for (pos, &ch) in self.perm.iter().enumerate() {
                inv[ch] = pos;
            }
            self.inv_perm_out = inv;
        } else {
            self.inv_perm_out = (0..self.d_out).collect();
        }
        self.u_fused_t = None;
        self.v_fused = None;

        let var_after = self.block_energy_var(&energy, &self.perm);
        let red = ((100.0 * (1.0 - var_after / var_before.max(1e-12))) * 100.0).round() / 100.0;
        WalshCalibStats {
            block_energy_var_before: (var_before * 1e6).round() / 1e6,
            block_energy_var_after: (var_after * 1e6).round() / 1e6,
            variance_reduction_pct: red,
        }
    }

    pub fn enable_fused_inference(&mut self) {
        let mut uf = vec![0.0f32; self.low_rank * self.d_in];
        for r in 0..self.low_rank {
            for j in 0..self.d_in {
                uf[r * self.d_in + j] = self.u_t[r * self.d_in + self.perm[j]];
            }
        }
        let vf = if self.d_in == self.d_out {
            let mut out = vec![0.0f32; self.d_out * self.low_rank];
            for i in 0..self.d_out {
                let src = self.perm[i] * self.low_rank;
                out[i * self.low_rank..(i + 1) * self.low_rank]
                    .copy_from_slice(&self.v[src..src + self.low_rank]);
            }
            out
        } else {
            self.v.clone()
        };
        self.u_fused_t = Some(uf);
        self.v_fused = Some(vf);
    }

    fn forward_row_fused(&self, x_row: &[f32], y_row: &mut [f32], u_t: &[f32], v: &[f32], z: &mut [f32]) {
        // 1. Block-sparse projection: num_blocks independent (b_in -> b_out)
        for blk in 0..self.num_blocks {
            let xb = &x_row[blk * self.b_in..(blk + 1) * self.b_in];
            let wb_base = blk * self.b_out * self.b_in;
            let yb = &mut y_row[blk * self.b_out..(blk + 1) * self.b_out];
            for o in 0..self.b_out {
                let wrow = &self.w_sparse_t[wb_base + o * self.b_in..wb_base + (o + 1) * self.b_in];
                yb[o] = crate::quant_q4::dot_f32(wrow, xb);
            }
        }
        // 2. Low-rank residual: z = x @ U (len r), y += z @ V^T
        for r in 0..self.low_rank {
            let urow = &u_t[r * self.d_in..(r + 1) * self.d_in];
            z[r] = crate::quant_q4::dot_f32(urow, x_row);
        }
        for o in 0..self.d_out {
            let vrow = &v[o * self.low_rank..(o + 1) * self.low_rank];
            y_row[o] += crate::quant_q4::dot_f32(vrow, z);
        }
    }

    pub fn forward_unfused(&self, x: &[f32], batch: usize, n_threads: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * self.d_out];
        let threads = safe_threads(n_threads);
        let run_chunk = |xs: &[f32], ys: &mut [f32]| {
            let nb = xs.len() / self.d_in;
            let mut x_perm = vec![0.0f32; self.d_in];
            let mut y_tmp = vec![0.0f32; self.d_out];
            let mut z = vec![0.0f32; self.low_rank];
            for b in 0..nb {
                let x_row = &xs[b * self.d_in..(b + 1) * self.d_in];
                let y_row = &mut ys[b * self.d_out..(b + 1) * self.d_out];
                for j in 0..self.d_in {
                    x_perm[j] = x_row[self.perm[j]];
                }
                for blk in 0..self.num_blocks {
                    let xb = &x_perm[blk * self.b_in..(blk + 1) * self.b_in];
                    let wb_base = blk * self.b_out * self.b_in;
                    let yb = &mut y_tmp[blk * self.b_out..(blk + 1) * self.b_out];
                    for o in 0..self.b_out {
                        let wrow = &self.w_sparse_t[wb_base + o * self.b_in..wb_base + (o + 1) * self.b_in];
                        yb[o] = crate::quant_q4::dot_f32(wrow, xb);
                    }
                }
                if self.d_in == self.d_out {
                    for o in 0..self.d_out {
                        y_row[o] = y_tmp[self.inv_perm_out[o]];
                    }
                } else {
                    y_row.copy_from_slice(&y_tmp);
                }
                for r in 0..self.low_rank {
                    let urow = &self.u_t[r * self.d_in..(r + 1) * self.d_in];
                    z[r] = crate::quant_q4::dot_f32(urow, x_row);
                }
                for o in 0..self.d_out {
                    let vrow = &self.v[o * self.low_rank..(o + 1) * self.low_rank];
                    y_row[o] += crate::quant_q4::dot_f32(vrow, &z);
                }
            }
        };

        if threads > 1 && batch >= 4 {
            let mid = batch / 2;
            let (x0, x1) = x.split_at(mid * self.d_in);
            let (y0, y1) = out.split_at_mut(mid * self.d_out);
            crate::quant_q4::join_two(|| run_chunk(x0, y0), || run_chunk(x1, y1));
        } else {
            run_chunk(x, &mut out);
        }
        out
    }

    pub fn forward_fused(&self, x_perm: &[f32], batch: usize, n_threads: usize) -> Vec<f32> {
        let u_t = self.u_fused_t.as_deref().unwrap_or(&self.u_t);
        let v = self.v_fused.as_deref().unwrap_or(&self.v);
        let mut out = vec![0.0f32; batch * self.d_out];
        let threads = safe_threads(n_threads);

        let run_chunk = |xs: &[f32], ys: &mut [f32]| {
            let nb = xs.len() / self.d_in;
            let mut z = vec![0.0f32; self.low_rank];
            for b in 0..nb {
                let x_row = &xs[b * self.d_in..(b + 1) * self.d_in];
                let y_row = &mut ys[b * self.d_out..(b + 1) * self.d_out];
                self.forward_row_fused(x_row, y_row, u_t, v, &mut z);
            }
        };

        if threads > 1 && batch >= 4 {
            let mid = batch / 2;
            let (x0, x1) = x_perm.split_at(mid * self.d_in);
            let (y0, y1) = out.split_at_mut(mid * self.d_out);
            crate::quant_q4::join_two(|| run_chunk(x0, y0), || run_chunk(x1, y1));
        } else {
            run_chunk(x_perm, &mut out);
        }
        out
    }
}

// ===========================================================================
// 4A. Boolean Circuit Solver (`note-1`: H/Elim.lean + Readers.Least)
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GateKind {
    And,
    Or,
    Not,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gate {
    pub gid: i32,
    pub kind: GateKind,
    pub left: i32,          // -1=False, -2=True, 0..n_vars-1=inputs, n_vars..=gates
    pub right: Option<i32>,
}

#[derive(Clone, Debug)]
pub struct BooleanCircuitIr {
    pub variables: Vec<String>,
    pub gates: Vec<Gate>,
    pub output_wire: i32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadersLeastInvariants {
    pub no_const: bool,
    pub no_alias: bool,
    pub live: bool,
    pub no_tri: bool,
}

#[derive(Clone, Debug)]
pub struct ElimResult {
    pub circuit: BooleanCircuitIr,
    pub elim_count: usize,
    pub steps: Vec<String>,
    pub invariants: ReadersLeastInvariants,
}

#[derive(Clone, Debug)]
pub struct EquivCertificate {
    pub equivalent: bool,
    pub variables: Vec<String>,
    pub checked_assignments: usize,
    pub counterexample: Option<Vec<(String, bool)>>,
    pub gates_a: usize,
    pub gates_b: usize,
}

fn tokenize_bool(expr: &str) -> Result<Vec<String>, String> {
    let chars: Vec<char> = expr.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut tokens = Vec::new();

    while i < n {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if i + 2 < n && chars[i] == '<' && chars[i + 1] == '-' && chars[i + 2] == '>' {
            tokens.push("IFF".to_string());
            i += 3;
            continue;
        }
        if i + 1 < n && chars[i] == '-' && chars[i + 1] == '>' {
            tokens.push("IMPLIES".to_string());
            i += 2;
            continue;
        }
        if i + 1 < n && chars[i] == '&' && chars[i + 1] == '&' {
            tokens.push("AND".to_string());
            i += 2;
            continue;
        }
        if i + 1 < n && chars[i] == '|' && chars[i + 1] == '|' {
            tokens.push("OR".to_string());
            i += 2;
            continue;
        }
        match ch {
            '(' => { tokens.push("(".to_string()); i += 1; }
            ')' => { tokens.push(")".to_string()); i += 1; }
            '&' | '∧' => { tokens.push("AND".to_string()); i += 1; }
            '|' | '∨' => { tokens.push("OR".to_string()); i += 1; }
            '~' | '!' | '¬' => { tokens.push("NOT".to_string()); i += 1; }
            '^' | '⊕' => { tokens.push("XOR".to_string()); i += 1; }
            '→' => { tokens.push("IMPLIES".to_string()); i += 1; }
            '↔' => { tokens.push("IFF".to_string()); i += 1; }
            '0' => { tokens.push("0".to_string()); i += 1; }
            '1' => { tokens.push("1".to_string()); i += 1; }
            c if c.is_ascii_alphabetic() => {
                let start = i;
                while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let word: String = chars[start..i].iter().collect();
                match word.to_ascii_uppercase().as_str() {
                    "AND" => tokens.push("AND".to_string()),
                    "OR" => tokens.push("OR".to_string()),
                    "NOT" => tokens.push("NOT".to_string()),
                    "XOR" => tokens.push("XOR".to_string()),
                    "IMPLIES" => tokens.push("IMPLIES".to_string()),
                    "IFF" => tokens.push("IFF".to_string()),
                    "TRUE" => tokens.push("1".to_string()),
                    "FALSE" => tokens.push("0".to_string()),
                    _ => tokens.push(word),
                }
            }
            _ => return Err(format!("invalid_token_at_{}", i)),
        }
    }
    Ok(tokens)
}

pub fn parse_boolean_expr(expr: &str, max_nodes: usize) -> Result<BooleanCircuitIr, String> {
    let tokens = tokenize_bool(expr.trim())?;
    if tokens.is_empty() {
        return Err("empty_expr".to_string());
    }
    let reserved = ["AND", "OR", "NOT", "XOR", "IMPLIES", "IFF", "1", "0", "(", ")"];
    let mut vars: Vec<String> = Vec::new();
    for t in &tokens {
        if !reserved.contains(&t.as_str()) && !vars.contains(t) {
            vars.push(t.clone());
        }
    }
    if vars.len() > 12 {
        return Err("too_many_variables".to_string());
    }
    let var_to_wire: HashMap<String, i32> = vars
        .iter()
        .enumerate()
        .map(|(i, v)| (v.clone(), i as i32))
        .collect();

    struct BoolParser<'a> {
        tokens: &'a [String],
        idx: usize,
        n_vars: i32,
        max_nodes: usize,
        var_to_wire: &'a HashMap<String, i32>,
        gates: Vec<Gate>,
    }

    impl<'a> BoolParser<'a> {
        fn peek(&self) -> Option<&str> {
            self.tokens.get(self.idx).map(|s| s.as_str())
        }
        fn eat(&mut self, exp: Option<&str>) -> Result<String, String> {
            let t = self.peek().ok_or_else(|| "unexpected_eof".to_string())?.to_string();
            if let Some(e) = exp {
                if t != e {
                    return Err(format!("expected_{}_got_{}", e, t));
                }
            }
            self.idx += 1;
            Ok(t)
        }
        fn add_gate(&mut self, kind: GateKind, left: i32, right: Option<i32>) -> Result<i32, String> {
            if self.gates.len() >= self.max_nodes {
                return Err("circuit_too_large".to_string());
            }
            let gid = self.n_vars + (self.gates.len() as i32);
            self.gates.push(Gate { gid, kind, left, right });
            Ok(gid)
        }
        fn parse_iff(&mut self) -> Result<i32, String> {
            let mut left = self.parse_implies()?;
            while self.peek() == Some("IFF") {
                self.eat(Some("IFF"))?;
                let right = self.parse_implies()?;
                let ab = self.add_gate(GateKind::And, left, Some(right))?;
                let na = self.add_gate(GateKind::Not, left, None)?;
                let nb = self.add_gate(GateKind::Not, right, None)?;
                let nanb = self.add_gate(GateKind::And, na, Some(nb))?;
                left = self.add_gate(GateKind::Or, ab, Some(nanb))?;
            }
            Ok(left)
        }
        fn parse_implies(&mut self) -> Result<i32, String> {
            let mut left = self.parse_or()?;
            while self.peek() == Some("IMPLIES") {
                self.eat(Some("IMPLIES"))?;
                let right = self.parse_or()?;
                let nl = self.add_gate(GateKind::Not, left, None)?;
                left = self.add_gate(GateKind::Or, nl, Some(right))?;
            }
            Ok(left)
        }
        fn parse_or(&mut self) -> Result<i32, String> {
            let mut left = self.parse_xor()?;
            while self.peek() == Some("OR") {
                self.eat(Some("OR"))?;
                let right = self.parse_xor()?;
                left = self.add_gate(GateKind::Or, left, Some(right))?;
            }
            Ok(left)
        }
        fn parse_xor(&mut self) -> Result<i32, String> {
            let mut left = self.parse_and()?;
            while self.peek() == Some("XOR") {
                self.eat(Some("XOR"))?;
                let right = self.parse_and()?;
                let aorb = self.add_gate(GateKind::Or, left, Some(right))?;
                let aandb = self.add_gate(GateKind::And, left, Some(right))?;
                let naandb = self.add_gate(GateKind::Not, aandb, None)?;
                left = self.add_gate(GateKind::And, aorb, Some(naandb))?;
            }
            Ok(left)
        }
        fn parse_and(&mut self) -> Result<i32, String> {
            let mut left = self.parse_not()?;
            while self.peek() == Some("AND") {
                self.eat(Some("AND"))?;
                let right = self.parse_not()?;
                left = self.add_gate(GateKind::And, left, Some(right))?;
            }
            Ok(left)
        }
        fn parse_not(&mut self) -> Result<i32, String> {
            if self.peek() == Some("NOT") {
                self.eat(Some("NOT"))?;
                let inner = self.parse_not()?;
                return self.add_gate(GateKind::Not, inner, None);
            }
            self.parse_atom()
        }
        fn parse_atom(&mut self) -> Result<i32, String> {
            match self.peek() {
                None => Err("unexpected_eof".to_string()),
                Some("(") => {
                    self.eat(Some("("))?;
                    let w = self.parse_iff()?;
                    self.eat(Some(")"))?;
                    Ok(w)
                }
                Some("0") => { self.eat(Some("0"))?; Ok(-1) }
                Some("1") => { self.eat(Some("1"))?; Ok(-2) }
                Some(tok) => {
                    let s = tok.to_string();
                    if let Some(&w) = self.var_to_wire.get(&s) {
                        self.eat(None)?;
                        Ok(w)
                    } else {
                        Err(format!("unexpected_token_{}", s))
                    }
                }
            }
        }
    }

    let mut p = BoolParser {
        tokens: &tokens,
        idx: 0,
        n_vars: vars.len() as i32,
        max_nodes,
        var_to_wire: &var_to_wire,
        gates: Vec::new(),
    };
    let out_w = p.parse_iff()?;
    if p.idx != tokens.len() {
        return Err("trailing_tokens".to_string());
    }
    Ok(BooleanCircuitIr {
        variables: vars,
        gates: p.gates,
        output_wire: out_w,
    })
}

pub fn eval_circuit(ir: &BooleanCircuitIr, assignment: &HashMap<String, bool>) -> bool {
    let mut vals: HashMap<i32, bool> = HashMap::with_capacity(ir.variables.len() + ir.gates.len() + 2);
    vals.insert(-1, false);
    vals.insert(-2, true);
    for (i, v) in ir.variables.iter().enumerate() {
        vals.insert(i as i32, *assignment.get(v).unwrap_or(&false));
    }
    for g in &ir.gates {
        let v = match g.kind {
            GateKind::Not => !vals[&g.left],
            GateKind::And => vals[&g.left] && vals[&g.right.unwrap()],
            GateKind::Or => vals[&g.left] || vals[&g.right.unwrap()],
        };
        vals.insert(g.gid, v);
    }
    vals[&ir.output_wire]
}

#[derive(Clone, Copy, Debug)]
enum WireStat {
    Const(u8),
    Alias(i32),
}

pub fn gate_elim_linear(ir: &BooleanCircuitIr, fixed: &HashMap<String, bool>) -> ElimResult {
    let n_vars = ir.variables.len() as i32;
    let mut stat: HashMap<i32, WireStat> = HashMap::new();
    stat.insert(-1, WireStat::Const(0));
    stat.insert(-2, WireStat::Const(1));
    for (i, v) in ir.variables.iter().enumerate() {
        if let Some(&b) = fixed.get(v) {
            stat.insert(i as i32, WireStat::Const(if b { 1 } else { 0 }));
        } else {
            stat.insert(i as i32, WireStat::Alias(i as i32));
        }
    }

    struct EmitCtx {
        n_vars: i32,
        emitted: Vec<Gate>,
        canon_to_wire: HashMap<(GateKind, i32, Option<i32>), i32>,
        wire_is_not_of: HashMap<i32, i32>,
        wire_gate_map: HashMap<i32, Gate>,
        steps: Vec<String>,
    }
    impl EmitCtx {
        fn emit(&mut self, kind: GateKind, mut left: i32, mut right: Option<i32>) -> i32 {
            if matches!(kind, GateKind::And | GateKind::Or) {
                if let Some(r) = right {
                    if left > r {
                        std::mem::swap(&mut left, &mut right.as_mut().unwrap());
                    }
                }
            }
            let key = (kind, left, right);
            if let Some(&existing) = self.canon_to_wire.get(&key) {
                self.steps.push(format!("no_alias: reused {:?}({},{:?})", kind, left, right));
                return existing;
            }
            let gid = self.n_vars + (self.emitted.len() as i32);
            let g = Gate { gid, kind, left, right };
            self.emitted.push(g.clone());
            self.canon_to_wire.insert(key, gid);
            self.wire_gate_map.insert(gid, g);
            if kind == GateKind::Not {
                self.wire_is_not_of.insert(gid, left);
            }
            gid
        }
        fn is_comp(&self, a: i32, b: i32) -> bool {
            self.wire_is_not_of.get(&a) == Some(&b) || self.wire_is_not_of.get(&b) == Some(&a)
        }
        fn absorbs(&self, kind: GateKind, a: i32, b: i32) -> Option<i32> {
            let opp = if kind == GateKind::And { GateKind::Or } else { GateKind::And };
            if let Some(gb) = self.wire_gate_map.get(&b) {
                if gb.kind == opp && (gb.left == a || gb.right == Some(a)) {
                    return Some(a);
                }
            }
            if let Some(ga) = self.wire_gate_map.get(&a) {
                if ga.kind == opp && (ga.left == b || ga.right == Some(b)) {
                    return Some(b);
                }
            }
            None
        }
    }

    let mut ctx = EmitCtx {
        n_vars,
        emitted: Vec::new(),
        canon_to_wire: HashMap::new(),
        wire_is_not_of: HashMap::new(),
        wire_gate_map: HashMap::new(),
        steps: Vec::new(),
    };
    let orig_count = ir.gates.len();

    for g in &ir.gates {
        let sl = stat[&g.left];
        if g.kind == GateKind::Not {
            match sl {
                WireStat::Const(c) => {
                    stat.insert(g.gid, WireStat::Const(1 - c));
                    ctx.steps.push(format!("elim_const: NOT({}) -> {}", c, 1 - c));
                }
                WireStat::Alias(w) => {
                    if let Some(&orig) = ctx.wire_is_not_of.get(&w) {
                        stat.insert(g.gid, WireStat::Alias(orig));
                        ctx.steps.push(format!("elim_double_not: ~~w{} -> w{}", orig, orig));
                    } else {
                        let nw = ctx.emit(GateKind::Not, w, None);
                        stat.insert(g.gid, WireStat::Alias(nw));
                    }
                }
            }
            continue;
        }
        let sr = stat[&g.right.unwrap()];

        match (g.kind, sl, sr) {
            (GateKind::And, WireStat::Const(0), _) | (GateKind::And, _, WireStat::Const(0)) => {
                stat.insert(g.gid, WireStat::Const(0));
                ctx.steps.push("elim_const: AND(..., 0) -> 0".to_string());
            }
            (GateKind::And, WireStat::Const(1), other) | (GateKind::And, other, WireStat::Const(1)) => {
                stat.insert(g.gid, other);
                ctx.steps.push("elim_const: AND(1, x) -> x".to_string());
            }
            (GateKind::And, WireStat::Alias(a), WireStat::Alias(b)) => {
                if a == b {
                    stat.insert(g.gid, WireStat::Alias(a));
                    ctx.steps.push("elim_idemp: AND(x, x) -> x".to_string());
                } else if ctx.is_comp(a, b) {
                    stat.insert(g.gid, WireStat::Const(0));
                    ctx.steps.push("elim_comp: AND(x, ~x) -> 0".to_string());
                } else if let Some(ab) = ctx.absorbs(GateKind::And, a, b) {
                    stat.insert(g.gid, WireStat::Alias(ab));
                    ctx.steps.push("no_tri: AND(a, OR(a, b)) -> a".to_string());
                } else {
                    let nw = ctx.emit(GateKind::And, a, Some(b));
                    stat.insert(g.gid, WireStat::Alias(nw));
                }
            }
            (GateKind::Or, WireStat::Const(1), _) | (GateKind::Or, _, WireStat::Const(1)) => {
                stat.insert(g.gid, WireStat::Const(1));
                ctx.steps.push("elim_const: OR(..., 1) -> 1".to_string());
            }
            (GateKind::Or, WireStat::Const(0), other) | (GateKind::Or, other, WireStat::Const(0)) => {
                stat.insert(g.gid, other);
                ctx.steps.push("elim_const: OR(0, x) -> x".to_string());
            }
            (GateKind::Or, WireStat::Alias(a), WireStat::Alias(b)) => {
                if a == b {
                    stat.insert(g.gid, WireStat::Alias(a));
                    ctx.steps.push("elim_idemp: OR(x, x) -> x".to_string());
                } else if ctx.is_comp(a, b) {
                    stat.insert(g.gid, WireStat::Const(1));
                    ctx.steps.push("elim_comp: OR(x, ~x) -> 1".to_string());
                } else if let Some(ab) = ctx.absorbs(GateKind::Or, a, b) {
                    stat.insert(g.gid, WireStat::Alias(ab));
                    ctx.steps.push("no_tri: OR(a, AND(a, b)) -> a".to_string());
                } else {
                    let nw = ctx.emit(GateKind::Or, a, Some(b));
                    stat.insert(g.gid, WireStat::Alias(nw));
                }
            }
            _ => {}
        }
    }

    let raw_out = match stat[&ir.output_wire] {
        WireStat::Const(c) => if c != 0 { -2 } else { -1 },
        WireStat::Alias(w) => w,
    };

    // Readers.Least.live pruning (reverse DFS from output)
    let mut live_wires: HashSet<i32> = HashSet::new();
    let mut stack = vec![raw_out];
    while let Some(w) = stack.pop() {
        if w < n_vars || !live_wires.insert(w) {
            continue;
        }
        let gg = &ctx.wire_gate_map[&w];
        stack.push(gg.left);
        if let Some(r) = gg.right {
            stack.push(r);
        }
    }

    let mut remap: HashMap<i32, i32> = HashMap::new();
    remap.insert(-1, -1);
    remap.insert(-2, -2);
    for i in 0..n_vars {
        remap.insert(i, i);
    }
    let mut pruned: Vec<Gate> = Vec::new();
    let mut dead_dropped = 0usize;
    for g in ctx.emitted {
        if !live_wires.contains(&g.gid) {
            dead_dropped += 1;
            continue;
        }
        let new_id = n_vars + (pruned.len() as i32);
        remap.insert(g.gid, new_id);
        pruned.push(Gate {
            gid: new_id,
            kind: g.kind,
            left: remap[&g.left],
            right: g.right.map(|r| remap[&r]),
        });
    }
    if dead_dropped > 0 {
        ctx.steps.push(format!("rdel_live: removed {} dead gate(s)", dead_dropped));
    }

    let final_ir = BooleanCircuitIr {
        variables: ir.variables.clone(),
        gates: pruned,
        output_wire: remap[&raw_out],
    };
    let invs = check_readers_least_invariants(&final_ir);
    let elim_count = orig_count.saturating_sub(final_ir.gates.len());
    ElimResult {
        circuit: final_ir,
        elim_count,
        steps: ctx.steps,
        invariants: invs,
    }
}

pub fn check_readers_least_invariants(ir: &BooleanCircuitIr) -> ReadersLeastInvariants {
    let n_vars = ir.variables.len() as i32;
    let gmap: HashMap<i32, &Gate> = ir.gates.iter().map(|g| (g.gid, g)).collect();
    let no_const = ir.gates.iter().all(|g| g.left >= 0 && g.right.map_or(true, |r| r >= 0));
    let mut seen: HashSet<(GateKind, i32, Option<i32>)> = HashSet::new();
    let mut no_alias = true;
    let mut no_tri = true;

    for g in &ir.gates {
        let key = match g.right {
            Some(r) => (g.kind, g.left.min(r), Some(g.left.max(r))),
            None => (g.kind, g.left, None),
        };
        if !seen.insert(key) || g.right == Some(g.left) {
            no_alias = false;
        }
        if matches!(g.kind, GateKind::And | GateKind::Or) {
            if let Some(r) = g.right {
                let opp = if g.kind == GateKind::And { GateKind::Or } else { GateKind::And };
                for (a, b) in [(g.left, r), (r, g.left)] {
                    if let Some(gb) = gmap.get(&b) {
                        if gb.kind == opp && (gb.left == a || gb.right == Some(a)) {
                            no_tri = false;
                        }
                    }
                }
            }
        }
    }

    let mut live_set: HashSet<i32> = HashSet::new();
    let mut st = vec![ir.output_wire];
    while let Some(w) = st.pop() {
        if w < n_vars || !live_set.insert(w) {
            continue;
        }
        let gg = gmap[&w];
        st.push(gg.left);
        if let Some(r) = gg.right {
            st.push(r);
        }
    }
    ReadersLeastInvariants {
        no_const,
        no_alias,
        live: live_set.len() == ir.gates.len(),
        no_tri,
    }
}

pub fn circuit_to_expr(ir: &BooleanCircuitIr) -> String {
    let n_vars = ir.variables.len() as i32;
    let gmap: HashMap<i32, &Gate> = ir.gates.iter().map(|g| (g.gid, g)).collect();
    fn fmt_w(w: i32, n_vars: i32, ir: &BooleanCircuitIr, gmap: &HashMap<i32, &Gate>) -> String {
        if w == -1 { return "FALSE".to_string(); }
        if w == -2 { return "TRUE".to_string(); }
        if w < n_vars { return ir.variables[w as usize].clone(); }
        let g = gmap[&w];
        match g.kind {
            GateKind::Not => {
                let sub = fmt_w(g.left, n_vars, ir, gmap);
                if sub.contains(' ') { format!("NOT ({})", sub) } else { format!("NOT {}", sub) }
            }
            GateKind::And => format!("({} AND {})", fmt_w(g.left, n_vars, ir, gmap), fmt_w(g.right.unwrap(), n_vars, ir, gmap)),
            GateKind::Or => format!("({} OR {})", fmt_w(g.left, n_vars, ir, gmap), fmt_w(g.right.unwrap(), n_vars, ir, gmap)),
        }
    }
    let mut s = fmt_w(ir.output_wire, n_vars, ir, &gmap);
    if s.starts_with('(') && s.ends_with(')') {
        let mut depth = 0i32;
        let mut balanced_outer = true;
        let last = s.len() - 1;
        for (i, ch) in s.char_indices() {
            if ch == '(' { depth += 1; } else if ch == ')' { depth -= 1; }
            if depth == 0 && i < last {
                balanced_outer = false;
                break;
            }
        }
        if balanced_outer {
            s = s[1..last].to_string();
        }
    }
    s
}

pub fn verify_equivalence(expr_a: &str, expr_b: &str, max_vars: usize) -> Result<EquivCertificate, String> {
    let ir_a = parse_boolean_expr(expr_a, 64)?;
    let ir_b = parse_boolean_expr(expr_b, 64)?;
    let mut vars: Vec<String> = ir_a.variables.clone();
    for v in &ir_b.variables {
        if !vars.contains(v) {
            vars.push(v.clone());
        }
    }
    vars.sort();
    if vars.len() > max_vars {
        return Err("too_many_vars_for_truth_table".to_string());
    }
    let n = vars.len();
    let total = 1usize << n;
    let mut asgn: HashMap<String, bool> = HashMap::with_capacity(n);
    for mask in 0..total {
        for (i, v) in vars.iter().enumerate() {
            asgn.insert(v.clone(), ((mask >> i) & 1) != 0);
        }
        if eval_circuit(&ir_a, &asgn) != eval_circuit(&ir_b, &asgn) {
            let cex = vars.iter().map(|v| (v.clone(), asgn[v])).collect();
            return Ok(EquivCertificate {
                equivalent: false,
                variables: vars,
                checked_assignments: mask + 1,
                counterexample: Some(cex),
                gates_a: ir_a.gates.len(),
                gates_b: ir_b.gates.len(),
            });
        }
    }
    Ok(EquivCertificate {
        equivalent: true,
        variables: vars,
        checked_assignments: total,
        counterexample: None,
        gates_a: ir_a.gates.len(),
        gates_b: ir_b.gates.len(),
    })
}

// ===========================================================================
// 4B. Deterministic AT-077 Evaluator (Arithmetic, Linear Eq, %, Units, Sqrt, Bool)
// ===========================================================================

#[derive(Clone, Debug)]
pub struct At077Verdict {
    pub kind: String,
    pub provenance: &'static str,
    pub numeric_result: Option<f64>,
    pub simplified: Option<String>,
    pub equivalent: Option<bool>,
    pub reply: String,
}

impl At077Verdict {
    pub fn to_json(&self) -> JsonValue {
        let mut entries = vec![
            ("kind", JsonValue::String(self.kind.clone())),
            ("provenance", JsonValue::String(self.provenance.to_string())),
            ("solver_verified", JsonValue::Bool(true)),
            ("reply", JsonValue::String(self.reply.clone())),
        ];
        if let Some(v) = self.numeric_result {
            entries.push(("result", JsonValue::Number(v)));
        }
        if let Some(s) = &self.simplified {
            entries.push(("simplified", JsonValue::String(s.clone())));
        }
        if let Some(eq) = self.equivalent {
            entries.push(("equivalent", JsonValue::Bool(eq)));
        }
        JsonValue::object(entries)
    }
}

fn fmt_num(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{:.6}", v);
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        trimmed.replace('.', ",")
    }
}

/// Safe recursive-descent arithmetic evaluator (ZERO eval, bounded nodes <= 48, |exp| <= 20).
pub fn eval_arith_expr(expr: &str) -> Result<f64, String> {
    let cleaned = expr
        .replace(',', ".")
        .replace('×', "*")
        .replace('÷', "/")
        .replace('−', "-");
    let bytes = cleaned.as_bytes();

    struct ArithParser<'a> {
        b: &'a [u8],
        pos: usize,
        nodes: usize,
    }
    impl<'a> ArithParser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.b.len() && self.b[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
        }
        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.b.get(self.pos).copied()
        }
        fn bump_node(&mut self) -> Result<(), String> {
            self.nodes += 1;
            if self.nodes > 48 {
                Err("expression_too_complex".to_string())
            } else {
                Ok(())
            }
        }
        fn parse_add(&mut self) -> Result<f64, String> {
            let mut v = self.parse_mul()?;
            loop {
                match self.peek() {
                    Some(b'+') => { self.pos += 1; self.bump_node()?; v += self.parse_mul()?; }
                    Some(b'-') => { self.pos += 1; self.bump_node()?; v -= self.parse_mul()?; }
                    _ => break,
                }
            }
            Ok(v)
        }
        fn parse_mul(&mut self) -> Result<f64, String> {
            let mut v = self.parse_pow()?;
            loop {
                match self.peek() {
                    Some(b'*') => {
                        if self.b.get(self.pos + 1) == Some(&b'*') { break; }
                        self.pos += 1; self.bump_node()?; v *= self.parse_pow()?;
                    }
                    Some(b'/') => {
                        self.pos += 1; self.bump_node()?;
                        let d = self.parse_pow()?;
                        if d == 0.0 { return Err("division_by_zero".to_string()); }
                        v /= d;
                    }
                    Some(b'%') => {
                        self.pos += 1; self.bump_node()?;
                        let d = self.parse_pow()?;
                        if d == 0.0 { return Err("mod_by_zero".to_string()); }
                        v %= d;
                    }
                    _ => break,
                }
            }
            Ok(v)
        }
        fn parse_pow(&mut self) -> Result<f64, String> {
            let base = self.parse_unary()?;
            self.skip_ws();
            if self.b[self.pos..].starts_with(b"**") {
                self.pos += 2;
                self.bump_node()?;
                let exp = self.parse_pow()?;
                if exp.abs() > 20.0 { return Err("exponent_too_large".to_string()); }
                Ok(base.powf(exp))
            } else if self.peek() == Some(b'^') {
                self.pos += 1;
                self.bump_node()?;
                let exp = self.parse_pow()?;
                if exp.abs() > 20.0 { return Err("exponent_too_large".to_string()); }
                Ok(base.powf(exp))
            } else {
                Ok(base)
            }
        }
        fn parse_unary(&mut self) -> Result<f64, String> {
            match self.peek() {
                Some(b'+') => { self.pos += 1; self.bump_node()?; self.parse_unary() }
                Some(b'-') => { self.pos += 1; self.bump_node()?; Ok(-self.parse_unary()?) }
                _ => self.parse_primary(),
            }
        }
        fn parse_primary(&mut self) -> Result<f64, String> {
            match self.peek() {
                Some(b'(') => {
                    self.pos += 1;
                    let v = self.parse_add()?;
                    if self.peek() != Some(b')') {
                        return Err("missing_close_paren".to_string());
                    }
                    self.pos += 1;
                    Ok(v)
                }
                Some(c) if c.is_ascii_digit() || c == b'.' => {
                    self.bump_node()?;
                    let start = self.pos;
                    while self.pos < self.b.len() && (self.b[self.pos].is_ascii_digit() || self.b[self.pos] == b'.') {
                        self.pos += 1;
                    }
                    let s = std::str::from_utf8(&self.b[start..self.pos]).map_err(|_| "bad_utf8".to_string())?;
                    s.parse::<f64>().map_err(|_| format!("bad_number_{}", s))
                }
                _ => Err(format!("unexpected_char_at_{}", self.pos)),
            }
        }
    }

    let mut p = ArithParser { b: bytes, pos: 0, nodes: 0 };
    let val = p.parse_add()?;
    p.skip_ws();
    if p.pos != bytes.len() || !val.is_finite() {
        return Err("trailing_or_nonfinite".to_string());
    }
    Ok(val)
}

fn expand_implicit_mul(expr: &str, var: char) -> String {
    let chars: Vec<char> = expr.chars().collect();
    let mut out = String::with_capacity(expr.len() * 2);
    for i in 0..chars.len() {
        let c = chars[i];
        out.push(c);
        if i + 1 < chars.len() {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if j < chars.len() {
                let nxt = chars[j];
                let need_mul = (c.is_ascii_digit() && (nxt == var || nxt == '('))
                    || (c == var && nxt == '(')
                    || (c == ')' && (nxt.is_ascii_digit() || nxt == var || nxt == '('));
                if need_mul {
                    out.push('*');
                }
            }
        }
    }
    out
}

fn solve_linear_side(expr: &str, var: char) -> Result<(f64, f64), String> {
    let expanded = expand_implicit_mul(expr, var);
    let eval_at = |v: f64| -> Result<f64, String> {
        let mut sub = String::with_capacity(expanded.len() + 16);
        for ch in expanded.chars() {
            if ch == var {
                sub.push_str(&format!("({})", v));
            } else {
                sub.push(ch);
            }
        }
        eval_arith_expr(&sub)
    };
    let y0 = eval_at(0.0)?;
    let y1 = eval_at(1.0)?;
    let y2 = eval_at(2.0)?;
    let coef = y1 - y0;
    if ((y2 - y1) - coef).abs() > 1e-6 {
        return Err("not_linear".to_string());
    }
    Ok((coef, y0))
}

fn try_linear_equation(text: &str) -> Option<At077Verdict> {
    let eq_idx = text.find('=')?;
    // Extract contiguous equation substring around '='
    let is_eq_char = |c: char| {
        c.is_ascii_alphanumeric() || "+-*/×÷−.,() \t".contains(c)
    };
    let left_raw = text[..eq_idx]
        .rsplit(|c: char| !is_eq_char(c))
        .next()
        .unwrap_or("")
        .trim();
    let right_raw = text[eq_idx + 1..]
        .split(|c: char| !is_eq_char(c))
        .next()
        .unwrap_or("")
        .trim();

    // Trim leading/trailing natural language words from left/right
    let strip_leading_words = |s: &str| -> String {
        let parts: Vec<&str> = s.split_whitespace().collect();
        let mut start = 0;
        for (i, w) in parts.iter().enumerate() {
            let is_math_tok = w.chars().any(|c| c.is_ascii_digit() || "+-*/()".contains(c))
                || (w.len() == 1 && w.chars().all(|c| c.is_ascii_alphabetic()));
            if is_math_tok {
                start = i;
                break;
            }
            start = i + 1;
        }
        parts[start..].join(" ")
    };
    let strip_trailing_words = |s: &str| -> String {
        let parts: Vec<&str> = s.split_whitespace().collect();
        let mut end = parts.len();
        for (i, w) in parts.iter().enumerate() {
            let is_math_tok = w.chars().any(|c| c.is_ascii_digit() || "+-*/()".contains(c))
                || (w.len() == 1 && w.chars().all(|c| c.is_ascii_alphabetic()));
            if !is_math_tok {
                end = i;
                break;
            }
        }
        parts[..end].join(" ")
    };

    let lhs = strip_leading_words(left_raw);
    let rhs = strip_trailing_words(right_raw);
    if lhs.is_empty() || rhs.is_empty() {
        return None;
    }
    let eq_clean = format!("{} = {}", lhs, rhs);
    let mut vars: Vec<char> = eq_clean
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    vars.sort_unstable();
    vars.dedup();
    if vars.len() != 1 {
        return None;
    }
    let var = vars[0];
    let (a1, b1) = solve_linear_side(&lhs.to_ascii_lowercase(), var).ok()?;
    let (a2, b2) = solve_linear_side(&rhs.to_ascii_lowercase(), var).ok()?;
    let coef = a1 - a2;
    let rhs_val = b2 - b1;
    if coef.abs() < 1e-12 {
        return None;
    }
    let sol = rhs_val / coef;
    let v_lhs = a1 * sol + b1;
    let v_rhs = a2 * sol + b2;
    if (v_lhs - v_rhs).abs() > 1e-6 {
        return None;
    }
    let sol_r = (sol * 1e9).round() / 1e9;
    let reply = format!(
        "Resolvendo `{}`: `{}{} = {}` → **{} = {}** (check LHS={}, RHS={}).",
        eq_clean, fmt_num(coef), var, fmt_num(rhs_val), var, fmt_num(sol), fmt_num(v_lhs), fmt_num(v_rhs)
    );
    Some(At077Verdict {
        kind: "linear_equation".to_string(),
        provenance: "CHECKED",
        numeric_result: Some(sol_r),
        simplified: None,
        equivalent: None,
        reply,
    })
}

fn try_percentage(text: &str) -> Option<At077Verdict> {
    let pct_pos = text.find('%')?;
    // Number immediately before '%'
    let before = text[..pct_pos].trim_end();
    let pct_str: String = before
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == ',')
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    let pct: f64 = pct_str.replace(',', ".").parse().ok()?;

    // Look for base number after "de/of/em/sobre/on" OR before pct (e.g., "R$ 200 teve 25% de desconto")
    let after = text[pct_pos + 1..].trim_start();
    let extract_first_num = |s: &str| -> Option<f64> {
        let mut num = String::new();
        let mut started = false;
        for ch in s.chars() {
            if ch.is_ascii_digit() || (started && (ch == '.' || ch == ',')) {
                started = true;
                num.push(ch);
            } else if started {
                break;
            }
        }
        if num.is_empty() { None } else { num.replace(',', ".").parse().ok() }
    };

    let low = text.to_ascii_lowercase();
    let base = extract_first_num(after).or_else(|| {
        let prefix = before.strip_suffix(&pct_str)?.trim_end();
        extract_first_num(prefix)
    })?;

    let val = base * pct / 100.0;
    if low.contains("desconto") || low.contains("discount") {
        let final_v = ((base - val) * 1e6).round() / 1e6;
        return Some(At077Verdict {
            kind: "percentage_discount".to_string(),
            provenance: "CHECKED",
            numeric_result: Some(final_v),
            simplified: None,
            equivalent: None,
            reply: format!("Desconto de {}% sobre {} = {} → valor final **{}**.", fmt_num(pct), fmt_num(base), fmt_num(val), fmt_num(final_v)),
        });
    }
    if low.contains("aumento") || low.contains("reajuste") || low.contains("acrescimo") || low.contains("acréscimo") || low.contains("increase") {
        let final_v = ((base + val) * 1e6).round() / 1e6;
        return Some(At077Verdict {
            kind: "percentage_increase".to_string(),
            provenance: "CHECKED",
            numeric_result: Some(final_v),
            simplified: None,
            equivalent: None,
            reply: format!("Acréscimo de {}% sobre {} = {} → valor final **{}**.", fmt_num(pct), fmt_num(base), fmt_num(val), fmt_num(final_v)),
        });
    }
    let val_r = (val * 1e6).round() / 1e6;
    Some(At077Verdict {
        kind: "percentage".to_string(),
        provenance: "CHECKED",
        numeric_result: Some(val_r),
        simplified: None,
        equivalent: None,
        reply: format!("`{}%` de `{}` = **{}**.", fmt_num(pct), fmt_num(base), fmt_num(val)),
    })
}

fn norm_unit(raw: &str) -> &'static str {
    let s = raw.trim().trim_end_matches(|c: char| "?!.,;".contains(c)).to_lowercase();
    let s = s.trim_start_matches('°');
    match s {
        "celsius" | "c" => "c",
        "kelvin" | "k" => "k",
        "fahrenheit" | "f" => "f",
        "quilogramas" | "quilograma" | "quilos" | "quilo" | "kg" => "kg",
        "gramas" | "grama" | "g" => "g",
        "quilômetros" | "quilometros" | "quilômetro" | "quilometro" | "km" => "km",
        "metros" | "metro" | "m" => "m",
        "centímetros" | "centimetros" | "centímetro" | "centimetro" | "cm" => "cm",
        "milímetros" | "milimetros" | "milímetro" | "milimetro" | "mm" => "mm",
        "litros" | "litro" | "l" => "l",
        "m³" | "m3" => "m3",
        "km/h" => "km/h",
        "m/s" => "m/s",
        _ => "",
    }
}

fn try_unit_conversion(text: &str) -> Option<At077Verdict> {
    let low = text.to_lowercase();
    if !(low.contains("convert") || low.contains("converta") || low.contains("converter")) {
        return None;
    }
    let toks: Vec<&str> = low.split_whitespace().collect();
    // Find number token, then unit1, then "para"/"em"/"to"/"into", then unit2
    let mut num_idx = None;
    let mut val = 0.0f64;
    for (i, &t) in toks.iter().enumerate() {
        let cleaned = t.trim_end_matches(|c: char| !c.is_ascii_digit() && c != '.' && c != ',');
        if !cleaned.is_empty() {
            if let Ok(v) = cleaned.replace(',', ".").parse::<f64>() {
                num_idx = Some(i);
                val = v;
                break;
            }
        }
    }
    let ni = num_idx?;
    let sep_idx = toks[ni..].iter().position(|&t| matches!(t, "para" | "em" | "to" | "into"))? + ni;
    // Unit 1 can be attached to number token (e.g., "100km/h" or "25°c") or next token(s)
    let attached = toks[ni].trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ',');
    let u1_raw = if !attached.is_empty() {
        attached
    } else if ni + 1 < sep_idx {
        // skip optional "graus"
        if toks[ni + 1].starts_with("grau") && ni + 2 < sep_idx { toks[ni + 2] } else { toks[ni + 1] }
    } else {
        return None;
    };
    let u2_raw = if sep_idx + 1 < toks.len() {
        if toks[sep_idx + 1].starts_with("grau") && sep_idx + 2 < toks.len() {
            toks[sep_idx + 2]
        } else {
            toks[sep_idx + 1]
        }
    } else {
        return None;
    };

    let u1 = norm_unit(u1_raw);
    let u2 = norm_unit(u2_raw);
    let out_val = match (u1, u2) {
        ("km/h", "m/s") => val / 3.6,
        ("m/s", "km/h") => val * 3.6,
        ("c", "k") => val + 273.15,
        ("k", "c") => val - 273.15,
        ("c", "f") => val * 9.0 / 5.0 + 32.0,
        ("f", "c") => (val - 32.0) * 5.0 / 9.0,
        ("kg", "g") | ("km", "m") | ("m", "mm") | ("m3", "l") => val * 1000.0,
        ("g", "kg") | ("m", "km") | ("mm", "m") | ("l", "m3") => val / 1000.0,
        ("m", "cm") => val * 100.0,
        ("cm", "m") => val / 100.0,
        ("cm", "mm") => val * 10.0,
        ("mm", "cm") => val / 10.0,
        _ => return None,
    };
    let r = (out_val * 1e6).round() / 1e6;
    Some(At077Verdict {
        kind: "unit_conversion".to_string(),
        provenance: "CHECKED",
        numeric_result: Some(r),
        simplified: None,
        equivalent: None,
        reply: format!("{} {} = **{} {}**.", fmt_num(val), u1, fmt_num(out_val), u2),
    })
}

fn try_sqrt(text: &str) -> Option<At077Verdict> {
    if text.len() > 140 { return None; }
    let low = text.to_lowercase();
    let tail = if let Some(p) = low.find("raiz quadrada de") {
        &low[p + "raiz quadrada de".len()..]
    } else if let Some(p) = low.find("square root of") {
        &low[p + "square root of".len()..]
    } else if let Some(p) = low.find("sqrt(") {
        &low[p + "sqrt(".len()..]
    } else {
        return None;
    };
    let num: String = tail
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == ',')
        .collect();
    let val: f64 = num.replace(',', ".").parse().ok()?;
    if val < 0.0 { return None; }
    let res = val.sqrt();
    let r = (res * 1e9).round() / 1e9;
    Some(At077Verdict {
        kind: "sqrt".to_string(),
        provenance: "CHECKED",
        numeric_result: Some(r),
        simplified: None,
        equivalent: None,
        reply: format!("`√{}` = **{}**.", fmt_num(val), fmt_num(res)),
    })
}

fn try_arithmetic(text: &str) -> Option<At077Verdict> {
    if text.len() > 140 || text.contains('=') {
        return None;
    }
    // Extract longest arithmetic substring containing at least one binary operator
    let mut best = String::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_digit() || "+-*/×÷−().,^% ".contains(ch) {
            cur.push(ch);
        } else {
            if cur.trim().len() > best.len() {
                best = cur.trim().to_string();
            }
            cur.clear();
        }
    }
    if cur.trim().len() > best.len() {
        best = cur.trim().to_string();
    }
    let expr = best.trim_matches(|c: char| "., ".contains(c));
    if expr.is_empty() || !expr.chars().any(|c| "+-*/×÷−^%".contains(c)) {
        return None;
    }
    let val = eval_arith_expr(expr).ok()?;
    let r = (val * 1e9).round() / 1e9;
    Some(At077Verdict {
        kind: "arithmetic".to_string(),
        provenance: "CHECKED",
        numeric_result: Some(r),
        simplified: None,
        equivalent: None,
        reply: format!("`{}` = **{}**.", expr, fmt_num(val)),
    })
}

fn try_boolean_query(text: &str) -> Option<At077Verdict> {
    let low = text.to_lowercase();
    let has_intent = low.contains("boolean")
        || low.contains("gate_elim")
        || low.contains("tabela-verdade")
        || low.contains("tabela verdade")
        || low.contains("truth table")
        || low.contains("equival")
        || low.contains("simplif");
    let has_ops = text.contains("AND")
        || text.contains("OR")
        || text.contains("NOT")
        || text.contains("XOR")
        || text.contains('&')
        || text.contains('|')
        || text.contains('~')
        || text.contains('¬')
        || text.contains('∧')
        || text.contains('∨');
    if !has_intent && !has_ops {
        return None;
    }

    // Extract backtick expressions if present
    let mut bt: Vec<&str> = Vec::new();
    let mut rest = text;
    while let Some(s) = rest.find('`') {
        rest = &rest[s + 1..];
        if let Some(e) = rest.find('`') {
            bt.push(rest[..e].trim());
            rest = &rest[e + 1..];
        } else {
            break;
        }
    }

    if bt.len() == 2 && (low.contains("equival") || low.contains("igual") || low.contains("vs")) {
        let cert = verify_equivalence(bt[0], bt[1], 10).ok()?;
        let el_a = gate_elim_linear(&parse_boolean_expr(bt[0], 64).ok()?, &HashMap::new());
        let el_b = gate_elim_linear(&parse_boolean_expr(bt[1], 64).ok()?, &HashMap::new());
        let reply = if cert.equivalent {
            format!(
                "Equivalência provada (`2^{} = {}` atribuições, 0 contraexemplos): A -> `{}` ({} portas), B -> `{}` ({} portas).",
                cert.variables.len(),
                cert.checked_assignments,
                circuit_to_expr(&el_a.circuit),
                el_a.circuit.gates.len(),
                circuit_to_expr(&el_b.circuit),
                el_b.circuit.gates.len()
            )
        } else {
            format!("NÃO são equivalentes; contraexemplo: {:?}.", cert.counterexample)
        };
        return Some(At077Verdict {
            kind: "boolean_equivalence".to_string(),
            provenance: "CHECKED",
            numeric_result: None,
            simplified: Some(circuit_to_expr(&el_a.circuit)),
            equivalent: Some(cert.equivalent),
            reply,
        });
    }

    let expr = if bt.len() == 1 {
        bt[0]
    } else if let Some(colon) = text.find(':') {
        text[colon + 1..].trim().trim_end_matches(|c: char| ".?".contains(c))
    } else {
        text.trim()
    };

    let ir = parse_boolean_expr(expr, 64).ok()?;
    let elim = gate_elim_linear(&ir, &HashMap::new());
    let simp = circuit_to_expr(&elim.circuit);
    if ir.variables.len() <= 10 {
        let cert = verify_equivalence(expr, &simp, 10).ok()?;
        if !cert.equivalent {
            return None;
        }
    }
    let reply = format!(
        "Simplificação `gate_elim` + `Readers.Least`: `{}` ({} -> {} portas, elim_count={}, invariants={:?}).",
        simp,
        ir.gates.len(),
        elim.circuit.gates.len(),
        elim.elim_count,
        elim.invariants
    );
    Some(At077Verdict {
        kind: "boolean_simplify".to_string(),
        provenance: "CHECKED",
        numeric_result: None,
        simplified: Some(simp),
        equivalent: Some(true),
        reply,
    })
}

/// Unified deterministic AT-077 dispatcher (Boolean note-1, Linear Eq, %, Units, Sqrt, Arithmetic).
pub fn try_verify_and_solve(query: &str) -> Option<At077Verdict> {
    let txt = query.trim();
    if txt.is_empty() {
        return None;
    }
    try_boolean_query(txt)
        .or_else(|| try_linear_equation(txt))
        .or_else(|| try_percentage(txt))
        .or_else(|| try_unit_conversion(txt))
        .or_else(|| try_sqrt(txt))
        .or_else(|| try_arithmetic(txt))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captrace_gate_cases_and_50k_integrity() {
        // Case 1: Clean multicast + initial state
        let mut init = HashMap::new();
        init.insert(100i64, 1111u64);
        let v_ok = captrace_verify(&CapTraceInput {
            agent_id: &[1, 1, 2, 2],
            timestamp: &[10, 20, 25, 30],
            addr: &[100, 200, 100, 200],
            is_read: &[true, false, true, true],
            val: &[1111, 2222, 1111, 2222],
            cap_req: &[CAP_READ_RUNTIME, CAP_WRITE_RUNTIME, CAP_READ_RUNTIME, CAP_READ_RUNTIME],
            cap_allow: &[
                CAP_READ_RUNTIME | CAP_WRITE_RUNTIME,
                CAP_READ_RUNTIME | CAP_WRITE_RUNTIME,
                CAP_READ_RUNTIME,
                CAP_READ_RUNTIME,
            ],
            msg_keys: &[7, 7, 7, 7],
            msg_is_recv: &[false, true, true, true],
            msg_hash: &[999, 999, 999, 999],
            initial_state_hashes: Some(&init),
            msg_mode: MsgMode::Multicast,
            msg_peer_id: Some(&[0, 10, 11, 12]),
        });
        assert!(v_ok.ok, "clean trace failed: {:?}", v_ok);

        // Case 2: Capability escalation after attenuation
        let v_esc = captrace_verify(&CapTraceInput {
            agent_id: &[1, 1, 1],
            timestamp: &[1, 2, 3],
            addr: &[1, 1, 1],
            is_read: &[false, true, false],
            val: &[11, 11, 22],
            cap_req: &[CAP_WRITE_RUNTIME, CAP_READ_RUNTIME, CAP_WRITE_RUNTIME],
            cap_allow: &[CAP_READ_RUNTIME | CAP_WRITE_RUNTIME, CAP_READ_RUNTIME, CAP_READ_RUNTIME | CAP_WRITE_RUNTIME],
            msg_keys: &[],
            msg_is_recv: &[],
            msg_hash: &[],
            initial_state_hashes: None,
            msg_mode: MsgMode::Unicast,
            msg_peer_id: None,
        });
        assert!(!v_esc.ok);

        // Case 3: Stale read
        let v_mem = captrace_verify(&CapTraceInput {
            agent_id: &[1, 2],
            timestamp: &[10, 20],
            addr: &[50, 50],
            is_read: &[false, true],
            val: &[2222, 1111],
            cap_req: &[CAP_WRITE_RUNTIME, CAP_READ_RUNTIME],
            cap_allow: &[CAP_WRITE_RUNTIME, CAP_READ_RUNTIME],
            msg_keys: &[],
            msg_is_recv: &[],
            msg_hash: &[],
            initial_state_hashes: None,
            msg_mode: MsgMode::Unicast,
            msg_peer_id: None,
        });
        assert!(!v_mem.ok);

        // Case 4: Multicast tamper
        let v_msg = captrace_verify(&CapTraceInput {
            agent_id: &[],
            timestamp: &[],
            addr: &[],
            is_read: &[],
            val: &[],
            cap_req: &[],
            cap_allow: &[],
            msg_keys: &[9, 9, 9],
            msg_is_recv: &[false, true, true],
            msg_hash: &[777, 777, 776],
            initial_state_hashes: None,
            msg_mode: MsgMode::Multicast,
            msg_peer_id: None,
        });
        assert!(!v_msg.ok);

        // Case 5: N=50,000 events + 10,000 unicast messages
        let n = 50_000usize;
        let mut st = 2026u64;
        let mut rng = || -> u64 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            st >> 16
        };
        let mut agent_id = Vec::with_capacity(n);
        let mut ts = Vec::with_capacity(n);
        let mut addr = Vec::with_capacity(n);
        let mut is_read = Vec::with_capacity(n);
        let mut val = Vec::with_capacity(n);
        let mut cap_req = Vec::with_capacity(n);
        let mut cap_allow = Vec::with_capacity(n);
        let mut last_v: HashMap<i64, u64> = HashMap::new();
        for i in 0..n {
            agent_id.push((rng() % 32) as i64);
            ts.push(i as i64);
            let a = (rng() % 500) as i64;
            addr.push(a);
            if let Some(&lv) = last_v.get(&a) {
                if i % 2 == 1 {
                    is_read.push(true);
                    val.push(lv);
                    cap_req.push(CAP_READ_RUNTIME);
                    cap_allow.push(CAP_READ_RUNTIME | CAP_WRITE_RUNTIME);
                    continue;
                }
            }
            let v = (i as u64) * 31 + 7;
            is_read.push(false);
            val.push(v);
            last_v.insert(a, v);
            cap_req.push(CAP_WRITE_RUNTIME);
            cap_allow.push(CAP_READ_RUNTIME | CAP_WRITE_RUNTIME);
        }
        let n_pairs = 5_000usize;
        let mut mk = Vec::with_capacity(n_pairs * 2);
        let mut mr = Vec::with_capacity(n_pairs * 2);
        let mut mh = Vec::with_capacity(n_pairs * 2);
        for p in 0..n_pairs {
            let h = (p as u64) * 997 + 13;
            mk.push(p as i64); mr.push(false); mh.push(h);
            mk.push(p as i64); mr.push(true);  mh.push(h);
        }
        let v50k = captrace_verify(&CapTraceInput {
            agent_id: &agent_id,
            timestamp: &ts,
            addr: &addr,
            is_read: &is_read,
            val: &val,
            cap_req: &cap_req,
            cap_allow: &cap_allow,
            msg_keys: &mk,
            msg_is_recv: &mr,
            msg_hash: &mh,
            initial_state_hashes: None,
            msg_mode: MsgMode::Unicast,
            msg_peer_id: None,
        });
        assert!(v50k.ok && v50k.events_checked == 50_000 && v50k.messages_checked == 10_000);
    }

    #[test]
    fn bqsm_exact_zero_diff_parity() {
        let n_slots = 512;
        let dim = 32;
        let table: Vec<f32> = (0..n_slots * dim).map(|i| (i as f32) * 0.01 - 1.0).collect();
        let active: Vec<bool> = (0..n_slots).map(|i| i % 7 != 0).collect();
        let queries: Vec<usize> = (0..1024).map(|i| (i * i + 3 * i) % 128).collect();

        let (out_bq, stats) = bqsm_unique_lookup(&table, dim, &queries, Some(&active));
        let mut naive = vec![0.0f32; queries.len() * dim];
        for (q, &sid) in queries.iter().enumerate() {
            if active[sid] {
                naive[q * dim..(q + 1) * dim].copy_from_slice(&table[sid * dim..(sid + 1) * dim]);
            }
        }
        assert_eq!(out_bq, naive, "BQSM must match naive bit-for-bit!");
        assert!(stats.hbm_reads_saved_pct > 50.0);

        let (out_pg, pstats) = bqsm_ordered_page_lookup(&table, dim, 16, &queries);
        for (q, &sid) in queries.iter().enumerate() {
            assert_eq!(&out_pg[q * dim..(q + 1) * dim], &table[sid * dim..(sid + 1) * dim]);
        }
        assert!(pstats.page_transitions_saved_pct > 50.0);
    }

    #[test]
    fn walsh_cslr_fwht_involution_and_fused_parity() {
        let mut x = vec![1.0f32, -2.5, 3.0, 0.5, -1.0, 4.0, 2.25, -0.75];
        let orig = x.clone();
        fwht_inplace(&mut x);
        fwht_inplace(&mut x);
        let max_d = x.iter().zip(orig.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_d < 1e-5, "FWHT involution failed: {}", max_d);

        let d = 256;
        let mut layer = WalshCslrLayer::new_deterministic(d, d, 32, 16, 2026);
        let mut calib = vec![0.25f32; 32 * d];
        for s in 0..32 {
            for j in 0..8 {
                calib[s * d + j] = 10.0;
            }
        }
        let cal = layer.calibrate_walsh_mixer(&calib, 32, 32, 2026);
        assert!(cal.variance_reduction_pct > 50.0, "variance reduction too low: {:?}", cal);

        let batch = 8;
        let inp: Vec<f32> = (0..batch * d).map(|i| ((i as f32) * 0.13).sin()).collect();
        let y_unfused = layer.forward_unfused(&inp, batch, 2);
        layer.enable_fused_inference();
        let mut inp_perm = vec![0.0f32; batch * d];
        for b in 0..batch {
            for j in 0..d {
                inp_perm[b * d + j] = inp[b * d + layer.perm[j]];
            }
        }
        let y_fused = layer.forward_fused(&inp_perm, batch, 2);
        let mut max_fused_diff = 0.0f32;
        for b in 0..batch {
            for j in 0..d {
                let diff = (y_fused[b * d + j] - y_unfused[b * d + layer.perm[j]]).abs();
                if diff > max_fused_diff {
                    max_fused_diff = diff;
                }
            }
        }
        assert!(max_fused_diff < 1e-4, "Walsh fused vs unfused mismatch: {}", max_fused_diff);
    }

    #[test]
    fn boolean_note1_and_at077_verifiers() {
        // De Morgan equivalence
        let cert = verify_equivalence("NOT (a AND b)", "(NOT a) OR (NOT b)", 10).unwrap();
        assert!(cert.equivalent && cert.checked_assignments == 4);

        // Readers.Least triangular absorption a & (a | b) -> a
        let ir = parse_boolean_expr("a AND (a OR b)", 64).unwrap();
        let el = gate_elim_linear(&ir, &HashMap::new());
        assert_eq!(circuit_to_expr(&el.circuit), "a");
        assert_eq!(el.circuit.gates.len(), 0);
        assert_eq!(el.invariants, ReadersLeastInvariants { no_const: true, no_alias: true, live: true, no_tri: true });

        // AT-077 Linear equation
        let lin = try_verify_and_solve("Resolva 3x + 7 = 22").unwrap();
        assert_eq!(lin.kind, "linear_equation");
        assert!((lin.numeric_result.unwrap() - 5.0).abs() < 1e-6);

        // AT-077 Percentage discount
        let pct = try_verify_and_solve("desconto de 15% em R$ 320").unwrap();
        assert_eq!(pct.kind, "percentage_discount");
        assert!((pct.numeric_result.unwrap() - 272.0).abs() < 1e-6);

        // AT-077 Unit conversion
        let unit = try_verify_and_solve("Converter 108 km/h para m/s").unwrap();
        assert_eq!(unit.kind, "unit_conversion");
        assert!((unit.numeric_result.unwrap() - 30.0).abs() < 1e-6);

        // AT-077 Arithmetic
        let ar = try_verify_and_solve("Quanto é (125 * 4) + 80?").unwrap();
        assert_eq!(ar.kind, "arithmetic");
        assert!((ar.numeric_result.unwrap() - 580.0).abs() < 1e-6);

        // AT-077 Sqrt
        let sq = try_verify_and_solve("raiz quadrada de 144").unwrap();
        assert_eq!(sq.kind, "sqrt");
        assert!((sq.numeric_result.unwrap() - 12.0).abs() < 1e-6);
    }
}
