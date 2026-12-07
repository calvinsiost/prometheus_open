//! Comprehensive CPU (<= 2 threads) P1 (AVX2+FMA Q4_0 + a10-Fast f1b) & P3 (VCM-M0 1.305B BITCOS) benchmark suite.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use crate::bitcos_vcm::run_vcm_probe;
use crate::json::JsonValue;
use crate::model_a10::{A10Config, A10KvCache, A10Model};
use crate::quant_q4::{
    has_avx2_fma, matvec_f32, matvec_q4, matvec_q4_q8, matvec_q4_q8_scalar, matvec_q4_scalar,
    safe_threads, Q4Matrix,
};
use crate::verifiers::{
    bqsm_ordered_page_lookup, bqsm_unique_lookup, captrace_verify, segmented_prefix_bitand_u64,
    try_verify_and_solve, CapTraceInput, MsgMode, WalshCslrLayer, CAP_READ_RUNTIME,
    CAP_WRITE_RUNTIME,
};

fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10f64.powi(decimals);
    (v * f).round() / f
}

pub fn run_full_benchmark(
    binary_size_mb: f64,
    cold_start_ms: f64,
    real_ecbtq4_path: Option<&Path>,
    parity_fixture_path: Option<&Path>,
) -> JsonValue {
    run_full_benchmark_p1_p3(
        binary_size_mb,
        cold_start_ms,
        None,
        real_ecbtq4_path,
        parity_fixture_path,
        None,
        None,
    )
}

pub fn run_full_benchmark_p1_p3(
    binary_size_mb: f64,
    cold_start_ms: f64,
    exe_sha256: Option<&str>,
    real_ecbtq4_path: Option<&Path>,
    parity_fixture_path: Option<&Path>,
    vcm_bitcos_bin: Option<&Path>,
    vcm_bitcos_manifest: Option<&Path>,
) -> JsonValue {
    let n_threads = safe_threads(2);
    let avx2_active = has_avx2_fma();
    let t_total = Instant::now();

    // -----------------------------------------------------------------------
    // 1. CapTrace-Verify N=50,000 events + 10,000 unicast messages
    // -----------------------------------------------------------------------
    let n_ev = 50_000usize;
    let mut st = 2026u64;
    let mut rng = || -> u64 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        st >> 16
    };
    let mut agent_id = Vec::with_capacity(n_ev);
    let mut ts = Vec::with_capacity(n_ev);
    let mut addr = Vec::with_capacity(n_ev);
    let mut is_read = Vec::with_capacity(n_ev);
    let mut val = Vec::with_capacity(n_ev);
    let mut cap_req = Vec::with_capacity(n_ev);
    let mut cap_allow = Vec::with_capacity(n_ev);
    let mut last_v: HashMap<i64, u64> = HashMap::new();
    for i in 0..n_ev {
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
    for i in (1..mk.len()).rev() {
        let j = (rng() as usize) % (i + 1);
        mk.swap(i, j);
        mr.swap(i, j);
        mh.swap(i, j);
    }

    let mut ag_sorted = agent_id.clone();
    ag_sorted.sort_unstable();
    let allow_rand: Vec<u64> = (0..n_ev).map(|_| (rng() % 255 + 1) | CAP_READ_RUNTIME).collect();
    let _ = segmented_prefix_bitand_u64(&ag_sorted, &allow_rand);
    let t_pfx = Instant::now();
    for _ in 0..20 {
        let _ = std::hint::black_box(segmented_prefix_bitand_u64(&ag_sorted, &allow_rand));
    }
    let prefix_bitand_ms = t_pfx.elapsed().as_secs_f64() * 1000.0 / 20.0;

    let ct_input = CapTraceInput {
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
    };
    let warmup_v = captrace_verify(&ct_input);
    let mut ct_times = Vec::with_capacity(10);
    for _ in 0..10 {
        let v = captrace_verify(&ct_input);
        assert!(v.ok);
        ct_times.push(v.elapsed_ms);
    }
    ct_times.sort_by(|a, b| a.total_cmp(b));
    let captrace_50k_median_ms = ct_times[ct_times.len() / 2];
    let python_captrace_ms = 12.474f64;

    // -----------------------------------------------------------------------
    // 2. BQSM (8,192 Zipf lookups + 1,024 ordered page queries)
    // -----------------------------------------------------------------------
    let bq_table: Vec<f32> = (0..4096 * 128).map(|i| ((i % 97) as f32) * 0.01).collect();
    let mut zipf_ids = Vec::with_capacity(8192);
    for _ in 0..8192 {
        let u = ((rng() % 10000) as f64 + 1.0) / 10001.0;
        let idx = ((u.powf(-1.0 / 1.3) - 1.0) as usize) % 4096;
        zipf_ids.push(idx);
    }
    let (_, bq_stats) = bqsm_unique_lookup(&bq_table, 128, &zipf_ids, None);
    let t_bq = Instant::now();
    for _ in 0..20 {
        let _ = std::hint::black_box(bqsm_unique_lookup(&bq_table, 128, &zipf_ids, None));
    }
    let bqsm_8192_ms = t_bq.elapsed().as_secs_f64() * 1000.0 / 20.0;

    let q_page: Vec<usize> = zipf_ids.iter().take(1024).map(|&x| x % 2048).collect();
    let (_, pg_stats) = bqsm_ordered_page_lookup(&bq_table[..2048 * 64], 64, 64, &q_page);
    let t_pg = Instant::now();
    for _ in 0..50 {
        let _ = std::hint::black_box(bqsm_ordered_page_lookup(&bq_table[..2048 * 64], 64, 64, &q_page));
    }
    let bqsm_page_1024_ms = t_pg.elapsed().as_secs_f64() * 1000.0 / 50.0;

    // -----------------------------------------------------------------------
    // 3. Walsh-CSLR (1024x1024, 1024x2816, 2048x2048, batch=32, 2t AVX2+FMA)
    // -----------------------------------------------------------------------
    let walsh_cfgs: [(&str, usize, usize, usize, usize, f64); 3] = [
        ("d1024_small_sq", 1024, 1024, 64, 32, 0.243),
        ("d1024_to_2816_ffn", 1024, 2816, 64, 32, 0.444),
        ("d2048_m0_sq", 2048, 2048, 64, 32, 0.959),
    ];
    let mut walsh_rows = Vec::new();
    for &(name, d_in, d_out, blk, r, py_fused_ms) in &walsh_cfgs {
        let mut layer = WalshCslrLayer::new_deterministic(d_in, d_out, blk, r, 2026);
        let mut calib = vec![0.5f32; 32 * d_in];
        for s in 0..32 {
            for j in 0..16 {
                calib[s * d_in + j] = 7.5;
            }
        }
        let cal = layer.calibrate_walsh_mixer(&calib, 32, 16, 2026);
        layer.enable_fused_inference();

        let batch = 32;
        let x: Vec<f32> = (0..batch * d_in).map(|i| ((i % 251) as f32) * 0.01 - 1.0).collect();
        let mut x_perm = vec![0.0f32; batch * d_in];
        for b in 0..batch {
            for j in 0..d_in {
                x_perm[b * d_in + j] = x[b * d_in + layer.perm[j]];
            }
        }
        let y_unf = layer.forward_unfused(&x, batch, n_threads);
        let y_fus = layer.forward_fused(&x_perm, batch, n_threads);
        let mut max_d = 0.0f32;
        for b in 0..batch {
            for j in 0..d_out {
                let exp = if d_in == d_out { y_unf[b * d_out + layer.perm[j]] } else { y_unf[b * d_out + j] };
                let df = (y_fus[b * d_out + j] - exp).abs();
                if df > max_d { max_d = df; }
            }
        }

        let w_dense: Vec<f32> = (0..d_out * d_in).map(|i| ((i % 89) as f32) * 0.001).collect();
        let mut y_dense_row = vec![0.0f32; d_out];
        let iters = if d_in >= 2048 { 8 } else { 15 };
        let t_d = Instant::now();
        for _ in 0..iters {
            for b in 0..batch {
                matvec_f32(&w_dense, d_out, d_in, &x[b * d_in..(b + 1) * d_in], &mut y_dense_row, n_threads);
            }
        }
        let dense_ms = t_d.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let t_u = Instant::now();
        for _ in 0..iters {
            let _ = std::hint::black_box(layer.forward_unfused(&x, batch, n_threads));
        }
        let unfused_ms = t_u.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let t_f = Instant::now();
        for _ in 0..iters {
            let _ = std::hint::black_box(layer.forward_fused(&x_perm, batch, n_threads));
        }
        let fused_ms = t_f.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        walsh_rows.push(JsonValue::object(vec![
            ("config", JsonValue::String(name.to_string())),
            ("shape", JsonValue::String(format!("{}x{}", d_in, d_out))),
            ("compression_x", JsonValue::Number(layer.compression_ratio())),
            ("outlier_var_reduction_pct", JsonValue::Number(cal.variance_reduction_pct)),
            ("fused_max_abs_diff", JsonValue::Number(round_n(max_d as f64, 7))),
            ("rust_dense_ms", JsonValue::Number(round_n(dense_ms, 3))),
            ("rust_unfused_ms", JsonValue::Number(round_n(unfused_ms, 3))),
            ("rust_fused_ms", JsonValue::Number(round_n(fused_ms, 3))),
            ("rust_speedup_fused_vs_dense_x", JsonValue::Number(round_n(dense_ms / fused_ms.max(1e-6), 2))),
            ("python_torch_fused_ms", JsonValue::Number(py_fused_ms)),
        ]));
    }

    // -----------------------------------------------------------------------
    // 4. Deterministic AT-077 + Boolean note-1 throughput
    // -----------------------------------------------------------------------
    let queries = [
        "Resolva 3x + 7 = 22",
        "desconto de 15% em R$ 320",
        "Converter 108 km/h para m/s",
        "Quanto é (125 * 4) + 80?",
        "Simplifique a expressão booleana: `a AND (a OR b)`",
        "Verifique se `NOT (a AND b)` é equivalente a `(NOT a) OR (NOT b)`",
    ];
    let t_v = Instant::now();
    let v_iters = 500;
    for _ in 0..v_iters {
        for q in &queries {
            let r = try_verify_and_solve(q).unwrap();
            std::hint::black_box(r);
        }
    }
    let at077_us_per_query = (t_v.elapsed().as_secs_f64() * 1e6) / ((v_iters * queries.len()) as f64);

    // -----------------------------------------------------------------------
    // 5. Q4_0 AVX2+FMA vs Scalar MatVec micro-benchmark (2816x1024 FFN)
    // -----------------------------------------------------------------------
    let mv_rows = 2816usize;
    let mv_cols = 1024usize;
    let mv_w: Vec<f32> = (0..mv_rows * mv_cols).map(|i| (((i * 17) % 257) as f32 - 128.0) * 0.002).collect();
    let mv_q4 = Q4Matrix::quantize_row_major(&mv_w, mv_rows, mv_cols);
    let mv_x: Vec<f32> = (0..mv_cols).map(|i| ((i as f32) * 0.03).sin()).collect();
    let mut out_f32 = vec![0.0f32; mv_rows];
    let mut out_q4_scal = vec![0.0f32; mv_rows];
    let mut out_q4_avx2 = vec![0.0f32; mv_rows];
    let mut out_q8_scal = vec![0.0f32; mv_rows];
    let mut out_q8_avx2 = vec![0.0f32; mv_rows];

    matvec_f32(&mv_w, mv_rows, mv_cols, &mv_x, &mut out_f32, n_threads);
    let t_mf = Instant::now();
    for _ in 0..50 {
        matvec_f32(&mv_w, mv_rows, mv_cols, &mv_x, &mut out_f32, n_threads);
    }
    let mv_f32_ms = t_mf.elapsed().as_secs_f64() * 1000.0 / 50.0;

    matvec_q4_scalar(&mv_q4, &mv_x, &mut out_q4_scal, n_threads);
    let t_mqs = Instant::now();
    for _ in 0..50 {
        matvec_q4_scalar(&mv_q4, &mv_x, &mut out_q4_scal, n_threads);
    }
    let mv_q4_scal_ms = t_mqs.elapsed().as_secs_f64() * 1000.0 / 50.0;

    matvec_q4(&mv_q4, &mv_x, &mut out_q4_avx2, n_threads);
    let t_mqa = Instant::now();
    for _ in 0..50 {
        matvec_q4(&mv_q4, &mv_x, &mut out_q4_avx2, n_threads);
    }
    let mv_q4_avx2_ms = t_mqa.elapsed().as_secs_f64() * 1000.0 / 50.0;

    matvec_q4_q8_scalar(&mv_q4, &mv_x, &mut out_q8_scal, n_threads);
    let t_mq8s = Instant::now();
    for _ in 0..50 {
        matvec_q4_q8_scalar(&mv_q4, &mv_x, &mut out_q8_scal, n_threads);
    }
    let mv_q4_q8_scal_ms = t_mq8s.elapsed().as_secs_f64() * 1000.0 / 50.0;

    matvec_q4_q8(&mv_q4, &mv_x, &mut out_q8_avx2, n_threads);
    let t_mq8a = Instant::now();
    for _ in 0..100 {
        matvec_q4_q8(&mv_q4, &mv_x, &mut out_q8_avx2, n_threads);
    }
    let mv_q4_q8_avx2_ms = t_mq8a.elapsed().as_secs_f64() * 1000.0 / 100.0;

    let avx2_vs_scalar_q4_diff = out_q4_avx2
        .iter()
        .zip(out_q4_scal.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let avx2_vs_scalar_q8_diff = out_q8_avx2
        .iter()
        .zip(out_q8_scal.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    // -----------------------------------------------------------------------
    // 6. REAL Full 16-Layer 206M `a10-Fast` (`ecbt_small_f1b_final.ecbtq4`): Scalar vs AVX2+FMA!
    // -----------------------------------------------------------------------
    let (mut m16_q4, full_source, full_sha) = if let Some(p) = real_ecbtq4_path {
        let (m, sha) = A10Model::from_ecbtq4_path(p).expect("failed to load real ECBTQ4 checkpoint");
        (m, p.display().to_string(), Some(sha))
    } else {
        (A10Model::new_synthetic(A10Config::student_a10_dense(), true, 2026), "synthetic_206m_q4_0".to_string(), None)
    };
    let full_params = m16_q4.param_count();
    let full_q4_mb = m16_q4.memory_bytes() as f64 / (1024.0 * 1024.0);
    let full_fp32_equiv_mb = (full_params as f64 * 4.0) / (1024.0 * 1024.0);

    let n_decode_steps = 12usize;

    // (a) Forced scalar Q4_0 + Q8_0 act (apples-to-apples scalar baseline on same model!)
    m16_q4.use_q8_activations = true;
    m16_q4.force_scalar = true;
    let mut c16_scal = A10KvCache::new(m16_q4.config.num_hidden_layers);
    let _ = m16_q4.forward_last_logits(&[0, 6700, 4, 836], Some(&mut c16_scal));
    let t_s16 = Instant::now();
    for s in 0..n_decode_steps {
        let _ = std::hint::black_box(m16_q4.forward_last_logits(&[10 + s], Some(&mut c16_scal)));
    }
    let full_16l_q4_q8_scalar_ms = t_s16.elapsed().as_secs_f64() * 1000.0 / (n_decode_steps as f64);

    // (b) AVX2 + FMA Q4_0 + F32 act (exact dequantized activation)
    m16_q4.use_q8_activations = false;
    m16_q4.force_scalar = false;
    let mut c16_f32act = A10KvCache::new(m16_q4.config.num_hidden_layers);
    let _ = m16_q4.forward_last_logits(&[0, 6700, 4, 836], Some(&mut c16_f32act));
    let t_f32a = Instant::now();
    for s in 0..n_decode_steps {
        let _ = std::hint::black_box(m16_q4.forward_last_logits(&[10 + s], Some(&mut c16_f32act)));
    }
    let full_16l_q4_f32act_avx2_ms = t_f32a.elapsed().as_secs_f64() * 1000.0 / (n_decode_steps as f64);

    // (c) AVX2 + FMA Q4_0 + Q8_0 act (full 16 layers + 65,536 lm_head)
    m16_q4.use_q8_activations = true;
    m16_q4.force_scalar = false;
    let mut c16_avx = A10KvCache::new(m16_q4.config.num_hidden_layers);
    let _ = m16_q4.forward_last_logits(&[0, 6700, 4, 836], Some(&mut c16_avx));
    let t_a16 = Instant::now();
    for s in 0..n_decode_steps {
        let _ = std::hint::black_box(m16_q4.forward_last_logits(&[10 + s], Some(&mut c16_avx)));
    }
    let full_16l_q4_q8_avx2_ms = t_a16.elapsed().as_secs_f64() * 1000.0 / (n_decode_steps as f64);

    // (d) AVX2 + FMA 16-layer trunk only (without 65,536 lm_head)
    let mut c16_trunk = A10KvCache::new(m16_q4.config.num_hidden_layers);
    let _ = m16_q4.forward_hidden(&[0, 6700, 4, 836], Some(&mut c16_trunk));
    let t_trunk = Instant::now();
    for s in 0..n_decode_steps {
        let _ = std::hint::black_box(m16_q4.forward_hidden(&[10 + s], Some(&mut c16_trunk)));
    }
    let full_16l_trunk_q4_q8_avx2_ms = t_trunk.elapsed().as_secs_f64() * 1000.0 / (n_decode_steps as f64);
    drop(m16_q4);

    let full_16l_q4_q8_avx2_toks = 1000.0 / full_16l_q4_q8_avx2_ms.max(1e-6);
    let full_16l_q4_q8_scalar_toks = 1000.0 / full_16l_q4_q8_scalar_ms.max(1e-6);
    let prev_scalar_baseline_toks = 17.89f64;

    // Optional PyTorch parity report
    let parity_json = if let Some(pf) = parity_fixture_path {
        if pf.exists() {
            match crate::model_a10::run_parity_fixture(pf) {
                Ok(rep) => JsonValue::object(vec![
                    ("passed", JsonValue::Bool(rep.passed)),
                    ("hidden_max_abs_diff", JsonValue::Number(rep.hidden_max_abs_diff as f64)),
                    ("logits_max_abs_diff", JsonValue::Number(rep.logits_max_abs_diff as f64)),
                    ("kv_cache_max_abs_diff", JsonValue::Number(rep.kv_cache_max_abs_diff as f64)),
                    ("q4_logits_cosine_sim", JsonValue::Number(round_n(rep.q4_logits_cosine_sim, 6))),
                ]),
                Err(e) => JsonValue::object(vec![("error", JsonValue::String(e))]),
            }
        } else {
            JsonValue::Null
        }
    } else {
        JsonValue::Null
    };

    // Optional P3 real VCM-M0 1.305B probe
    let vcm_probe_json = match (vcm_bitcos_bin, vcm_bitcos_manifest) {
        (Some(b), Some(m)) if b.exists() && m.exists() => match run_vcm_probe(b, m) {
            Ok(j) => j,
            Err(e) => JsonValue::object(vec![("error", JsonValue::String(e))]),
        },
        _ => JsonValue::Null,
    };

    JsonValue::object(vec![
        ("schema", JsonValue::String("ecbt.rust_runtime_p1_p3_benchmark_receipt/2.0.0".to_string())),
        ("cpu_threads", JsonValue::Number(n_threads as f64)),
        ("avx2_fma_enabled", JsonValue::Bool(avx2_active)),
        ("binary_size_mb", JsonValue::Number(round_n(binary_size_mb, 4))),
        ("exe_sha256", match exe_sha256 { Some(s) => JsonValue::String(s.to_string()), None => JsonValue::Null }),
        ("cold_start_ms", JsonValue::Number(round_n(cold_start_ms, 3))),
        ("pytorch_vs_rust_parity", parity_json),
        (
            "captrace_verify_50k",
            JsonValue::object(vec![
                ("ok", JsonValue::Bool(warmup_v.ok)),
                ("events_checked", JsonValue::Number(n_ev as f64)),
                ("messages_checked", JsonValue::Number((n_pairs * 2) as f64)),
                ("prefix_bitand_50k_ms", JsonValue::Number(round_n(prefix_bitand_ms, 4))),
                ("python_prefix_bitand_simd_ms", JsonValue::Number(0.787)),
                ("rust_full_verify_median_ms", JsonValue::Number(round_n(captrace_50k_median_ms, 3))),
                ("python_full_verify_ms", JsonValue::Number(python_captrace_ms)),
                ("speedup_vs_python_x", JsonValue::Number(round_n(python_captrace_ms / captrace_50k_median_ms.max(1e-6), 2))),
            ]),
        ),
        (
            "bqsm",
            JsonValue::object(vec![
                ("zipf_8192_lookups_ms", JsonValue::Number(round_n(bqsm_8192_ms, 3))),
                ("zipf_unique_slots", JsonValue::Number(bq_stats.unique_slots as f64)),
                ("zipf_hbm_reads_saved_pct", JsonValue::Number(bq_stats.hbm_reads_saved_pct)),
                ("ordered_page_1024_queries_ms", JsonValue::Number(round_n(bqsm_page_1024_ms, 4))),
                ("page_transitions_saved_pct", JsonValue::Number(pg_stats.page_transitions_saved_pct)),
            ]),
        ),
        ("walsh_cslr_batch32_2t", JsonValue::Array(walsh_rows)),
        (
            "at077_and_boolean_note1",
            JsonValue::object(vec![
                ("queries_tested", JsonValue::Number(queries.len() as f64)),
                ("avg_us_per_query", JsonValue::Number(round_n(at077_us_per_query, 3))),
            ]),
        ),
        (
            "matvec_2816x1024_ffn_avx2_vs_scalar",
            JsonValue::object(vec![
                ("f32_avx2_ms", JsonValue::Number(round_n(mv_f32_ms, 3))),
                ("q4_0_f32act_scalar_ms", JsonValue::Number(round_n(mv_q4_scal_ms, 3))),
                ("q4_0_f32act_avx2_ms", JsonValue::Number(round_n(mv_q4_avx2_ms, 3))),
                ("q4_0_q8act_scalar_ms", JsonValue::Number(round_n(mv_q4_q8_scal_ms, 3))),
                ("q4_0_q8act_avx2_ms", JsonValue::Number(round_n(mv_q4_q8_avx2_ms, 3))),
                ("avx2_vs_scalar_q4_max_abs_diff", JsonValue::Number(avx2_vs_scalar_q4_diff as f64)),
                ("avx2_vs_scalar_q8_max_abs_diff", JsonValue::Number(avx2_vs_scalar_q8_diff as f64)),
                ("speedup_q4_q8_avx2_vs_scalar_x", JsonValue::Number(round_n(mv_q4_q8_scal_ms / mv_q4_q8_avx2_ms.max(1e-6), 2))),
                ("speedup_q4_q8_avx2_vs_f32_x", JsonValue::Number(round_n(mv_f32_ms / mv_q4_q8_avx2_ms.max(1e-6), 2))),
            ]),
        ),
        (
            "p1_a10_fast_206m_cpu_2t",
            JsonValue::object(vec![
                ("source", JsonValue::String(full_source)),
                ("ecbtq4_sha256", match full_sha { Some(s) => JsonValue::String(s), None => JsonValue::Null }),
                ("total_params", JsonValue::Number(full_params as f64)),
                ("full_16l_fp32_equiv_mb", JsonValue::Number(round_n(full_fp32_equiv_mb, 2))),
                ("real_full_16l_q4_ram_mb", JsonValue::Number(round_n(full_q4_mb, 2))),
                ("ram_compression_vs_fp32_x", JsonValue::Number(round_n(full_fp32_equiv_mb / full_q4_mb.max(1e-6), 2))),
                ("prev_baseline_scalar_tok_per_s", JsonValue::Number(prev_scalar_baseline_toks)),
                ("real_full_16l_q4_q8_scalar_ms_per_tok", JsonValue::Number(round_n(full_16l_q4_q8_scalar_ms, 2))),
                ("real_full_16l_q4_q8_scalar_tok_per_s", JsonValue::Number(round_n(full_16l_q4_q8_scalar_toks, 2))),
                ("real_full_16l_q4_f32act_avx2_ms_per_tok", JsonValue::Number(round_n(full_16l_q4_f32act_avx2_ms, 2))),
                ("real_full_16l_q4_f32act_avx2_tok_per_s", JsonValue::Number(round_n(1000.0 / full_16l_q4_f32act_avx2_ms.max(1e-6), 2))),
                ("real_full_16l_q4_q8_avx2_ms_per_tok", JsonValue::Number(round_n(full_16l_q4_q8_avx2_ms, 2))),
                ("real_full_16l_q4_q8_avx2_tok_per_s", JsonValue::Number(round_n(full_16l_q4_q8_avx2_toks, 2))),
                ("real_full_16l_trunk_only_q4_q8_avx2_ms", JsonValue::Number(round_n(full_16l_trunk_q4_q8_avx2_ms, 2))),
                ("speedup_avx2_vs_same_model_scalar_x", JsonValue::Number(round_n(full_16l_q4_q8_scalar_ms / full_16l_q4_q8_avx2_ms.max(1e-6), 2))),
                ("speedup_avx2_vs_prev_17p89_x", JsonValue::Number(round_n(full_16l_q4_q8_avx2_toks / prev_scalar_baseline_toks, 2))),
            ]),
        ),
        ("p3_vcm_m0_1p3b_probe", vcm_probe_json),
        ("total_bench_elapsed_s", JsonValue::Number(round_n(t_total.elapsed().as_secs_f64(), 3))),
    ])
}
