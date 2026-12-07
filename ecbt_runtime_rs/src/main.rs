use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use ecbt_runtime_rs::bench::run_full_benchmark_p1_p3;
use ecbt_runtime_rs::bitcos_vcm::run_vcm_probe;
use ecbt_runtime_rs::json::JsonValue;
use ecbt_runtime_rs::model_a10::{run_parity_fixture, A10Model};
use ecbt_runtime_rs::quant_q4::{has_avx2_fma, EcbtQ4Archive};
use ecbt_runtime_rs::server::{
    bench_enabled_from_env, cors_allowed_origins_from_env, parse_cors_allowed_origins,
    sanitize_model_basename, serve, server_token_from_env, ServerState,
};
use ecbt_runtime_rs::sha256::sha256_file;
use ecbt_runtime_rs::verifiers::try_verify_and_solve;

fn current_exe_size_mb() -> f64 {
    std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::metadata(p).ok())
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0)
}

fn current_exe_sha256() -> Option<String> {
    std::env::current_exe()
        .ok()
        .and_then(|p| sha256_file(&p).ok())
}

fn measure_cold_start_ms() -> f64 {
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(_) => return 0.0,
    };
    let mut times = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        let status = Command::new(&exe).arg("--noop").output();
        if status.is_ok() {
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    if times.is_empty() {
        return 0.0;
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("--noop") {
        return;
    }

    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    match cmd {
        "serve" => {
            let mut host = "127.0.0.1".to_string();
            let mut port = 8095u16;
            let mut model_path: Option<PathBuf> = None;
            let mut cli_enable_bench = false;
            let mut cors_origins_arg: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--host" if i + 1 < args.len() => { host = args[i + 1].clone(); i += 2; }
                    "--port" if i + 1 < args.len() => { port = args[i + 1].parse().unwrap_or(8095); i += 2; }
                    "--model" if i + 1 < args.len() => { model_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--enable-bench" => { cli_enable_bench = true; i += 1; }
                    "--cors-origins" if i + 1 < args.len() => { cors_origins_arg = Some(args[i + 1].clone()); i += 2; }
                    _ => i += 1,
                }
            }
            let enable_bench = cli_enable_bench || bench_enabled_from_env();
            let cors_allowed_origins = match cors_origins_arg {
                Some(raw) => parse_cors_allowed_origins(&raw),
                None => cors_allowed_origins_from_env(),
            };
            let server_token = server_token_from_env();
            let (model, model_info) = if let Some(mp) = model_path {
                match A10Model::from_ecbtq4_path(&mp) {
                    Ok((mut m, sha)) => {
                        m.use_q8_activations = true;
                        let params = m.param_count();
                        let mb = m.memory_bytes() as f64 / (1024.0 * 1024.0);
                        let basename = sanitize_model_basename(&mp.display().to_string());
                        println!(
                            "Loaded ECBTQ4 model {} ({} params, {:.2} MB RAM, avx2={}, sha256={}..)",
                            basename,
                            params,
                            mb,
                            has_avx2_fma(),
                            &sha[..16]
                        );
                        (Some(m), Some((basename, params, mb, sha)))
                    }
                    Err(e) => {
                        eprintln!("Failed to load model {}: {}", mp.display(), e);
                        std::process::exit(1);
                    }
                }
            } else {
                (None, None)
            };
            let state = ServerState {
                started_at: Instant::now(),
                model_info,
                model,
                binary_size_mb: current_exe_size_mb(),
                enable_bench,
                cors_allowed_origins,
                server_token,
            };
            if let Err(e) = serve(&host, port, state) {
                eprintln!("Server error: {}", e);
                std::process::exit(1);
            }
        }
        "bench" => {
            let mut out_path: Option<PathBuf> = None;
            let mut model_path: Option<PathBuf> = None;
            let mut parity_path: Option<PathBuf> = None;
            let mut bitcos_path: Option<PathBuf> = None;
            let mut manifest_path: Option<PathBuf> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--out" if i + 1 < args.len() => { out_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--model" if i + 1 < args.len() => { model_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--parity" if i + 1 < args.len() => { parity_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--bitcos" if i + 1 < args.len() => { bitcos_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--manifest" if i + 1 < args.len() => { manifest_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    _ => i += 1,
                }
            }
            let bin_mb = current_exe_size_mb();
            let exe_sha = current_exe_sha256();
            let cold_ms = measure_cold_start_ms();
            let receipt = run_full_benchmark_p1_p3(
                bin_mb,
                cold_ms,
                exe_sha.as_deref(),
                model_path.as_deref(),
                parity_path.as_deref(),
                bitcos_path.as_deref(),
                manifest_path.as_deref(),
            );
            let pretty = receipt.to_json_pretty();
            if let Some(op) = out_path {
                std::fs::write(&op, pretty.as_bytes()).expect("failed to write benchmark receipt");
                let sha = sha256_file(&op).expect("failed to hash receipt");
                println!("RECEIPT_WRITTEN={} sha256={}", op.display(), sha);
            }
            println!("{}", pretty);
        }
        "vcm-probe" => {
            let mut bitcos_path: Option<PathBuf> = None;
            let mut manifest_path: Option<PathBuf> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--bitcos" if i + 1 < args.len() => { bitcos_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--manifest" if i + 1 < args.len() => { manifest_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    _ => i += 1,
                }
            }
            let bp = bitcos_path.expect("usage: ecbt-runtime-rs vcm-probe --bitcos <bin> --manifest <json>");
            let mp = manifest_path.unwrap_or_else(|| bp.with_extension("manifest.json"));
            match run_vcm_probe(&bp, &mp) {
                Ok(j) => println!("{}", j.to_json_pretty()),
                Err(e) => {
                    eprintln!("VCM-PROBE ERROR: {}", e);
                    std::process::exit(1);
                }
            }
        }
        "generate" => {
            let mut model_path: Option<PathBuf> = None;
            let mut tokens_csv = String::new();
            let mut max_new = 32usize;
            let mut use_q8 = true;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--model" if i + 1 < args.len() => { model_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--tokens" if i + 1 < args.len() => { tokens_csv = args[i + 1].clone(); i += 2; }
                    "--max-new" if i + 1 < args.len() => { max_new = args[i + 1].parse().unwrap_or(32); i += 2; }
                    "--f32-act" => { use_q8 = false; i += 1; }
                    "--q8-act" => { use_q8 = true; i += 1; }
                    _ => i += 1,
                }
            }
            let mp = model_path.expect("usage: ecbt-runtime-rs generate --model <ecbtq4> --tokens <csv> [--max-new 32]");
            let prompt_ids: Vec<usize> = tokens_csv
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<usize>().expect("invalid token id"))
                .collect();
            let t_load = Instant::now();
            let (mut model, sha) = A10Model::from_ecbtq4_path(&mp).expect("failed to load ECBTQ4");
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            model.use_q8_activations = use_q8;

            let t_gen = Instant::now();
            let out_ids = model.generate_greedy(&prompt_ids, max_new);
            let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
            let new_ids = &out_ids[prompt_ids.len()..];
            let tok_s = if gen_ms > 0.0 { (new_ids.len() as f64) * 1000.0 / gen_ms } else { 0.0 };

            let out_json = JsonValue::object(vec![
                ("model", JsonValue::String(mp.display().to_string())),
                ("sha256", JsonValue::String(sha)),
                ("avx2_fma", JsonValue::Bool(has_avx2_fma())),
                ("q8_activations", JsonValue::Bool(use_q8)),
                ("ram_mb", JsonValue::Number((model.memory_bytes() as f64 / (1024.0 * 1024.0) * 100.0).round() / 100.0)),
                ("load_ms", JsonValue::Number((load_ms * 100.0).round() / 100.0)),
                ("prompt_len", JsonValue::Number(prompt_ids.len() as f64)),
                ("generated_count", JsonValue::Number(new_ids.len() as f64)),
                ("total_gen_ms", JsonValue::Number((gen_ms * 100.0).round() / 100.0)),
                ("ms_per_tok", JsonValue::Number(((gen_ms / new_ids.len().max(1) as f64) * 100.0).round() / 100.0)),
                ("tok_per_s", JsonValue::Number((tok_s * 100.0).round() / 100.0)),
                ("generated_ids", JsonValue::Array(new_ids.iter().map(|&id| JsonValue::Number(id as f64)).collect())),
            ]);
            println!("{}", out_json.to_json_pretty());
        }
        "verify" => {
            let query = args[2..].join(" ");
            match try_verify_and_solve(&query) {
                Some(v) => println!("{}", v.to_json().to_json_pretty()),
                None => println!("{{\"solver_verified\": false, \"provenance\": \"PROSE\"}}"),
            }
        }
        "parity" => {
            let fixture = PathBuf::from(args.get(2).expect("usage: ecbt-runtime-rs parity <mini_a10_parity.json>"));
            match run_parity_fixture(&fixture) {
                Ok(rep) => {
                    println!(
                        "PARITY passed={} hidden_max_abs_diff={:.2e} logits_max_abs_diff={:.2e} kv_cache_max_abs_diff={:.2e} q4_logits_cosine_sim={:.6}",
                        rep.passed,
                        rep.hidden_max_abs_diff,
                        rep.logits_max_abs_diff,
                        rep.kv_cache_max_abs_diff,
                        rep.q4_logits_cosine_sim
                    );
                    if !rep.passed {
                        std::process::exit(1);
                    }
                }
                Err(e) => {
                    eprintln!("PARITY ERROR: {}", e);
                    std::process::exit(1);
                }
            }
        }
        "info" => {
            let path = PathBuf::from(args.get(2).expect("usage: ecbt-runtime-rs info <checkpoint.ecbtq4>"));
            match EcbtQ4Archive::load_verified(&path) {
                Ok(arc) => {
                    println!(
                        "ECBTQ4 VERIFIED OK: path={} tensors={} flags={} sha256={}",
                        path.display(),
                        arc.metas.len(),
                        arc.flags,
                        arc.sha256_hex
                    );
                }
                Err(e) => {
                    eprintln!("ECBTQ4 VERIFY FAILED: {}", e);
                    std::process::exit(1);
                }
            }
        }
        _ => {
            println!("ecbt-runtime-rs v0.2.0 — Clean-room ECBT a10-Fast (AVX2+FMA Q4_0), VCM-M0 1.3B BITCOS & Verifiers");
            println!("Commands:");
            println!("  serve     [--host 127.0.0.1] [--port 8095] [--model path.ecbtq4] [--enable-bench] [--cors-origins csv]");
            println!("  bench     [--out receipt.json] [--model path.ecbtq4] [--parity mini_a10_parity.json] [--bitcos bin] [--manifest json]");
            println!("  vcm-probe --bitcos <table_bitcos.bin> --manifest <table_bitcos.manifest.json>");
            println!("  generate  --model <path.ecbtq4> --tokens <csv_ids> [--max-new 32] [--q8-act|--f32-act]");
            println!("  verify    <query>");
            println!("  parity    <mini_a10_parity.json>");
            println!("  info      <path.ecbtq4>");
        }
    }
}
