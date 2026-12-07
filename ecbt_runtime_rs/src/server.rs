//! Ultra-lightweight standalone HTTP/1.1 server (`std::net::TcpListener`, zero heavy deps).
//! Exposes `/health`, `/verify`, `/captrace`, `/bench`.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Instant;

use crate::bench::run_full_benchmark;
use crate::json::{parse_json, JsonValue};
use crate::model_a10::A10Model;
use crate::quant_q4::safe_threads;
use crate::verifiers::{
    captrace_verify, try_verify_and_solve, verify_equivalence, CapTraceInput, MsgMode,
};

pub struct ServerState {
    pub started_at: Instant,
    pub model_info: Option<(String, usize, f64, String)>, // (path, params, mb, sha256)
    pub model: Option<A10Model>,
    pub binary_size_mb: f64,
}

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, String), String> {
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_len: usize = 0;

    loop {
        let n = stream.read(&mut chunk).map_err(|e| format!("read error: {}", e))?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if header_end.is_none() {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let hdr_str = String::from_utf8_lossy(&buf[..pos]);
                let mut expect_continue = false;
                for line in hdr_str.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse::<usize>().unwrap_or(0);
                        } else if k.trim().eq_ignore_ascii_case("expect")
                            && v.trim().eq_ignore_ascii_case("100-continue")
                        {
                            expect_continue = true;
                        }
                    }
                }
                if expect_continue {
                    let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
                    let _ = stream.flush();
                }
            }
        }
        if let Some(he) = header_end {
            if buf.len() >= he + content_len {
                break;
            }
        }
        if buf.len() > 8 * 1024 * 1024 {
            return Err("request too large".to_string());
        }
    }

    let he = header_end.ok_or_else(|| "incomplete HTTP headers".to_string())?;
    let hdr_str = String::from_utf8_lossy(&buf[..he - 4]);
    let first_line = hdr_str.lines().next().ok_or_else(|| "empty request".to_string())?;
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_string();
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or("/").to_string();
    let body_end = (he + content_len).min(buf.len());
    let body = String::from_utf8_lossy(&buf[he..body_end]).to_string();
    Ok((method, path, body))
}

fn write_json_response(stream: &mut TcpStream, status: u16, reason: &str, payload: &JsonValue) {
    let body = payload.to_json_string();
    let resp = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n{}",
        status,
        reason,
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn handle_request(method: &str, path: &str, body: &str, state: &ServerState) -> (u16, &'static str, JsonValue) {
    match (method, path) {
        ("GET", "/health") => {
            let model_json = match &state.model_info {
                Some((p, params, mb, sha)) => JsonValue::object(vec![
                    ("loaded", JsonValue::Bool(true)),
                    ("path", JsonValue::String(p.clone())),
                    ("params", JsonValue::Number(*params as f64)),
                    ("ram_mb", JsonValue::Number((*mb * 100.0).round() / 100.0)),
                    ("sha256", JsonValue::String(sha.clone())),
                ]),
                None => JsonValue::object(vec![("loaded", JsonValue::Bool(false))]),
            };
            (
                200,
                "OK",
                JsonValue::object(vec![
                    ("status", JsonValue::String("ok".to_string())),
                    ("runtime", JsonValue::String("ecbt-runtime-rs/0.1.0".to_string())),
                    ("cpu_threads_cap", JsonValue::Number(safe_threads(2) as f64)),
                    ("uptime_s", JsonValue::Number((state.started_at.elapsed().as_secs_f64() * 1000.0).round() / 1000.0)),
                    ("model", model_json),
                ]),
            )
        }
        ("POST", "/verify") => {
            let j = match parse_json(body) {
                Ok(v) => v,
                Err(e) => {
                    return (
                        400,
                        "Bad Request",
                        JsonValue::object(vec![("ok", JsonValue::Bool(false)), ("error", JsonValue::String(e))]),
                    );
                }
            };
            // Direct equivalence check if expr_a & expr_b provided
            if let (Some(a), Some(b)) = (
                j.get("expr_a").and_then(|v| v.as_str()),
                j.get("expr_b").and_then(|v| v.as_str()),
            ) {
                return match verify_equivalence(a, b, 10) {
                    Ok(cert) => (
                        200,
                        "OK",
                        JsonValue::object(vec![
                            ("ok", JsonValue::Bool(true)),
                            ("provenance", JsonValue::String("CHECKED".to_string())),
                            ("equivalent", JsonValue::Bool(cert.equivalent)),
                            ("checked_assignments", JsonValue::Number(cert.checked_assignments as f64)),
                            ("gates_a", JsonValue::Number(cert.gates_a as f64)),
                            ("gates_b", JsonValue::Number(cert.gates_b as f64)),
                        ]),
                    ),
                    Err(e) => (
                        422,
                        "Unprocessable Entity",
                        JsonValue::object(vec![("ok", JsonValue::Bool(false)), ("error", JsonValue::String(e))]),
                    ),
                };
            }
            let query = j
                .get("query")
                .or_else(|| j.get("expr"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            match try_verify_and_solve(query) {
                Some(verdict) => (200, "OK", verdict.to_json()),
                None => (
                    200,
                    "OK",
                    JsonValue::object(vec![
                        ("solver_verified", JsonValue::Bool(false)),
                        ("provenance", JsonValue::String("PROSE".to_string())),
                        ("reason", JsonValue::String("no_deterministic_verifier_matched".to_string())),
                    ]),
                ),
            }
        }
        ("POST", "/captrace") => {
            let j = match parse_json(body) {
                Ok(v) => v,
                Err(e) => {
                    return (
                        400,
                        "Bad Request",
                        JsonValue::object(vec![("ok", JsonValue::Bool(false)), ("error", JsonValue::String(e))]),
                    );
                }
            };
            let agent_id = j.get("agent_id").map(|v| v.as_i64_vec()).transpose().unwrap_or(None).unwrap_or_default();
            let timestamp = j.get("timestamp").map(|v| v.as_i64_vec()).transpose().unwrap_or(None).unwrap_or_default();
            let addr = j.get("addr").map(|v| v.as_i64_vec()).transpose().unwrap_or(None).unwrap_or_default();
            let is_read = j.get("is_read").map(|v| v.as_bool_vec()).transpose().unwrap_or(None).unwrap_or_default();
            let val = j.get("val").map(|v| v.as_u64_vec()).transpose().unwrap_or(None).unwrap_or_default();
            let cap_req = j.get("cap_req").map(|v| v.as_u64_vec()).transpose().unwrap_or(None).unwrap_or_default();
            let cap_allow = j.get("cap_allow").map(|v| v.as_u64_vec()).transpose().unwrap_or(None).unwrap_or_default();
            let msg_keys = j.get("msg_keys").map(|v| v.as_i64_vec()).transpose().unwrap_or(None).unwrap_or_default();
            let msg_is_recv = j.get("msg_is_recv").map(|v| v.as_bool_vec()).transpose().unwrap_or(None).unwrap_or_default();
            let msg_hash = j.get("msg_hash").map(|v| v.as_u64_vec()).transpose().unwrap_or(None).unwrap_or_default();
            let msg_peer_id = j.get("msg_peer_id").and_then(|v| v.as_i64_vec().ok());
            let msg_mode = match j.get("msg_mode").and_then(|v| v.as_str()) {
                Some("multicast") => MsgMode::Multicast,
                _ => MsgMode::Unicast,
            };
            let mut init_map: HashMap<i64, u64> = HashMap::new();
            if let Some(JsonValue::Object(entries)) = j.get("initial_state_hashes") {
                for (k, v) in entries {
                    if let (Ok(ki), Some(vu)) = (k.parse::<i64>(), v.as_u64()) {
                        init_map.insert(ki, vu);
                    }
                }
            }
            let verdict = captrace_verify(&CapTraceInput {
                agent_id: &agent_id,
                timestamp: &timestamp,
                addr: &addr,
                is_read: &is_read,
                val: &val,
                cap_req: &cap_req,
                cap_allow: &cap_allow,
                msg_keys: &msg_keys,
                msg_is_recv: &msg_is_recv,
                msg_hash: &msg_hash,
                initial_state_hashes: if init_map.is_empty() { None } else { Some(&init_map) },
                msg_mode,
                msg_peer_id: msg_peer_id.as_deref(),
            });
            (200, "OK", verdict.to_json())
        }
        ("GET", "/bench") | ("POST", "/bench") => {
            let receipt = run_full_benchmark(state.binary_size_mb, 0.0, None, None);
            (200, "OK", receipt)
        }
        _ => (
            404,
            "Not Found",
            JsonValue::object(vec![
                ("ok", JsonValue::Bool(false)),
                ("error", JsonValue::String(format!("unknown route {} {}", method, path))),
                ("routes", JsonValue::Array(vec![
                    JsonValue::String("GET /health".to_string()),
                    JsonValue::String("POST /verify".to_string()),
                    JsonValue::String("POST /captrace".to_string()),
                    JsonValue::String("GET /bench".to_string()),
                ])),
            ]),
        ),
    }
}

pub fn serve(host: &str, port: u16, state: ServerState) -> std::io::Result<()> {
    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr)?;
    println!("ecbt-runtime-rs HTTP server listening on http://{}", addr);
    for stream in listener.incoming() {
        if let Ok(mut s) = stream {
            let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(10)));
            match read_http_request(&mut s) {
                Ok((method, path, body)) => {
                    let (code, reason, json) = handle_request(&method, &path, &body, &state);
                    write_json_response(&mut s, code, reason, &json);
                }
                Err(e) => {
                    let err = JsonValue::object(vec![("ok", JsonValue::Bool(false)), ("error", JsonValue::String(e))]);
                    write_json_response(&mut s, 400, "Bad Request", &err);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn http_handlers_health_verify_captrace() {
        let state = ServerState {
            started_at: Instant::now(),
            model_info: None,
            model: None,
            binary_size_mb: 0.5,
        };
        let (c1, _, j1) = handle_request("GET", "/health", "", &state);
        assert_eq!(c1, 200);
        assert_eq!(j1.get("status").unwrap().as_str(), Some("ok"));

        let (c2, _, j2) = handle_request("POST", "/verify", r#"{"query": "Resolva 4x - 8 = 12"}"#, &state);
        assert_eq!(c2, 200);
        assert_eq!(j2.get("provenance").unwrap().as_str(), Some("CHECKED"));
        assert!((j2.get("result").unwrap().as_f64().unwrap() - 5.0).abs() < 1e-6);

        let (c3, _, j3) = handle_request(
            "POST",
            "/captrace",
            r#"{"agent_id":[1,1],"timestamp":[1,2],"addr":[10,10],"is_read":[false,true],"val":[42,42],"cap_req":[2,1],"cap_allow":[3,3],"msg_keys":[],"msg_is_recv":[],"msg_hash":[],"msg_mode":"unicast"}"#,
            &state,
        );
        assert_eq!(c3, 200);
        assert_eq!(j3.get("ok").unwrap().as_bool(), Some(true));
    }
}
