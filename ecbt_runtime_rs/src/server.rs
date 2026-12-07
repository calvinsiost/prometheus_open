//! Ultra-lightweight standalone HTTP/1.1 server (`std::net::TcpListener`, zero heavy deps).
//! Exposes `/health`, `/verify`, `/captrace`, and opt-in `/bench`.

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::net::TcpListener;
use std::time::{Duration, Instant};

use crate::bench::run_full_benchmark;
use crate::json::{parse_json, JsonValue};
use crate::model_a10::A10Model;
use crate::quant_q4::safe_threads;
use crate::verifiers::{
    captrace_verify, try_verify_and_solve, verify_equivalence, CapTraceInput, MsgMode,
};

pub const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
pub const MAX_HTTP_BODY_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_HTTP_REQUEST_BYTES: usize = MAX_HTTP_HEADER_BYTES + MAX_HTTP_BODY_BYTES;
pub const HTTP_READ_TIMEOUT_SECS: u64 = 15;
pub const HTTP_WRITE_TIMEOUT_SECS: u64 = 30;

pub const DEFAULT_CORS_ALLOWED_ORIGINS: &[&str] = &[
    "https://ecbyts.com",
    "https://www.ecbyts.com",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
];

pub struct ServerState {
    pub started_at: Instant,
    pub model_info: Option<(String, usize, f64, String)>, // (basename_or_path, params, mb, sha256)
    pub model: Option<A10Model>,
    pub binary_size_mb: f64,
    pub enable_bench: bool,
    pub cors_allowed_origins: Vec<String>,
    pub server_token: Option<String>,
}

impl ServerState {
    pub fn new_secure(
        model_info: Option<(String, usize, f64, String)>,
        model: Option<A10Model>,
        binary_size_mb: f64,
    ) -> Self {
        Self {
            started_at: Instant::now(),
            model_info,
            model,
            binary_size_mb,
            enable_bench: false,
            cors_allowed_origins: default_cors_allowed_origins(),
            server_token: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedHttpRequest {
    pub method: String,
    pub path: String,
    pub body: String,
    pub origin: Option<String>,
    pub authorization: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpRequestError {
    pub status: u16,
    pub reason: &'static str,
    pub message: String,
}

impl HttpRequestError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: 400,
            reason: "Bad Request",
            message: msg.into(),
        }
    }

    fn request_timeout(msg: impl Into<String>) -> Self {
        Self {
            status: 408,
            reason: "Request Timeout",
            message: msg.into(),
        }
    }

    fn payload_too_large(msg: impl Into<String>) -> Self {
        Self {
            status: 413,
            reason: "Payload Too Large",
            message: msg.into(),
        }
    }

    fn headers_too_large(msg: impl Into<String>) -> Self {
        Self {
            status: 431,
            reason: "Request Header Fields Too Large",
            message: msg.into(),
        }
    }
}

pub fn default_cors_allowed_origins() -> Vec<String> {
    DEFAULT_CORS_ALLOWED_ORIGINS
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

fn is_valid_explicit_origin(origin: &str) -> bool {
    if origin.is_empty() || origin == "*" {
        return false;
    }
    if origin
        .bytes()
        .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        return false;
    }
    origin.starts_with("https://") || origin.starts_with("http://")
}

/// Parses a comma-separated list of explicit CORS origins, strictly rejecting wildcards (`*`)
/// and control/whitespace characters.
pub fn parse_cors_allowed_origins(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let candidate = part.trim().trim_end_matches('/');
        if is_valid_explicit_origin(candidate) && !out.iter().any(|existing| existing == candidate) {
            out.push(candidate.to_string());
        }
    }
    out
}

pub fn cors_allowed_origins_from_env() -> Vec<String> {
    match std::env::var("ECBT_CORS_ALLOWED_ORIGINS") {
        Ok(raw) => parse_cors_allowed_origins(&raw),
        Err(_) => default_cors_allowed_origins(),
    }
}

pub fn bench_enabled_from_env() -> bool {
    std::env::var("ECBT_ENABLE_BENCH")
        .map(|v| v.trim() == "1")
        .unwrap_or(false)
}

pub fn server_token_from_env() -> Option<String> {
    std::env::var("ECBT_SERVER_TOKEN").ok().and_then(|v| {
        let trimmed = v.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

/// Returns `Some(origin)` ONLY when `origin` matches an explicit entry in `allowed_origins`.
/// Never allows or returns wildcard `*`.
pub fn resolve_cors_origin<'a>(
    origin: Option<&'a str>,
    allowed_origins: &[String],
) -> Option<&'a str> {
    let candidate = origin?.trim();
    if !is_valid_explicit_origin(candidate) {
        return None;
    }
    if allowed_origins
        .iter()
        .any(|allowed| is_valid_explicit_origin(allowed) && allowed == candidate)
    {
        Some(candidate)
    } else {
        None
    }
}

/// Extracts only the final filename component across both Windows and POSIX separators,
/// stripping directory paths and drive prefixes so `/health` never leaks local filesystem paths.
pub fn sanitize_model_basename(raw_path: &str) -> String {
    let trimmed = raw_path.trim().trim_end_matches(|c| c == '/' || c == '\\');
    let base = trimmed
        .rsplit(|c| c == '/' || c == '\\')
        .next()
        .unwrap_or("");
    let base = match base.rsplit_once(':') {
        Some((_, after)) => after,
        None => base,
    };
    if base.is_empty() || base == "." || base == ".." {
        "unknown".to_string()
    } else {
        base.to_string()
    }
}

/// Constant-time equality comparison for authentication tokens (pure `std`, zero crates).
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff: u8 = if a.len() == b.len() { 0 } else { 1 };
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ba = if i < a.len() { a[i] } else { 0 };
        let bb = if i < b.len() { b[i] } else { 0 };
        diff |= std::hint::black_box(ba ^ bb);
    }
    std::hint::black_box(diff) == 0
}

fn extract_bearer_token(auth_header: Option<&str>) -> Option<&str> {
    let raw = auth_header?.trim();
    let (scheme, token) = raw.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let tok = token.trim();
    if tok.is_empty() {
        None
    } else {
        Some(tok)
    }
}

fn is_bearer_authorized(auth_header: Option<&str>, expected_token: &str) -> bool {
    match extract_bearer_token(auth_header) {
        Some(provided) => constant_time_eq(provided.as_bytes(), expected_token.as_bytes()),
        None => false,
    }
}

struct ParsedHeaders {
    method: String,
    path: String,
    content_len: usize,
    origin: Option<String>,
    authorization: Option<String>,
    expect_continue: bool,
}

fn parse_http_headers(raw_header_bytes: &[u8]) -> Result<ParsedHeaders, HttpRequestError> {
    let hdr_str = std::str::from_utf8(raw_header_bytes)
        .map_err(|_| HttpRequestError::bad_request("HTTP headers must be valid UTF-8"))?;

    let mut lines = hdr_str.split("\r\n");
    let first_line = lines
        .next()
        .ok_or_else(|| HttpRequestError::bad_request("empty HTTP request"))?;
    if first_line.is_empty() || first_line.contains('\r') || first_line.contains('\n') {
        return Err(HttpRequestError::bad_request("invalid HTTP request line"));
    }

    let mut parts = first_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpRequestError::bad_request("missing HTTP method"))?;
    let raw_target = parts
        .next()
        .ok_or_else(|| HttpRequestError::bad_request("missing HTTP request target"))?;
    let version = parts
        .next()
        .ok_or_else(|| HttpRequestError::bad_request("missing HTTP version"))?;
    if parts.next().is_some() {
        return Err(HttpRequestError::bad_request("malformed HTTP request line"));
    }
    if !method.bytes().all(|b| b.is_ascii_uppercase()) || !raw_target.starts_with('/') {
        return Err(HttpRequestError::bad_request("invalid HTTP method or target"));
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(HttpRequestError::bad_request("unsupported HTTP version"));
    }
    let path = raw_target.split('?').next().unwrap_or("/").to_string();

    let mut seen_cl_norm: Option<String> = None;
    let mut content_len: usize = 0;
    let mut oversized_cl = false;
    let mut expect_continue = false;
    let mut origin: Option<String> = None;
    let mut origin_seen = false;
    let mut authorization: Option<String> = None;

    for line in lines {
        if line.contains('\r') || line.contains('\n') {
            return Err(HttpRequestError::bad_request(
                "bare line ending inside HTTP headers",
            ));
        }
        let (raw_name, raw_val) = line
            .split_once(':')
            .ok_or_else(|| HttpRequestError::bad_request("malformed HTTP header line"))?;
        if raw_name.is_empty()
            || raw_name
                .bytes()
                .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
        {
            return Err(HttpRequestError::bad_request("invalid HTTP header name"));
        }
        let val = raw_val.trim();
        if val.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            return Err(HttpRequestError::bad_request("invalid HTTP header value"));
        }

        if raw_name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(HttpRequestError::bad_request(
                "Transfer-Encoding is not supported",
            ));
        } else if raw_name.eq_ignore_ascii_case("content-length") {
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(HttpRequestError::bad_request(
                    "invalid Content-Length header",
                ));
            }
            let norm = val.trim_start_matches('0');
            let norm = if norm.is_empty() { "0" } else { norm };
            if let Some(ref prev) = seen_cl_norm {
                if prev != norm {
                    return Err(HttpRequestError::bad_request(
                        "conflicting Content-Length headers",
                    ));
                }
            } else {
                seen_cl_norm = Some(norm.to_string());
            }
            match val.parse::<usize>() {
                Ok(n) if n <= MAX_HTTP_BODY_BYTES => {
                    content_len = n;
                }
                _ => {
                    oversized_cl = true;
                }
            }
        } else if raw_name.eq_ignore_ascii_case("origin") {
            if !origin_seen {
                origin_seen = true;
                origin = Some(val.to_string());
            } else {
                // Fail closed on duplicate Origin headers
                origin = None;
            }
        } else if raw_name.eq_ignore_ascii_case("authorization") {
            if authorization.is_some() {
                return Err(HttpRequestError::bad_request(
                    "duplicate Authorization headers",
                ));
            }
            authorization = Some(val.to_string());
        } else if raw_name.eq_ignore_ascii_case("expect")
            && val.eq_ignore_ascii_case("100-continue")
        {
            expect_continue = true;
        }
    }

    if oversized_cl {
        return Err(HttpRequestError::payload_too_large(format!(
            "Content-Length exceeds maximum allowed body size ({} bytes)",
            MAX_HTTP_BODY_BYTES
        )));
    }

    Ok(ParsedHeaders {
        method: method.to_string(),
        path,
        content_len,
        origin,
        authorization,
        expect_continue,
    })
}

pub fn read_http_request_io<S: Read + Write>(
    stream: &mut S,
) -> Result<ParsedHttpRequest, HttpRequestError> {
    let deadline = Instant::now() + Duration::from_secs(HTTP_READ_TIMEOUT_SECS);
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut parsed_headers: Option<ParsedHeaders> = None;
    let mut expected_total: Option<usize> = None;

    loop {
        if Instant::now() > deadline {
            return Err(HttpRequestError::request_timeout(
                "HTTP request read deadline exceeded",
            ));
        }

        let max_read = match expected_total {
            Some(total) => {
                if buf.len() >= total {
                    break;
                }
                chunk.len().min(total - buf.len())
            }
            None => chunk.len(),
        };

        let n = match stream.read(&mut chunk[..max_read]) {
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                return Err(HttpRequestError::request_timeout(
                    "HTTP request read timed out",
                ));
            }
            Err(e) => {
                return Err(HttpRequestError::bad_request(format!("read error: {}", e)));
            }
        };

        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);

        if header_end.is_none() {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let he = pos
                    .checked_add(4)
                    .ok_or_else(|| HttpRequestError::headers_too_large("header offset overflow"))?;
                if he > MAX_HTTP_HEADER_BYTES {
                    return Err(HttpRequestError::headers_too_large(format!(
                        "HTTP headers exceed maximum size ({} bytes)",
                        MAX_HTTP_HEADER_BYTES
                    )));
                }
                let hdrs = parse_http_headers(&buf[..pos])?;
                let total = he.checked_add(hdrs.content_len).ok_or_else(|| {
                    HttpRequestError::payload_too_large("Content-Length arithmetic overflow")
                })?;
                if total > MAX_HTTP_REQUEST_BYTES {
                    return Err(HttpRequestError::payload_too_large(
                        "HTTP request exceeds maximum allowed size",
                    ));
                }
                if hdrs.expect_continue && hdrs.content_len > 0 && buf.len() < total {
                    let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
                    let _ = stream.flush();
                }
                header_end = Some(he);
                expected_total = Some(total);
                parsed_headers = Some(hdrs);
            } else if buf.len() > MAX_HTTP_HEADER_BYTES {
                return Err(HttpRequestError::headers_too_large(format!(
                    "HTTP headers exceed maximum size ({} bytes)",
                    MAX_HTTP_HEADER_BYTES
                )));
            }
        }

        if let Some(total) = expected_total {
            if buf.len() >= total {
                break;
            }
        }
        if buf.len() > MAX_HTTP_REQUEST_BYTES {
            return Err(HttpRequestError::payload_too_large(
                "HTTP request exceeds maximum allowed size",
            ));
        }
    }

    let he = header_end
        .ok_or_else(|| HttpRequestError::bad_request("incomplete HTTP headers"))?;
    let hdrs = parsed_headers
        .ok_or_else(|| HttpRequestError::bad_request("incomplete HTTP headers"))?;
    let body_end = he
        .checked_add(hdrs.content_len)
        .ok_or_else(|| HttpRequestError::payload_too_large("Content-Length arithmetic overflow"))?;
    if body_end > buf.len() {
        return Err(HttpRequestError::bad_request(
            "truncated HTTP request body",
        ));
    }

    let body = String::from_utf8_lossy(&buf[he..body_end]).to_string();
    Ok(ParsedHttpRequest {
        method: hdrs.method,
        path: hdrs.path,
        body,
        origin: hdrs.origin,
        authorization: hdrs.authorization,
    })
}

pub fn format_http_json_response(
    status: u16,
    reason: &str,
    payload: &JsonValue,
    allowed_origin: Option<&str>,
) -> String {
    let body = payload.to_json_string();
    let mut resp = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\nVary: Origin\r\n",
        status,
        reason,
        body.len()
    );
    if status == 401 {
        resp.push_str("WWW-Authenticate: Bearer\r\n");
    }
    if let Some(origin) = allowed_origin {
        if is_valid_explicit_origin(origin) {
            resp.push_str("Access-Control-Allow-Origin: ");
            resp.push_str(origin);
            resp.push_str("\r\n");
        }
    }
    resp.push_str("\r\n");
    resp.push_str(&body);
    resp
}

pub fn format_cors_preflight_response(allowed_origin: Option<&str>) -> String {
    match allowed_origin {
        Some(origin) if is_valid_explicit_origin(origin) => format!(
            "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\nVary: Origin\r\nAccess-Control-Allow-Origin: {}\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Max-Age: 600\r\n\r\n",
            origin
        ),
        _ => {
            let err = JsonValue::object(vec![
                ("ok", JsonValue::Bool(false)),
                ("error", JsonValue::String("origin not allowed".to_string())),
            ]);
            format_http_json_response(403, "Forbidden", &err, None)
        }
    }
}

fn write_json_response<W: Write>(
    stream: &mut W,
    status: u16,
    reason: &str,
    payload: &JsonValue,
    allowed_origin: Option<&str>,
) {
    let resp = format_http_json_response(status, reason, payload, allowed_origin);
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn handle_request(
    method: &str,
    path: &str,
    body: &str,
    state: &ServerState,
) -> (u16, &'static str, JsonValue) {
    handle_request_with_auth(method, path, body, None, state)
}

pub fn handle_request_with_auth(
    method: &str,
    path: &str,
    body: &str,
    authorization: Option<&str>,
    state: &ServerState,
) -> (u16, &'static str, JsonValue) {
    if matches!((method, path), ("GET", "/bench") | ("POST", "/bench")) && !state.enable_bench {
        return (
            403,
            "Forbidden",
            JsonValue::object(vec![
                ("ok", JsonValue::Bool(false)),
                (
                    "error",
                    JsonValue::String(
                        "benchmark endpoint is disabled by default; enable explicitly via --enable-bench or ECBT_ENABLE_BENCH=1"
                            .to_string(),
                    ),
                ),
            ]),
        );
    }

    let requires_auth = path == "/bench"
        || path == "/v1"
        || path.starts_with("/v1/")
        || path == "/verify"
        || path == "/captrace";
    if requires_auth {
        if let Some(ref expected_token) = state.server_token {
            if !is_bearer_authorized(authorization, expected_token) {
                return (
                    401,
                    "Unauthorized",
                    JsonValue::object(vec![
                        ("ok", JsonValue::Bool(false)),
                        (
                            "error",
                            JsonValue::String("missing or invalid Bearer token".to_string()),
                        ),
                    ]),
                );
            }
        }
    }

    match (method, path) {
        ("GET", "/health") => {
            let model_loaded = state.model_info.is_some();
            let model_json = match &state.model_info {
                Some((p, params, mb, sha)) => JsonValue::object(vec![
                    ("loaded", JsonValue::Bool(true)),
                    ("model_loaded", JsonValue::Bool(true)),
                    ("basename", JsonValue::String(sanitize_model_basename(p))),
                    ("params", JsonValue::Number(*params as f64)),
                    ("ram_mb", JsonValue::Number((*mb * 100.0).round() / 100.0)),
                    ("sha256", JsonValue::String(sha.clone())),
                ]),
                None => JsonValue::object(vec![
                    ("loaded", JsonValue::Bool(false)),
                    ("model_loaded", JsonValue::Bool(false)),
                ]),
            };
            (
                200,
                "OK",
                JsonValue::object(vec![
                    ("status", JsonValue::String("ok".to_string())),
                    (
                        "runtime",
                        JsonValue::String("ecbt-runtime-rs/0.1.0".to_string()),
                    ),
                    ("cpu_threads_cap", JsonValue::Number(safe_threads(2) as f64)),
                    (
                        "uptime_s",
                        JsonValue::Number(
                            (state.started_at.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
                        ),
                    ),
                    ("model_loaded", JsonValue::Bool(model_loaded)),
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
                        JsonValue::object(vec![
                            ("ok", JsonValue::Bool(false)),
                            ("error", JsonValue::String(e)),
                        ]),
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
                            (
                                "checked_assignments",
                                JsonValue::Number(cert.checked_assignments as f64),
                            ),
                            ("gates_a", JsonValue::Number(cert.gates_a as f64)),
                            ("gates_b", JsonValue::Number(cert.gates_b as f64)),
                        ]),
                    ),
                    Err(e) => (
                        422,
                        "Unprocessable Entity",
                        JsonValue::object(vec![
                            ("ok", JsonValue::Bool(false)),
                            ("error", JsonValue::String(e)),
                        ]),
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
                        (
                            "reason",
                            JsonValue::String("no_deterministic_verifier_matched".to_string()),
                        ),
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
                        JsonValue::object(vec![
                            ("ok", JsonValue::Bool(false)),
                            ("error", JsonValue::String(e)),
                        ]),
                    );
                }
            };
            let agent_id = j
                .get("agent_id")
                .map(|v| v.as_i64_vec())
                .transpose()
                .unwrap_or(None)
                .unwrap_or_default();
            let timestamp = j
                .get("timestamp")
                .map(|v| v.as_i64_vec())
                .transpose()
                .unwrap_or(None)
                .unwrap_or_default();
            let addr = j
                .get("addr")
                .map(|v| v.as_i64_vec())
                .transpose()
                .unwrap_or(None)
                .unwrap_or_default();
            let is_read = j
                .get("is_read")
                .map(|v| v.as_bool_vec())
                .transpose()
                .unwrap_or(None)
                .unwrap_or_default();
            let val = j
                .get("val")
                .map(|v| v.as_u64_vec())
                .transpose()
                .unwrap_or(None)
                .unwrap_or_default();
            let cap_req = j
                .get("cap_req")
                .map(|v| v.as_u64_vec())
                .transpose()
                .unwrap_or(None)
                .unwrap_or_default();
            let cap_allow = j
                .get("cap_allow")
                .map(|v| v.as_u64_vec())
                .transpose()
                .unwrap_or(None)
                .unwrap_or_default();
            let msg_keys = j
                .get("msg_keys")
                .map(|v| v.as_i64_vec())
                .transpose()
                .unwrap_or(None)
                .unwrap_or_default();
            let msg_is_recv = j
                .get("msg_is_recv")
                .map(|v| v.as_bool_vec())
                .transpose()
                .unwrap_or(None)
                .unwrap_or_default();
            let msg_hash = j
                .get("msg_hash")
                .map(|v| v.as_u64_vec())
                .transpose()
                .unwrap_or(None)
                .unwrap_or_default();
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
                initial_state_hashes: if init_map.is_empty() {
                    None
                } else {
                    Some(&init_map)
                },
                msg_mode,
                msg_peer_id: msg_peer_id.as_deref(),
            });
            (200, "OK", verdict.to_json())
        }
        ("GET", "/bench") | ("POST", "/bench") => {
            let receipt = run_full_benchmark(state.binary_size_mb, 0.0, None, None);
            (200, "OK", receipt)
        }
        _ => {
            let mut routes = vec![
                JsonValue::String("GET /health".to_string()),
                JsonValue::String("POST /verify".to_string()),
                JsonValue::String("POST /captrace".to_string()),
            ];
            if state.enable_bench {
                routes.push(JsonValue::String("GET /bench".to_string()));
            }
            (
                404,
                "Not Found",
                JsonValue::object(vec![
                    ("ok", JsonValue::Bool(false)),
                    (
                        "error",
                        JsonValue::String(format!("unknown route {} {}", method, path)),
                    ),
                    ("routes", JsonValue::Array(routes)),
                ]),
            )
        }
    }
}

pub fn handle_connection<S: Read + Write>(stream: &mut S, state: &ServerState) {
    match read_http_request_io(stream) {
        Ok(req) => {
            let allowed_origin =
                resolve_cors_origin(req.origin.as_deref(), &state.cors_allowed_origins);
            if req.method == "OPTIONS" {
                let resp = format_cors_preflight_response(allowed_origin);
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            } else {
                let (code, reason, json) = handle_request_with_auth(
                    &req.method,
                    &req.path,
                    &req.body,
                    req.authorization.as_deref(),
                    state,
                );
                write_json_response(stream, code, reason, &json, allowed_origin);
            }
        }
        Err(err) => {
            let payload = JsonValue::object(vec![
                ("ok", JsonValue::Bool(false)),
                ("error", JsonValue::String(err.message)),
            ]);
            write_json_response(stream, err.status, err.reason, &payload, None);
        }
    }
}

pub fn serve(host: &str, port: u16, state: ServerState) -> std::io::Result<()> {
    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr)?;
    println!(
        "ecbt-runtime-rs HTTP server listening on http://{} (bench_enabled={}, auth_token_set={}, cors_origins={})",
        addr,
        state.enable_bench,
        state.server_token.is_some(),
        state.cors_allowed_origins.len()
    );
    for stream in listener.incoming() {
        if let Ok(mut s) = stream {
            let _ = s.set_read_timeout(Some(Duration::from_secs(HTTP_READ_TIMEOUT_SECS)));
            let _ = s.set_write_timeout(Some(Duration::from_secs(HTTP_WRITE_TIMEOUT_SECS)));
            handle_connection(&mut s, &state);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::net::TcpStream;
    use std::thread;

    struct MockStream {
        input: Cursor<Vec<u8>>,
        output: Vec<u8>,
    }

    impl MockStream {
        fn from_raw(raw: &[u8]) -> Self {
            Self {
                input: Cursor::new(raw.to_vec()),
                output: Vec::new(),
            }
        }

        fn response_text(&self) -> String {
            String::from_utf8_lossy(&self.output).to_string()
        }
    }

    impl Read for MockStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.input.read(buf)
        }
    }

    impl Write for MockStream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.output.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn send_raw_http(raw: &str, state: &ServerState) -> String {
        let mut mock = MockStream::from_raw(raw.as_bytes());
        handle_connection(&mut mock, state);
        mock.response_text()
    }

    #[test]
    fn http_handlers_health_verify_captrace() {
        let state = ServerState::new_secure(None, None, 0.5);
        let (c1, _, j1) = handle_request("GET", "/health", "", &state);
        assert_eq!(c1, 200);
        assert_eq!(j1.get("status").unwrap().as_str(), Some("ok"));
        assert_eq!(j1.get("model_loaded").unwrap().as_bool(), Some(false));

        let (c2, _, j2) = handle_request(
            "POST",
            "/verify",
            r#"{"query": "Resolva 4x - 8 = 12"}"#,
            &state,
        );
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

    #[test]
    fn content_length_fail_closed_overflow_too_large_malformed_and_smuggling() {
        let state = ServerState::new_secure(None, None, 0.5);

        // 1) u64::MAX / usize::MAX overflow attempt -> fail-closed 413, zero panic / wraparound
        let resp_overflow = send_raw_http(
            "POST /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 18446744073709551615\r\n\r\n{}",
            &state,
        );
        assert!(
            resp_overflow.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
            "expected 413 for overflow Content-Length, got: {}",
            resp_overflow
        );

        // 2) Above MAX_HTTP_BODY_BYTES (99999999 > 8 MiB) -> 413
        let resp_large = send_raw_http(
            "POST /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 99999999\r\n\r\n{}",
            &state,
        );
        assert!(
            resp_large.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
            "expected 413 for 99999999 Content-Length, got: {}",
            resp_large
        );

        // 3) Oversized + Expect: 100-continue MUST NOT emit 100 Continue
        let resp_expect = send_raw_http(
            "POST /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nExpect: 100-continue\r\nContent-Length: 99999999\r\n\r\n",
            &state,
        );
        assert!(
            !resp_expect.contains("100 Continue")
                && resp_expect.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
            "oversized Expect: 100-continue must fail closed with 413: {}",
            resp_expect
        );

        // 4) Non-numeric Content-Length: abc -> 400
        let resp_abc = send_raw_http(
            "POST /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: abc\r\n\r\n{}",
            &state,
        );
        assert!(
            resp_abc.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "expected 400 for Content-Length: abc, got: {}",
            resp_abc
        );

        // 5) Negative Content-Length -> 400
        let resp_neg = send_raw_http(
            "POST /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -10\r\n\r\n{}",
            &state,
        );
        assert!(
            resp_neg.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "expected 400 for negative Content-Length, got: {}",
            resp_neg
        );

        // 6) Two conflicting Content-Length headers -> 400 (anti-smuggling)
        let resp_conflict = send_raw_http(
            "POST /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nContent-Length: 10\r\n\r\n{}",
            &state,
        );
        assert!(
            resp_conflict.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "expected 400 for conflicting Content-Length headers, got: {}",
            resp_conflict
        );
        assert!(resp_conflict.contains("conflicting Content-Length"));

        // 7) Conflicting overflow + small Content-Length -> 400
        let resp_conflict_big = send_raw_http(
            "POST /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 18446744073709551615\r\nContent-Length: 2\r\n\r\n{}",
            &state,
        );
        assert!(
            resp_conflict_big.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "expected 400 for conflicting huge/small Content-Length, got: {}",
            resp_conflict_big
        );

        // 8) Transfer-Encoding smuggling rejected -> 400
        let resp_te = send_raw_http(
            "POST /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            &state,
        );
        assert!(
            resp_te.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "expected 400 for Transfer-Encoding, got: {}",
            resp_te
        );

        // 9) Whitespace before colon (smuggling header name) -> 400
        let resp_ws = send_raw_http(
            "POST /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length : 2\r\n\r\n{}",
            &state,
        );
        assert!(
            resp_ws.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "expected 400 for whitespace before colon, got: {}",
            resp_ws
        );

        // 10) Truncated body -> 400
        let resp_trunc = send_raw_http(
            "POST /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 50\r\n\r\n{}",
            &state,
        );
        assert!(
            resp_trunc.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "expected 400 for truncated body, got: {}",
            resp_trunc
        );
    }

    #[test]
    fn cors_never_emits_wildcard_blocks_evil_and_allows_explicit_origins() {
        let state = ServerState::new_secure(None, None, 0.5);

        // Evil origin -> NO Access-Control-Allow-Origin, never '*'
        let resp_evil = send_raw_http(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\n\r\n",
            &state,
        );
        assert!(resp_evil.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(!resp_evil.contains("Access-Control-Allow-Origin"));
        assert!(!resp_evil.contains("Access-Control-Allow-Origin: *"));
        assert!(resp_evil.contains("Vary: Origin\r\n"));

        // Prefix/subdomain spoof -> blocked
        let resp_spoof = send_raw_http(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://ecbyts.com.evil.example\r\n\r\n",
            &state,
        );
        assert!(!resp_spoof.contains("Access-Control-Allow-Origin"));

        // Wildcard Origin header -> blocked
        let resp_star_hdr = send_raw_http(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: *\r\n\r\n",
            &state,
        );
        assert!(!resp_star_hdr.contains("Access-Control-Allow-Origin"));

        // Allowed explicit origin https://ecbyts.com -> echoed + Vary: Origin
        let resp_ok = send_raw_http(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://ecbyts.com\r\n\r\n",
            &state,
        );
        assert!(resp_ok.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp_ok.contains("Access-Control-Allow-Origin: https://ecbyts.com\r\n"));
        assert!(resp_ok.contains("Vary: Origin\r\n"));
        assert!(!resp_ok.contains("Access-Control-Allow-Origin: *"));

        // Allowed localhost dev origin -> echoed
        let resp_local = send_raw_http(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1:4173\r\n\r\n",
            &state,
        );
        assert!(resp_local.contains("Access-Control-Allow-Origin: http://127.0.0.1:4173\r\n"));
        assert!(resp_local.contains("Vary: Origin\r\n"));

        // Even if config string includes '*', parser strips it and never emits '*'
        let parsed = parse_cors_allowed_origins("*, https://ecbyts.com/, invalid-origin");
        assert_eq!(parsed, vec!["https://ecbyts.com".to_string()]);
        assert_eq!(
            resolve_cors_origin(Some("https://evil.example"), &parsed),
            None
        );
        assert_eq!(
            resolve_cors_origin(Some("https://ecbyts.com"), &parsed),
            Some("https://ecbyts.com")
        );

        // OPTIONS preflight: evil -> 403, allowed -> 204 with ACAO + Vary
        let preflight_evil = send_raw_http(
            "OPTIONS /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\n\r\n",
            &state,
        );
        assert!(preflight_evil.starts_with("HTTP/1.1 403 Forbidden\r\n"));
        assert!(!preflight_evil.contains("Access-Control-Allow-Origin"));

        let preflight_ok = send_raw_http(
            "OPTIONS /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://ecbyts.com\r\n\r\n",
            &state,
        );
        assert!(preflight_ok.starts_with("HTTP/1.1 204 No Content\r\n"));
        assert!(preflight_ok.contains("Access-Control-Allow-Origin: https://ecbyts.com\r\n"));
        assert!(preflight_ok.contains("Vary: Origin\r\n"));
    }

    #[test]
    fn health_never_leaks_directory_paths_returns_basename_only() {
        let drive_e_prefix = format!("{}:\\", 'E');
        let cases = [
            "C:\\private\\models\\a10_demo.ecbtq4".to_string(),
            "/home/operator/weights/a10_demo.ecbtq4".to_string(),
            format!("{}weights\\sub\\a10_demo.ecbtq4", drive_e_prefix),
        ];
        let fake_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

        for raw_path in &cases {
            let state = ServerState::new_secure(
                Some((raw_path.clone(), 206_000_000, 128.5, fake_sha.to_string())),
                None,
                0.5,
            );
            let (code, _, json) = handle_request("GET", "/health", "", &state);
            assert_eq!(code, 200);
            let rendered = json.to_json_string();
            assert!(!rendered.contains("C:\\"), "leaked C: drive: {}", rendered);
            assert!(
                !rendered.contains("/home/"),
                "leaked /home/ path: {}",
                rendered
            );
            assert!(
                !rendered.contains(&drive_e_prefix),
                "leaked drive prefix: {}",
                rendered
            );
            assert!(
                !rendered.contains("\"path\""),
                "health must not expose raw path field: {}",
                rendered
            );
            assert!(!rendered.contains("private"));
            assert!(!rendered.contains("operator"));
            assert!(!rendered.contains("weights"));

            assert_eq!(json.get("model_loaded").unwrap().as_bool(), Some(true));
            let model = json.get("model").unwrap();
            assert_eq!(model.get("loaded").unwrap().as_bool(), Some(true));
            assert_eq!(model.get("model_loaded").unwrap().as_bool(), Some(true));
            assert_eq!(
                model.get("basename").unwrap().as_str(),
                Some("a10_demo.ecbtq4")
            );
            assert_eq!(model.get("sha256").unwrap().as_str(), Some(fake_sha));
        }
    }

    #[test]
    fn bench_disabled_by_default_and_bearer_token_constant_time_auth() {
        // 1) Default state: /bench MUST return 403 Forbidden for both GET and POST
        let default_state = ServerState::new_secure(None, None, 0.5);
        assert!(!default_state.enable_bench);
        let (c_get, _, j_get) = handle_request("GET", "/bench", "", &default_state);
        assert_eq!(c_get, 403);
        assert_eq!(j_get.get("ok").unwrap().as_bool(), Some(false));

        let (c_post, _, j_post) = handle_request("POST", "/bench", "", &default_state);
        assert_eq!(c_post, 403);
        assert_eq!(j_post.get("ok").unwrap().as_bool(), Some(false));

        // 2) Constant-time comparison correctness
        assert!(constant_time_eq(b"demo-token-42", b"demo-token-42"));
        assert!(!constant_time_eq(b"demo-token-42", b"demo-token-43"));
        assert!(!constant_time_eq(b"demo-token-42", b"demo-token-420"));
        assert!(constant_time_eq(b"", b""));

        // 3) Optional Bearer token protects /bench (when enabled), /v1/*, /verify, /captrace
        let mut protected_state = ServerState::new_secure(None, None, 0.5);
        protected_state.enable_bench = true;
        protected_state.server_token = Some("runtime-local-token-9876".to_string());

        // /health remains accessible without token
        let (ch, _, _) = handle_request_with_auth("GET", "/health", "", None, &protected_state);
        assert_eq!(ch, 200);

        // /bench without token -> 401
        let (cb_no, _, _) = handle_request_with_auth("GET", "/bench", "", None, &protected_state);
        assert_eq!(cb_no, 401);

        // /bench with wrong token -> 401
        let (cb_bad, _, _) = handle_request_with_auth(
            "GET",
            "/bench",
            "",
            Some("Bearer wrong-token"),
            &protected_state,
        );
        assert_eq!(cb_bad, 401);

        // /v1/* without token -> 401
        let (cv1_no, _, _) = handle_request_with_auth(
            "POST",
            "/v1/chat/completions",
            "{}",
            None,
            &protected_state,
        );
        assert_eq!(cv1_no, 401);

        // /v1/* with valid token -> passes auth gate (not 401)
        let (cv1_ok, _, _) = handle_request_with_auth(
            "POST",
            "/v1/chat/completions",
            "{}",
            Some("Bearer runtime-local-token-9876"),
            &protected_state,
        );
        assert_ne!(cv1_ok, 401);

        // /verify without token -> 401; with valid token -> 200
        let (cv_no, _, _) = handle_request_with_auth(
            "POST",
            "/verify",
            r#"{"query":"Resolva 2x = 10"}"#,
            None,
            &protected_state,
        );
        assert_eq!(cv_no, 401);

        let (cv_ok, _, jv_ok) = handle_request_with_auth(
            "POST",
            "/verify",
            r#"{"query":"Resolva 2x = 10"}"#,
            Some("Bearer runtime-local-token-9876"),
            &protected_state,
        );
        assert_eq!(cv_ok, 200);
        assert_eq!(jv_ok.get("provenance").unwrap().as_str(), Some("CHECKED"));

        // Wire check for 401 WWW-Authenticate header
        let wire_401 = send_raw_http(
            "GET /bench HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            &protected_state,
        );
        assert!(wire_401.starts_with("HTTP/1.1 401 Unauthorized\r\n"));
        assert!(wire_401.contains("WWW-Authenticate: Bearer\r\n"));
    }

    #[test]
    fn tcp_loopback_end_to_end_hardening() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");

        let server_handle = thread::spawn(move || {
            let state = ServerState::new_secure(
                Some((
                    "/home/local/models/mini_a10.ecbtq4".to_string(),
                    1024,
                    0.25,
                    "abcdef0123456789".to_string(),
                )),
                None,
                0.5,
            );
            for _ in 0..5 {
                if let Ok((mut stream, _)) = listener.accept() {
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                    handle_connection(&mut stream, &state);
                }
            }
        });

        let send_tcp = |req: &str| -> String {
            let mut client = TcpStream::connect(addr).expect("connect loopback");
            client
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("set timeout");
            client.write_all(req.as_bytes()).expect("write request");
            let mut resp = String::new();
            client.read_to_string(&mut resp).expect("read response");
            resp
        };

        let r1 = send_tcp(
            "POST /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 18446744073709551615\r\n\r\n",
        );
        assert!(r1.starts_with("HTTP/1.1 413 Payload Too Large\r\n"));

        let r2 = send_tcp(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\n\r\n",
        );
        assert!(r2.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(!r2.contains("Access-Control-Allow-Origin"));
        assert!(!r2.contains("/home/"));
        assert!(r2.contains("\"basename\":\"mini_a10.ecbtq4\""));

        let r3 = send_tcp(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://ecbyts.com\r\n\r\n",
        );
        assert!(r3.contains("Access-Control-Allow-Origin: https://ecbyts.com\r\n"));
        assert!(r3.contains("Vary: Origin\r\n"));

        let r4 = send_tcp("GET /bench HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert!(r4.starts_with("HTTP/1.1 403 Forbidden\r\n"));

        let post_body = r#"{"query":"Resolva 4x - 8 = 12"}"#;
        let r5 = send_tcp(&format!(
            "POST /verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            post_body.len(),
            post_body
        ));
        assert!(r5.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(r5.contains("\"provenance\":\"CHECKED\""));

        server_handle.join().expect("server thread join");
    }
}
