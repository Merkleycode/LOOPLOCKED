use crate::config::Config;
use crate::detect::{evaluate_turn_with_allowlist, fingerprint_payload_for_route, ProviderRoute};
use crate::store::SessionStore;
use crate::telemetry::TelemetryEmitter;
use crate::types::{BreakerStage, InterventionEvent, InterventionStage, Mode};
use bytes::Bytes;
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full};
use hyper::body::{Body, Frame, Incoming, SizeHint};
use hyper::header::{CONNECTION, CONTENT_LENGTH, CONTENT_TYPE, HOST};
use hyper::{Method, Request, Response, StatusCode, Uri};
use hyper_util::client::legacy::{connect::HttpConnector, Client};
use hyper_util::rt::TokioExecutor;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

pub type ProxyBody = BoxBody<Bytes, hyper::Error>;

fn full_body(bytes: Bytes) -> ProxyBody {
    Full::new(bytes)
        .map_err(|never| match never {})
        .boxed()
}

/// Streams already-read prefix bytes followed seamlessly by the remaining `Incoming` body,
/// used for fail-open passthrough when a chunked request exceeds `max_body_bytes`.
struct PrefixChainBody {
    prefix: Option<Bytes>,
    rest: Incoming,
}

impl Body for PrefixChainBody {
    type Data = Bytes;
    type Error = hyper::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        if let Some(chunk) = self.prefix.take() {
            if !chunk.is_empty() {
                return Poll::Ready(Some(Ok(Frame::data(chunk))));
            }
        }
        Pin::new(&mut self.rest).poll_frame(cx)
    }

    fn size_hint(&self) -> SizeHint {
        let mut hint = self.rest.size_hint();
        if let Some(prefix) = &self.prefix {
            let extra = prefix.len() as u64;
            let lower = hint.lower().saturating_add(extra);
            hint.set_lower(lower);
            if let Some(upper) = hint.upper() {
                hint.set_upper(upper.saturating_add(extra));
            }
        }
        hint
    }
}

fn is_sse_content_type(headers: &hyper::HeaderMap) -> bool {
    headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_ascii_lowercase().contains("text/event-stream"))
        .unwrap_or(false)
}

fn parse_content_length(headers: &hyper::HeaderMap) -> Option<usize> {
    headers
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<usize>().ok())
}

const CORRECTIVE_SYSTEM_MSG: &str = "LOOPGUARD INTERVENTION: A repeating request/tool-call loop was detected in this session. Stop repeating the previous action, reassess your plan, and produce a new approach or final answer.";

pub struct ProxyState {
    pub config: Config,
    pub store: Arc<SessionStore>,
    pub telemetry: TelemetryEmitter,
    pub client: Client<HttpConnector, ProxyBody>,
    pub ast_fallbacks: AtomicU64,
    pub bypassed_missing_session: AtomicU64,
    pub malformed_json_passthroughs: AtomicU64,
    pub upstream_errors: AtomicU64,
    pub oversized_body_passthroughs: AtomicU64,
}

impl ProxyState {
    pub fn new(config: Config, store: Arc<SessionStore>, telemetry: TelemetryEmitter) -> Self {
        let client = Client::builder(TokioExecutor::new()).build(HttpConnector::new());
        Self {
            config,
            store,
            telemetry,
            client,
            ast_fallbacks: AtomicU64::new(0),
            bypassed_missing_session: AtomicU64::new(0),
            malformed_json_passthroughs: AtomicU64::new(0),
            upstream_errors: AtomicU64::new(0),
            oversized_body_passthroughs: AtomicU64::new(0),
        }
    }
}

/// Extracts `session_id` from `X-Session-Id` header or JSON body field `session_id`.
pub fn extract_session_id(headers: &hyper::HeaderMap, parsed: Option<&Value>) -> Option<String> {
    if let Some(hv) = headers.get("x-session-id") {
        if let Ok(s) = hv.to_str() {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    parsed
        .and_then(|v| v.get("session_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

/// Injects a corrective system instruction placed according to the provider route.
/// Never injects `temperature`, `top_p`, or `top_k` (guards F8_ANTHROPIC_DEPRECATED_PARAM_400).
pub fn inject_system_message_for_route(mut payload: Value, route: ProviderRoute) -> Option<Bytes> {
    match route {
        ProviderRoute::OpenAiChat => {
            let msg = json!({
                "role": "system",
                "content": CORRECTIVE_SYSTEM_MSG
            });
            if let Some(messages) = payload.get_mut("messages").and_then(Value::as_array_mut) {
                messages.push(msg);
            } else {
                let obj = payload.as_object_mut()?;
                obj.insert("messages".to_string(), Value::Array(vec![msg]));
            }
        }
        ProviderRoute::OpenAiResponses => {
            let obj = payload.as_object_mut()?;
            match obj.get_mut("instructions") {
                Some(Value::String(existing)) => {
                    if !existing.is_empty() {
                        existing.push_str("\n\n");
                    }
                    existing.push_str(CORRECTIVE_SYSTEM_MSG);
                }
                _ => {
                    obj.insert(
                        "instructions".to_string(),
                        Value::String(CORRECTIVE_SYSTEM_MSG.to_string()),
                    );
                }
            }
        }
        ProviderRoute::AnthropicMessages => {
            let obj = payload.as_object_mut()?;
            match obj.get_mut("system") {
                Some(Value::String(existing)) => {
                    if !existing.is_empty() {
                        existing.push_str("\n\n");
                    }
                    existing.push_str(CORRECTIVE_SYSTEM_MSG);
                }
                Some(Value::Array(blocks)) => {
                    blocks.push(json!({
                        "type": "text",
                        "text": CORRECTIVE_SYSTEM_MSG
                    }));
                }
                _ => {
                    obj.insert(
                        "system".to_string(),
                        Value::String(CORRECTIVE_SYSTEM_MSG.to_string()),
                    );
                }
            }
        }
    }
    serde_json::to_vec(&payload).ok().map(Bytes::from)
}

/// Backwards-compatible Stage 1 system message injector for OpenAI Chat payloads.
pub fn inject_system_message(payload: Value) -> Option<Bytes> {
    inject_system_message_for_route(payload, ProviderRoute::OpenAiChat)
}

fn build_upstream_uri(upstream_base: &str, req_uri: &Uri) -> Result<Uri, String> {
    let path_and_query = req_uri
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/");
    let full = format!("{upstream_base}{path_and_query}");
    full.parse::<Uri>()
        .map_err(|e| format!("invalid upstream URI '{full}': {e}"))
}

fn healthz_response(state: &ProxyState) -> Response<ProxyBody> {
    let mode = match state.config.mode {
        Mode::Shadow => "shadow",
        Mode::Active => "active",
    };
    let payload = json!({
        "status": "ok",
        "mode": mode,
        "counters": {
            "dropped_events": state.telemetry.dropped_count(),
            "evictions": state.store.evictions(),
            "expirations": state.store.expirations(),
            "ast_fallbacks": state.ast_fallbacks.load(Ordering::Relaxed),
            "bypassed_missing_session": state.bypassed_missing_session.load(Ordering::Relaxed),
            "malformed_json_passthroughs": state.malformed_json_passthroughs.load(Ordering::Relaxed),
            "upstream_errors": state.upstream_errors.load(Ordering::Relaxed),
            "oversized_body_passthroughs": state.oversized_body_passthroughs.load(Ordering::Relaxed)
        }
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, "application/json")
        .body(full_body(Bytes::from(payload.to_string())))
        .unwrap_or_else(|_| Response::new(full_body(Bytes::from_static(b"{\"status\":\"ok\"}"))))
}

async fn forward_request(
    state: &ProxyState,
    method: Method,
    uri: &Uri,
    orig_headers: &hyper::HeaderMap,
    body: ProxyBody,
    explicit_content_length: Option<usize>,
) -> Result<Response<ProxyBody>, Response<ProxyBody>> {
    let upstream_uri = match build_upstream_uri(&state.config.upstream, uri) {
        Ok(u) => u,
        Err(msg) => {
            return Err(Response::builder()
                .status(StatusCode::BAD_GATEWAY)
                .header(CONTENT_TYPE, "application/json")
                .body(full_body(Bytes::from(
                    json!({ "error": msg }).to_string(),
                )))
                .unwrap_or_else(|_| Response::new(full_body(Bytes::from_static(b"bad gateway")))));
        }
    };

    let mut builder = Request::builder().method(method).uri(&upstream_uri);
    for (k, v) in orig_headers {
        if k == HOST || k == CONTENT_LENGTH {
            continue;
        }
        builder = builder.header(k, v);
    }
    if let Some(len) = explicit_content_length {
        builder = builder.header(CONTENT_LENGTH, len);
    }

    let out_req = match builder.body(body) {
        Ok(r) => r,
        Err(e) => {
            return Err(Response::builder()
                .status(StatusCode::BAD_GATEWAY)
                .body(full_body(Bytes::from(format!("request build error: {e}"))))
                .unwrap_or_else(|_| Response::new(full_body(Bytes::from_static(b"bad gateway")))));
        }
    };

    match state.client.request(out_req).await {
        Ok(resp) => {
            let status = resp.status();
            let headers = resp.headers().clone();

            // Stream `text/event-stream` responses directly without buffering via .collect().await
            // to preserve low time-to-first-token (TTFT).
            if is_sse_content_type(&headers) {
                let mut out = Response::builder().status(status);
                for (k, v) in &headers {
                    if k == CONTENT_LENGTH {
                        continue;
                    }
                    out = out.header(k, v);
                }
                let built = out
                    .body(resp.into_body().boxed())
                    .unwrap_or_else(|_| Response::new(full_body(Bytes::new())));
                return if status.is_server_error() || status.is_client_error() {
                    state.upstream_errors.fetch_add(1, Ordering::Relaxed);
                    Err(built)
                } else {
                    Ok(built)
                };
            }

            // Fail open on oversized non-SSE upstream responses by streaming straight through.
            if let Some(resp_len) = parse_content_length(&headers) {
                if resp_len > state.config.max_body_bytes {
                    let mut out = Response::builder().status(status);
                    for (k, v) in &headers {
                        out = out.header(k, v);
                    }
                    let built = out
                        .body(resp.into_body().boxed())
                        .unwrap_or_else(|_| Response::new(full_body(Bytes::new())));
                    return if status.is_server_error() || status.is_client_error() {
                        state.upstream_errors.fetch_add(1, Ordering::Relaxed);
                        Err(built)
                    } else {
                        Ok(built)
                    };
                }
            }

            // Standard non-SSE JSON response within size cap: buffer body.
            let bytes = match resp.into_body().collect().await {
                Ok(c) => c.to_bytes(),
                Err(e) => {
                    state.upstream_errors.fetch_add(1, Ordering::Relaxed);
                    return Err(Response::builder()
                        .status(StatusCode::BAD_GATEWAY)
                        .body(full_body(Bytes::from(format!("upstream read error: {e}"))))
                        .unwrap_or_else(|_| {
                            Response::new(full_body(Bytes::from_static(b"upstream read error")))
                        }));
                }
            };

            let mut out = Response::builder().status(status);
            for (k, v) in &headers {
                if k == CONTENT_LENGTH {
                    continue;
                }
                out = out.header(k, v);
            }
            out = out.header(CONTENT_LENGTH, bytes.len());
            let built = out
                .body(full_body(bytes))
                .unwrap_or_else(|_| Response::new(full_body(Bytes::new())));
            if status.is_server_error() || status.is_client_error() {
                state.upstream_errors.fetch_add(1, Ordering::Relaxed);
                Err(built)
            } else {
                Ok(built)
            }
        }
        Err(e) => {
            state.upstream_errors.fetch_add(1, Ordering::Relaxed);
            Err(Response::builder()
                .status(StatusCode::BAD_GATEWAY)
                .header(CONTENT_TYPE, "application/json")
                .body(full_body(Bytes::from(
                    json!({ "error": format!("upstream error: {e}") }).to_string(),
                )))
                .unwrap_or_else(|_| Response::new(full_body(Bytes::from_static(b"upstream error")))))
        }
    }
}

pub async fn handle_request(
    req: Request<Incoming>,
    state: Arc<ProxyState>,
) -> Result<Response<ProxyBody>, Infallible> {
    let start = Instant::now();
    let (parts, mut body) = req.into_parts();

    // Lightweight operational health & atomic-counter endpoint (bypasses detection & upstream).
    if parts.method == Method::GET && parts.uri.path() == "/healthz" {
        return Ok(healthz_response(&state));
    }

    // F7_DOUBLE_V1_PATH warning (e.g. client base URL ended in /v1 and SDK appended /v1/messages).
    let path = parts.uri.path();
    if path.starts_with("/v1/v1/") {
        eprintln!("loopguard warning [F7_DOUBLE_V1_PATH]: double /v1 prefix detected on '{path}'");
    }
    let route = ProviderRoute::from_path(path);

    // Fail-open fast path when Content-Length exceeds the configured body cap (1-2 MB default: 2 MB).
    if let Some(len) = parse_content_length(&parts.headers) {
        if len > state.config.max_body_bytes {
            state
                .oversized_body_passthroughs
                .fetch_add(1, Ordering::Relaxed);
            let res = forward_request(
                &state,
                parts.method,
                &parts.uri,
                &parts.headers,
                body.boxed(),
                Some(len),
            )
            .await
            .unwrap_or_else(|e| e);
            return Ok(res);
        }
    }

    // Bounded frame accumulation for requests within `max_body_bytes`.
    // If a chunked request exceeds the cap mid-stream, chain the prefix + remainder and fail open.
    let max_bytes = state.config.max_body_bytes;
    let mut buf = Vec::new();
    while let Some(frame_res) = body.frame().await {
        match frame_res {
            Ok(frame) => {
                if let Ok(data) = frame.into_data() {
                    if buf.len().saturating_add(data.len()) > max_bytes {
                        state
                            .oversized_body_passthroughs
                            .fetch_add(1, Ordering::Relaxed);
                        buf.extend_from_slice(&data);
                        let chained = PrefixChainBody {
                            prefix: Some(Bytes::from(buf)),
                            rest: body,
                        }
                        .boxed();
                        let res = forward_request(
                            &state,
                            parts.method,
                            &parts.uri,
                            &parts.headers,
                            chained,
                            None,
                        )
                        .await
                        .unwrap_or_else(|e| e);
                        return Ok(res);
                    }
                    buf.extend_from_slice(&data);
                }
            }
            Err(_) => {
                return Ok(Response::builder()
                    .status(StatusCode::BAD_REQUEST)
                    .body(full_body(Bytes::from_static(b"failed to read request body")))
                    .unwrap_or_else(|_| Response::new(full_body(Bytes::new()))));
            }
        }
    }
    let raw_bytes = Bytes::from(buf);

    // Parse JSON payload; on malformed JSON -> F2_MALFORMED_JSON fail-open passthrough.
    let parsed_json: Option<Value> = if raw_bytes.is_empty() {
        None
    } else {
        match serde_json::from_slice(&raw_bytes) {
            Ok(v) => Some(v),
            Err(_) => {
                state
                    .malformed_json_passthroughs
                    .fetch_add(1, Ordering::Relaxed);
                let len = raw_bytes.len();
                let res = forward_request(
                    &state,
                    parts.method,
                    &parts.uri,
                    &parts.headers,
                    full_body(raw_bytes),
                    Some(len),
                )
                .await
                .unwrap_or_else(|e| e);
                return Ok(res);
            }
        }
    };

    // F1_MISSING_SESSION_ID: bypass state tracking, passthrough.
    let Some(session_id) = extract_session_id(&parts.headers, parsed_json.as_ref()) else {
        state
            .bypassed_missing_session
            .fetch_add(1, Ordering::Relaxed);
        let len = raw_bytes.len();
        let res = forward_request(
            &state,
            parts.method,
            &parts.uri,
            &parts.headers,
            full_body(raw_bytes),
            Some(len),
        )
        .await
        .unwrap_or_else(|e| e);
        return Ok(res);
    };

    let Some(payload_val) = parsed_json else {
        let len = raw_bytes.len();
        let res = forward_request(
            &state,
            parts.method,
            &parts.uri,
            &parts.headers,
            full_body(raw_bytes),
            Some(len),
        )
        .await
        .unwrap_or_else(|e| e);
        return Ok(res);
    };

    // Deterministic detection pipeline (hot path).
    let (fp, ast_fb) = fingerprint_payload_for_route(&payload_val, route);
    if ast_fb > 0 {
        state.ast_fallbacks.fetch_add(ast_fb, Ordering::Relaxed);
    }

    let now = Instant::now();
    let current = state.store.snapshot(&session_id, now);
    let trigger = evaluate_turn_with_allowlist(&current, &fp, state.config.simhash_threshold, &state.config.tool_allowlist);
    let model = payload_val.get("model").and_then(Value::as_str);

    // No loop detected: forward upstream and commit Clean state only on upstream success (F6).
    let Some(trigger_kind) = trigger else {
        let len = raw_bytes.len();
        return match forward_request(
            &state,
            parts.method,
            &parts.uri,
            &parts.headers,
            full_body(raw_bytes),
            Some(len),
        )
        .await
        {
            Ok(resp) => {
                state
                    .store
                    .commit(&session_id, fp, BreakerStage::Clean, now);
                Ok(resp)
            }
            Err(err_resp) => Ok(err_resp),
        };
    };

    // Loop detected! Decide action strictly by Mode + current BreakerStage.
    match state.config.mode {
        Mode::Shadow => {
            // Mandatory invariant: NEVER mutate payloads or drop connections in Shadow Mode.
            let overhead_us = start.elapsed().as_micros() as u64;
            let (tokens_saved, cost_saved_usd) = state.telemetry.calculate_savings(
                model,
                Some(&payload_val),
                raw_bytes.len(),
            );
            state.telemetry.emit(InterventionEvent {
                session_id: session_id.clone(),
                mode: Mode::Shadow,
                stage: InterventionStage::ShadowDetect,
                trigger: trigger_kind,
                tokens_saved,
                cost_saved_usd,
                proxy_overhead_us: overhead_us,
            });
            let len = raw_bytes.len();
            match forward_request(
                &state,
                parts.method,
                &parts.uri,
                &parts.headers,
                full_body(raw_bytes),
                Some(len),
            )
            .await
            {
                Ok(resp) => {
                    state
                        .store
                        .commit(&session_id, fp, BreakerStage::Clean, now);
                    Ok(resp)
                }
                Err(err_resp) => Ok(err_resp),
            }
        }
        Mode::Active => match current.breaker_stage {
            BreakerStage::Clean => {
                // Stage 1: Inject corrective system message and forward upstream.
                let mutated =
                    inject_system_message_for_route(payload_val.clone(), route).unwrap_or_else(|| raw_bytes.clone());
                let mutated_len = mutated.len();
                let overhead_us = start.elapsed().as_micros() as u64;
                let (tokens_saved, cost_saved_usd) = state.telemetry.calculate_savings(
                    model,
                    Some(&payload_val),
                    raw_bytes.len(),
                );
                match forward_request(
                    &state,
                    parts.method,
                    &parts.uri,
                    &parts.headers,
                    full_body(mutated),
                    Some(mutated_len),
                )
                .await
                {
                    Ok(resp) => {
                        state
                            .store
                            .commit(&session_id, fp, BreakerStage::Stage1Injected, now);
                        state.telemetry.emit(InterventionEvent {
                            session_id,
                            mode: Mode::Active,
                            stage: InterventionStage::Stage1,
                            trigger: trigger_kind,
                            tokens_saved,
                            cost_saved_usd,
                            proxy_overhead_us: overhead_us,
                        });
                        Ok(resp)
                    }
                    Err(err_resp) => Ok(err_resp), // F6_UPSTREAM_ERR: do not increment loop state
                }
            }
            BreakerStage::Stage1Injected | BreakerStage::Stage2Cut => {
                // Stage 2: Hard connection cut without calling upstream.
                let overhead_us = start.elapsed().as_micros() as u64;
                let (tokens_saved, cost_saved_usd) = state.telemetry.calculate_savings(
                    model,
                    Some(&payload_val),
                    raw_bytes.len(),
                );
                state
                    .store
                    .commit(&session_id, fp, BreakerStage::Stage2Cut, now);
                state.telemetry.emit(InterventionEvent {
                    session_id,
                    mode: Mode::Active,
                    stage: InterventionStage::Stage2,
                    trigger: trigger_kind,
                    tokens_saved,
                    cost_saved_usd,
                    proxy_overhead_us: overhead_us,
                });
                Ok(Response::builder()
                    .status(StatusCode::TOO_MANY_REQUESTS)
                    .header(CONTENT_TYPE, "application/json")
                    .header(CONNECTION, "close")
                    .body(full_body(Bytes::from(
                        json!({
                            "error": {
                                "type": "loop_breaker_stage2_cut",
                                "message": "Persistent AI loop detected; connection terminated by LoopGuard.",
                                "trigger": format!("{trigger_kind:?}")
                            }
                        })
                        .to_string(),
                    )))
                    .unwrap_or_else(|_| Response::new(full_body(Bytes::new()))))
            }
        },
    }
}
