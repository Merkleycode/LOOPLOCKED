use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::client::legacy::{connect::HttpConnector, Client};
use hyper_util::rt::{TokioExecutor, TokioIo};
use looplocked::config::{Config, PricingTable};
use looplocked::detect::{
    canonical_json_hash, evaluate_turn, fingerprint_payload, hamming_distance, hash_code_block_ast,
    text_simhash,
};
use looplocked::proxy::{handle_request, ProxyState};
use looplocked::store::SessionStore;
use looplocked::telemetry::TelemetryEmitter;
use looplocked::types::{
    BreakerStage, InterventionEvent, InterventionStage, Mode, SessionState, TriggerKind,
};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;

struct MockUpstream {
    addr: SocketAddr,
    received_bodies: Arc<Mutex<Vec<Bytes>>>,
    call_count: Arc<AtomicU64>,
    force_status: Arc<Mutex<StatusCode>>,
}

async fn spawn_mock_upstream() -> MockUpstream {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let received_bodies: Arc<Mutex<Vec<Bytes>>> = Arc::new(Mutex::new(Vec::new()));
    let call_count = Arc::new(AtomicU64::new(0));
    let force_status = Arc::new(Mutex::new(StatusCode::OK));

    let rb = Arc::clone(&received_bodies);
    let cc = Arc::clone(&call_count);
    let fs = Arc::clone(&force_status);

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            let rb = Arc::clone(&rb);
            let cc = Arc::clone(&cc);
            let fs = Arc::clone(&fs);
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<Incoming>| {
                    let rb = Arc::clone(&rb);
                    let cc = Arc::clone(&cc);
                    let fs = Arc::clone(&fs);
                    async move {
                        let bytes = req.into_body().collect().await.unwrap().to_bytes();
                        rb.lock().unwrap().push(bytes);
                        cc.fetch_add(1, Ordering::SeqCst);
                        let status = *fs.lock().unwrap();
                        Ok::<_, Infallible>(
                            Response::builder()
                                .status(status)
                                .header("content-type", "application/json")
                                .body(Full::new(Bytes::from_static(
                                    br#"{"id":"chatcmpl-test","usage":{"prompt_tokens":100,"completion_tokens":50}}"#,
                                )))
                                .unwrap(),
                        )
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    MockUpstream {
        addr,
        received_bodies,
        call_count,
        force_status,
    }
}

async fn spawn_proxy(
    upstream_addr: SocketAddr,
    mode: Mode,
    max_sessions: usize,
    channel_cap: usize,
) -> (
    SocketAddr,
    Arc<ProxyState>,
    tokio::sync::mpsc::Receiver<InterventionEvent>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let cfg = Config {
        listen: addr,
        upstream: format!("http://{upstream_addr}"),
        mode,
        max_sessions,
        session_ttl: Duration::from_secs(60),
        window_size: 8,
        simhash_threshold: 6,
        otlp_endpoint: None,
        pricing_config: None,
        telemetry_channel_cap: channel_cap,
        max_body_bytes: 2 * 1024 * 1024,
        tool_allowlist: Vec::new(),
    };
    let pricing = Arc::new(PricingTable::default());
    let store = Arc::new(SessionStore::new(cfg.max_sessions, cfg.session_ttl, cfg.window_size));
    let (telemetry, rx) = TelemetryEmitter::new_detached(channel_cap, pricing);
    let state = Arc::new(ProxyState::new(cfg, store, telemetry));

    let st = Arc::clone(&state);
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            let st = Arc::clone(&st);
            tokio::spawn(async move {
                let svc = service_fn(move |req| {
                    let st = Arc::clone(&st);
                    handle_request(req, st)
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    (addr, state, rx)
}

async fn send_post(
    proxy_addr: SocketAddr,
    session_id: Option<&str>,
    body: Bytes,
) -> (StatusCode, Option<String>, Bytes) {
    let client: Client<HttpConnector, Full<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("content-type", "application/json");
    if let Some(sid) = session_id {
        builder = builder.header("x-session-id", sid);
    }
    let req = builder.body(Full::new(body)).unwrap();
    let resp = client.request(req).await.unwrap();
    let status = resp.status();
    let conn = resp
        .headers()
        .get("connection")
        .and_then(|v| v.to_str().ok())
        .map(ToString::to_string);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, conn, bytes)
}

#[test]
fn default_mode_is_shadow() {
    assert_eq!(Config::default().mode, Mode::Shadow);
}

#[test]
fn canonical_hash_ignores_key_order_and_whitespace() {
    let a: Value = serde_json::from_str(
        r#"{ "model": "gpt-4o", "messages": [ { "content": "hi", "role": "user" } ] }"#,
    )
    .unwrap();
    let b: Value = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"hi"}],"model":"gpt-4o"}"#,
    )
    .unwrap();
    assert_eq!(canonical_json_hash(&a), canonical_json_hash(&b));
}

#[test]
fn canonical_hash_ignores_volatile_fields() {
    let a = json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "check status"}],
        "tools": [{"type": "function", "function": {"name": "ping"}}],
        "tool_choice": "auto",
        "request_id": "req-111",
        "timestamp": 1700000001,
        "session_id": "sess-a",
        "stream": true,
        "metadata": {"trace": "abc"}
    });
    let b = json!({
        "tool_choice": "auto",
        "tools": [{"function": {"name": "ping"}, "type": "function"}],
        "messages": [{"content": "check status", "role": "user"}],
        "model": "gpt-4o",
        "request_id": "req-999",
        "timestamp": 1999999999,
        "session_id": "sess-b",
        "stream": false,
        "metadata": {"trace": "xyz"}
    });
    assert_eq!(canonical_json_hash(&a), canonical_json_hash(&b));
}

#[test]
fn canonical_hash_sensitive_to_semantic_fields() {
    let base = json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{"type": "function", "function": {"name": "ping"}}],
        "tool_choice": "auto"
    });
    let diff_model = json!({
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{"type": "function", "function": {"name": "ping"}}],
        "tool_choice": "auto"
    });
    let diff_msg = json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "world"}],
        "tools": [{"type": "function", "function": {"name": "ping"}}],
        "tool_choice": "auto"
    });
    let diff_tools = json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{"type": "function", "function": {"name": "pong"}}],
        "tool_choice": "auto"
    });
    let diff_choice = json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{"type": "function", "function": {"name": "ping"}}],
        "tool_choice": "none"
    });
    let base_h = canonical_json_hash(&base);
    assert_ne!(base_h, canonical_json_hash(&diff_model));
    assert_ne!(base_h, canonical_json_hash(&diff_msg));
    assert_ne!(base_h, canonical_json_hash(&diff_tools));
    assert_ne!(base_h, canonical_json_hash(&diff_choice));
}

#[tokio::test]
async fn sse_streaming_passthrough_no_full_body_buffering() {
    use std::io::{Read, Write};

    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let std_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let sse_addr = std_listener.local_addr().unwrap();

    std::thread::spawn(move || {
        let (mut sock, _) = std_listener.accept().unwrap();
        let mut buf = [0u8; 4096];
        let _ = sock.read(&mut buf);
        let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n";
        sock.write_all(headers.as_bytes()).unwrap();
        let c1 = b"data: {\"chunk\":1}\n\n";
        sock.write_all(format!("{:x}\r\n", c1.len()).as_bytes()).unwrap();
        sock.write_all(c1).unwrap();
        sock.write_all(b"\r\n").unwrap();
        sock.flush().unwrap();

        // Wait until the client has already received chunk 1 before sending chunk 2!
        let _ = rx.recv_timeout(Duration::from_secs(3));

        let c2 = b"data: [DONE]\n\n";
        sock.write_all(format!("{:x}\r\n", c2.len()).as_bytes()).unwrap();
        sock.write_all(c2).unwrap();
        sock.write_all(b"\r\n0\r\n\r\n").unwrap();
        sock.flush().unwrap();
    });

    let (proxy_addr, _state, _rx) = spawn_proxy(sse_addr, Mode::Shadow, 100, 64).await;
    let client: Client<HttpConnector, Full<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let req = Request::builder()
        .method(Method::POST)
        .uri(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("content-type", "application/json")
        .header("x-session-id", "sess-sse-1")
        .body(Full::new(Bytes::from_static(
            br#"{"model":"gpt-4o","stream":true,"messages":[{"role":"user","content":"stream me"}]}"#,
        )))
        .unwrap();

    let mut resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let ct = resp.headers().get("content-type").unwrap().to_str().unwrap();
    assert!(ct.contains("text/event-stream"));

    // Must receive chunk 1 BEFORE chunk 2 is even released by upstream.
    let first = tokio::time::timeout(Duration::from_secs(2), resp.body_mut().frame())
        .await
        .expect("timed out waiting for first SSE chunk (proxy buffered full body!)")
        .expect("stream ended prematurely")
        .unwrap()
        .into_data()
        .unwrap();
    assert!(String::from_utf8_lossy(&first).contains("\"chunk\":1"));

    tx.send(()).unwrap();

    let rest = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(String::from_utf8_lossy(&rest).contains("[DONE]"));
}

#[tokio::test]
async fn otlp_exporter_drains_queued_events_on_shutdown() {
    let otlp_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let otlp_addr = otlp_listener.local_addr().unwrap();
    let received = Arc::new(AtomicU64::new(0));
    let rec_srv = Arc::clone(&received);

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = otlp_listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            let rec_srv = Arc::clone(&rec_srv);
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<Incoming>| {
                    let rec_srv = Arc::clone(&rec_srv);
                    async move {
                        let _ = req.into_body().collect().await;
                        rec_srv.fetch_add(1, Ordering::SeqCst);
                        Ok::<_, Infallible>(Response::new(Full::new(Bytes::new())))
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    let pricing = Arc::new(PricingTable::default());
    let (emitter, handle) =
        TelemetryEmitter::new(16, Some(format!("http://{otlp_addr}/v1/logs")), pricing);
    for i in 0..3 {
        assert!(emitter.emit(InterventionEvent {
            session_id: format!("drain-{i}"),
            mode: Mode::Shadow,
            stage: InterventionStage::ShadowDetect,
            trigger: TriggerKind::Canonical,
            tokens_saved: 50,
            cost_saved_usd: 0.0002,
            proxy_overhead_us: 10,
        }));
    }
    drop(emitter);
    tokio::time::timeout(Duration::from_secs(3), handle)
        .await
        .expect("exporter did not finish draining")
        .unwrap();
    assert_eq!(received.load(Ordering::SeqCst), 3);
}

#[test]
fn ast_hash_normalizes_identifiers_and_comments() {
    let code1 = "fn foo(x: i32) { // comment A\n  let temp = x + 1;\n  return temp;\n}";
    let code2 = "fn bar(val: i32) { /* comment B */ let result = val + 2; return result; }";
    let (h1, err1) = hash_code_block_ast(code1);
    let (h2, err2) = hash_code_block_ast(code2);
    assert!(!err1);
    assert!(!err2);
    assert_eq!(h1, h2);
}

#[test]
fn f3_ast_parse_err_falls_back_to_token_hash() {
    let broken = "fn broken(x { let y = \"unterminated";
    let (h, used_fallback) = hash_code_block_ast(broken);
    assert!(used_fallback);
    assert_ne!(h, 0);
}

#[test]
fn simhash_detects_near_duplicate_text() {
    let t1 = "Please carefully analyze the database query latency spike observed in production cluster alpha today";
    let t2 = "Please carefully analyze the database query latency spike observed in production cluster beta today";
    let h1 = text_simhash(t1);
    let h2 = text_simhash(t2);
    assert_ne!(h1, 0);
    assert_ne!(h2, 0);
    assert!(hamming_distance(h1, h2) <= 10);
}

#[test]
fn tool_cycle_detector_catches_alternating_cycle() {
    let now = Instant::now();
    let mut state = SessionState::new(now);

    let p1 = json!({"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"ToolA"}}],"content":"step 1"}]});
    let p2 = json!({"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"ToolB"}}],"content":"step 2"}]});
    let p3 = json!({"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"ToolA"}}],"content":"step 3 completely different phrasing for search"}]});

    let (fp1, _) = fingerprint_payload(&p1);
    let (fp2, _) = fingerprint_payload(&p2);
    let (fp3, _) = fingerprint_payload(&p3);

    state.window.push_back(fp1);
    state.window.push_back(fp2);

    assert_eq!(evaluate_turn(&state, &fp3, 0), Some(TriggerKind::ToolCycle));
}

#[tokio::test]
async fn shadow_mode_immutability_zero_mutation_or_drop() {
    let upstream = spawn_mock_upstream().await;
    let (proxy_addr, _state, mut rx) = spawn_proxy(upstream.addr, Mode::Shadow, 100, 64).await;

    let payload = Bytes::from_static(
        br#"{  "model": "gpt-4o", "messages": [ { "role": "user", "content": "repeat me" } ]  }"#,
    );

    for _ in 0..3 {
        let (status, _, _) = send_post(proxy_addr, Some("sess-shadow-1"), payload.clone()).await;
        assert_eq!(status, StatusCode::OK);
    }

    // Verify zero payload mutation across all 3 forwarded requests.
    let bodies = upstream.received_bodies.lock().unwrap();
    assert_eq!(bodies.len(), 3);
    for b in bodies.iter() {
        assert_eq!(b, &payload, "Shadow Mode mutated the upstream payload");
    }

    // Telemetry must record ShadowDetect events.
    let ev = rx.try_recv().expect("expected ShadowDetect telemetry event");
    assert_eq!(ev.mode, Mode::Shadow);
    assert_eq!(ev.stage, InterventionStage::ShadowDetect);
    assert_eq!(ev.session_id, "sess-shadow-1");
}

#[tokio::test]
async fn active_mode_stage1_inject_then_stage2_hard_cut() {
    let upstream = spawn_mock_upstream().await;
    let (proxy_addr, state, mut rx) = spawn_proxy(upstream.addr, Mode::Active, 100, 64).await;

    let payload = Bytes::from_static(
        br#"{"model":"gpt-4o","messages":[{"role":"user","content":"stuck in loop"}]}"#,
    );

    // Turn 1: clean passthrough.
    let (s1, _, _) = send_post(proxy_addr, Some("sess-act-1"), payload.clone()).await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(upstream.call_count.load(Ordering::SeqCst), 1);

    // Turn 2: Stage 1 corrective system message injected.
    let (s2, _, _) = send_post(proxy_addr, Some("sess-act-1"), payload.clone()).await;
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(upstream.call_count.load(Ordering::SeqCst), 2);
    {
        let bodies = upstream.received_bodies.lock().unwrap();
        let injected: Value = serde_json::from_slice(&bodies[1]).unwrap();
        let msgs = injected["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[1]["role"], "system");
        assert!(msgs[1]["content"].as_str().unwrap().contains("LOOPGUARD"));
    }
    let ev1 = rx.try_recv().expect("expected Stage 1 event");
    assert_eq!(ev1.mode, Mode::Active);
    assert_eq!(ev1.stage, InterventionStage::Stage1);

    // Turn 3: Stage 2 hard connection cut (upstream NOT called).
    let (s3, conn, body3) = send_post(proxy_addr, Some("sess-act-1"), payload).await;
    assert_eq!(s3, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(conn.as_deref(), Some("close"));
    assert_eq!(upstream.call_count.load(Ordering::SeqCst), 2);
    assert!(String::from_utf8_lossy(&body3).contains("loop_breaker_stage2_cut"));

    let ev2 = rx.try_recv().expect("expected Stage 2 event");
    assert_eq!(ev2.mode, Mode::Active);
    assert_eq!(ev2.stage, InterventionStage::Stage2);
    assert_eq!(
        state.store.snapshot("sess-act-1", Instant::now()).breaker_stage,
        BreakerStage::Stage2Cut
    );
}

#[tokio::test]
async fn failure_modes_f1_f2_f6_passthrough_and_state_integrity() {
    let upstream = spawn_mock_upstream().await;
    let (proxy_addr, state, _rx) = spawn_proxy(upstream.addr, Mode::Active, 100, 64).await;

    // F1_MISSING_SESSION_ID -> bypass tracking, passthrough.
    let valid_no_sid = Bytes::from_static(br#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}"#);
    let (s, _, _) = send_post(proxy_addr, None, valid_no_sid).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(state.bypassed_missing_session.load(Ordering::Relaxed), 1);

    // F2_MALFORMED_JSON -> fail-open passthrough.
    let bad_json = Bytes::from_static(br#"{not valid json"#);
    let (s, _, _) = send_post(proxy_addr, Some("sess-bad-json"), bad_json.clone()).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(state.malformed_json_passthroughs.load(Ordering::Relaxed), 1);
    assert_eq!(upstream.received_bodies.lock().unwrap().last().unwrap(), &bad_json);

    // F6_UPSTREAM_ERR -> propagate error without incrementing loop state.
    *upstream.force_status.lock().unwrap() = StatusCode::INTERNAL_SERVER_ERROR;
    let loop_body = Bytes::from_static(br#"{"model":"gpt-4o","messages":[{"role":"user","content":"err turn"}]}"#);
    let (s, _, _) = send_post(proxy_addr, Some("sess-err"), loop_body).await;
    assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(state.upstream_errors.load(Ordering::Relaxed), 1);
    assert!(state.store.snapshot("sess-err", Instant::now()).window.is_empty());
}

#[test]
fn f5_otel_backpressure_drops_on_full_channel() {
    let pricing = Arc::new(PricingTable::default());
    let (emitter, _rx) = TelemetryEmitter::new_detached(4, pricing);
    for i in 0..10 {
        emitter.emit(InterventionEvent {
            session_id: format!("s-{i}"),
            mode: Mode::Shadow,
            stage: InterventionStage::ShadowDetect,
            trigger: TriggerKind::Canonical,
            tokens_saved: 100,
            cost_saved_usd: 0.001,
            proxy_overhead_us: 20,
        });
    }
    assert_eq!(emitter.emitted_count(), 4);
    assert_eq!(emitter.dropped_count(), 6);
}

#[test]
fn f4_lru_full_and_bounded_rss_soak_test() {
    let max_sessions = 256;
    let store = SessionStore::new(max_sessions, Duration::from_secs(300), 8);
    let now = Instant::now();
    let sample = json!({"model":"gpt-4o","messages":[{"role":"user","content":"soak payload"}]});
    let (fp, _) = fingerprint_payload(&sample);

    let rss_before = read_rss_kb();
    for i in 0..20_000 {
        let key = format!("session-{i}");
        store.commit(&key, fp.clone(), BreakerStage::Clean, now);
        assert!(store.len() <= max_sessions);
    }
    let rss_after = read_rss_kb();

    assert_eq!(store.len(), max_sessions);
    assert!(store.evictions() >= (20_000 - max_sessions) as u64);
    if let (Some(before), Some(after)) = (rss_before, rss_after) {
        let delta_mb = (after.saturating_sub(before)) as f64 / 1024.0;
        assert!(delta_mb < 32.0, "RSS grew unexpectedly by {delta_mb:.2} MB");
    }
}

fn read_rss_kb() -> Option<u64> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let rss_pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    Some(rss_pages * 4)
}

#[tokio::test]
async fn healthz_returns_ok_and_all_seven_counters() {
    let upstream = spawn_mock_upstream().await;
    let (proxy_addr, state, _rx) = spawn_proxy(upstream.addr, Mode::Shadow, 100, 1).await;

    // Trigger each counter at least once.
    let no_sid = Bytes::from_static(br#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}"#);
    let _ = send_post(proxy_addr, None, no_sid).await; // bypassed_missing_session = 1

    let bad_json = Bytes::from_static(br#"{bad"#);
    let _ = send_post(proxy_addr, Some("s-bad"), bad_json).await; // malformed_json_passthroughs = 1

    let broken_ast = Bytes::from_static(
        br#"{"model":"gpt-4o","messages":[{"role":"user","content":"```rust\nfn x( { \"unclosed\n```"}]}"#,
    );
    let _ = send_post(proxy_addr, Some("s-ast"), broken_ast).await; // ast_fallbacks >= 1

    *upstream.force_status.lock().unwrap() = StatusCode::INTERNAL_SERVER_ERROR;
    let err_req = Bytes::from_static(br#"{"model":"gpt-4o","messages":[{"role":"user","content":"err"}]}"#);
    let _ = send_post(proxy_addr, Some("s-err"), err_req).await; // upstream_errors = 1

    // Call GET /healthz and verify upstream is NOT hit.
    let calls_before = upstream.call_count.load(Ordering::SeqCst);
    let client: Client<HttpConnector, Full<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let req = Request::builder()
        .method(Method::GET)
        .uri(format!("http://{proxy_addr}/healthz"))
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(upstream.call_count.load(Ordering::SeqCst), calls_before);

    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["status"], "ok");
    assert_eq!(v["mode"], "shadow");

    let c = &v["counters"];
    for key in [
        "dropped_events",
        "evictions",
        "expirations",
        "ast_fallbacks",
        "bypassed_missing_session",
        "malformed_json_passthroughs",
        "upstream_errors",
    ] {
        assert!(c.get(key).and_then(Value::as_u64).is_some(), "missing /healthz counter: {key}");
    }
    assert_eq!(c["bypassed_missing_session"].as_u64().unwrap(), 1);
    assert_eq!(c["malformed_json_passthroughs"].as_u64().unwrap(), 1);
    assert!(c["ast_fallbacks"].as_u64().unwrap() >= 1);
    assert_eq!(c["upstream_errors"].as_u64().unwrap(), 1);
    assert_eq!(state.bypassed_missing_session.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn oversized_body_fails_open_passthrough() {
    let upstream = spawn_mock_upstream().await;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = listener.local_addr().unwrap();
    let cfg = Config {
        listen: proxy_addr,
        upstream: format!("http://{}", upstream.addr),
        mode: Mode::Active,
        max_sessions: 100,
        session_ttl: Duration::from_secs(60),
        window_size: 8,
        simhash_threshold: 6,
        otlp_endpoint: None,
        pricing_config: None,
        telemetry_channel_cap: 16,
        max_body_bytes: 1024, // 1 KB cap for test
        tool_allowlist: Vec::new(),
    };
    let (telemetry, _rx) = TelemetryEmitter::new_detached(16, Arc::new(PricingTable::default()));
    let store = Arc::new(SessionStore::new(cfg.max_sessions, cfg.session_ttl, cfg.window_size));
    let state = Arc::new(ProxyState::new(cfg, store, telemetry));
    let st = Arc::clone(&state);
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            let st = Arc::clone(&st);
            tokio::spawn(async move {
                let svc = service_fn(move |req| {
                    let st = Arc::clone(&st);
                    handle_request(req, st)
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    // Build a > 1 KB valid JSON payload and send it twice in Active Mode.
    let padding = "x".repeat(2048);
    let big = Bytes::from(
        json!({"model":"gpt-4o","messages":[{"role":"user","content": padding}]}).to_string(),
    );
    assert!(big.len() > 1024);

    for _ in 0..2 {
        let (status, _, _) = send_post(proxy_addr, Some("sess-big"), big.clone()).await;
        assert_eq!(status, StatusCode::OK);
    }

    assert_eq!(state.oversized_body_passthroughs.load(Ordering::Relaxed), 2);
    let bodies = upstream.received_bodies.lock().unwrap();
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[0], big);
    assert_eq!(bodies[1], big, "oversized body must fail open unmodified");
}

#[tokio::test]
async fn responses_route_canonicalization_and_stage1_instructions_injection() {
    use looplocked::detect::{canonical_json_hash_for_route, ProviderRoute};

    let a = json!({
        "model": "codex",
        "previous_response_id": "resp-prev-1",
        "instructions": "Be concise.",
        "input": [{"role": "user", "content": "fix bug"}],
        "tools": [{"type": "function", "name": "shell"}],
        "request_id": "r1",
        "timestamp": 100
    });
    let b = json!({
        "model": "codex",
        "previous_response_id": "resp-prev-2",
        "instructions": "Be concise.",
        "input": [{"role": "user", "content": "fix bug"}],
        "tools": [{"type": "function", "name": "shell"}],
        "request_id": "r2",
        "timestamp": 200
    });
    assert_eq!(
        canonical_json_hash_for_route(&a, ProviderRoute::OpenAiResponses),
        canonical_json_hash_for_route(&b, ProviderRoute::OpenAiResponses),
    );

    let upstream = spawn_mock_upstream().await;
    let (proxy_addr, _state, _rx) = spawn_proxy(upstream.addr, Mode::Active, 100, 16).await;
    let client: Client<HttpConnector, Full<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());

    let body = Bytes::from(a.to_string());
    for _ in 0..2 {
        let req = Request::builder()
            .method(Method::POST)
            .uri(format!("http://{proxy_addr}/v1/responses"))
            .header("content-type", "application/json")
            .header("x-session-id", "sess-resp-1")
            .body(Full::new(body.clone()))
            .unwrap();
        let resp = client.request(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    let bodies = upstream.received_bodies.lock().unwrap();
    let injected: Value = serde_json::from_slice(&bodies[1]).unwrap();
    assert_eq!(injected["previous_response_id"], "resp-prev-1");
    assert!(injected["instructions"]
        .as_str()
        .unwrap()
        .contains("LOOPGUARD INTERVENTION"));
}

#[tokio::test]
async fn anthropic_messages_content_block_normalization_and_system_injection() {
    use looplocked::detect::{canonical_json_hash_for_route, ProviderRoute};
    use looplocked::proxy::inject_system_message_for_route;

    let a = json!({
        "model": "claude-sonnet-4",
        "system": [{"type": "text", "text": "You are Claude."}],
        "messages": [{
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "draft thought A"},
                {"type": "text", "text": "Running check"}
            ]
        }],
        "tools": [{"name": "bash", "input_schema": {"type": "object"}}]
    });
    let b = json!({
        "model": "claude-sonnet-4",
        "system": [{"type": "text", "text": "You are Claude."}],
        "messages": [{
            "role": "assistant",
            "content": [
                {"type": "redacted_thinking", "data": "opaque"},
                {"type": "thinking", "thinking": "different thought B"},
                {"type": "text", "text": "Running check"}
            ]
        }],
        "tools": [{"name": "bash", "input_schema": {"type": "object"}}]
    });
    assert_eq!(
        canonical_json_hash_for_route(&a, ProviderRoute::AnthropicMessages),
        canonical_json_hash_for_route(&b, ProviderRoute::AnthropicMessages),
    );

    // Block-array system injection (no deprecated temperature/top_p/top_k injected).
    let mutated_arr: Value = serde_json::from_slice(
        &inject_system_message_for_route(a.clone(), ProviderRoute::AnthropicMessages).unwrap(),
    )
    .unwrap();
    let sys_arr = mutated_arr["system"].as_array().unwrap();
    assert_eq!(sys_arr.len(), 2);
    assert!(sys_arr[1]["text"]
        .as_str()
        .unwrap()
        .contains("LOOPGUARD INTERVENTION"));
    assert!(mutated_arr.get("temperature").is_none());
    assert!(mutated_arr.get("top_p").is_none());
    assert!(mutated_arr.get("top_k").is_none());

    // String system injection via live /v1/messages Active Mode.
    let upstream = spawn_mock_upstream().await;
    let (proxy_addr, _state, _rx) = spawn_proxy(upstream.addr, Mode::Active, 100, 16).await;
    let client: Client<HttpConnector, Full<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());

    let msg_body = Bytes::from(
        json!({
            "model": "claude-sonnet-4",
            "system": "System prompt",
            "messages": [{"role": "user", "content": "repeat"}]
        })
        .to_string(),
    );
    for _ in 0..2 {
        let req = Request::builder()
            .method(Method::POST)
            .uri(format!("http://{proxy_addr}/v1/messages"))
            .header("content-type", "application/json")
            .header("x-session-id", "sess-anth-1")
            .header("x-api-key", "sk-test-placeholder")
            .header("authorization", "Bearer test-token")
            .header("anthropic-version", "2026-10-21")
            .body(Full::new(msg_body.clone()))
            .unwrap();
        let resp = client.request(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }
    let bodies = upstream.received_bodies.lock().unwrap();
    let injected: Value = serde_json::from_slice(&bodies[1]).unwrap();
    assert!(injected["system"]
        .as_str()
        .unwrap()
        .contains("LOOPGUARD INTERVENTION"));
    assert!(injected.get("temperature").is_none());
    assert!(injected.get("top_p").is_none());
    assert!(injected.get("top_k").is_none());
}

#[tokio::test]
async fn anthropic_headers_passthrough_verbatim() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = listener.local_addr().unwrap();
    let captured: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_srv = Arc::clone(&captured);

    tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let io = TokioIo::new(stream);
        let svc = service_fn(move |req: Request<Incoming>| {
            let cap_srv = Arc::clone(&cap_srv);
            async move {
                for (k, v) in req.headers() {
                    if let Ok(vs) = v.to_str() {
                        cap_srv.lock().unwrap().push((k.as_str().to_string(), vs.to_string()));
                    }
                }
                Ok::<_, Infallible>(
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(Full::new(Bytes::from_static(br#"{"id":"msg_1"}"#)))
                        .unwrap(),
                )
            }
        });
        let _ = http1::Builder::new().serve_connection(io, svc).await;
    });

    let (proxy_addr, _state, _rx) = spawn_proxy(up_addr, Mode::Shadow, 100, 16).await;
    let client: Client<HttpConnector, Full<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let req = Request::builder()
        .method(Method::POST)
        .uri(format!("http://{proxy_addr}/v1/messages"))
        .header("content-type", "application/json")
        .header("x-session-id", "sess-hdr-1")
        .header("x-api-key", "sk-ant-placeholder")
        .header("authorization", "Bearer tok-placeholder")
        .header("anthropic-version", "2026-10-21")
        .body(Full::new(Bytes::from_static(
            br#"{"model":"claude-sonnet-4","messages":[{"role":"user","content":"hi"}]}"#,
        )))
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let hdrs = captured.lock().unwrap();
    assert!(hdrs.iter().any(|(k, v)| k == "x-api-key" && v == "sk-ant-placeholder"));
    assert!(hdrs.iter().any(|(k, v)| k == "authorization" && v == "Bearer tok-placeholder"));
    assert!(hdrs.iter().any(|(k, v)| k == "anthropic-version" && v == "2026-10-21"));
}

#[test]
fn tool_cycle_allowlist_exempts_idempotent_polling() {
    use looplocked::detect::evaluate_turn_with_allowlist;

    let now = Instant::now();
    let mut state = SessionState::new(now);
    let p1 = json!({"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"poll_status"}}],"content":"check 1 unique alpha"}]});
    let p2 = json!({"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"poll_status"}}],"content":"check 2 distinct bravo"}]});
    let p3 = json!({"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"poll_status"}}],"content":"check 3 separate charlie"}]});
    let (fp1, _) = fingerprint_payload(&p1);
    let (fp2, _) = fingerprint_payload(&p2);
    let (fp3, _) = fingerprint_payload(&p3);
    state.window.push_back(fp1);
    state.window.push_back(fp2);

    // Without allowlist -> ToolCycle triggers
    assert_eq!(evaluate_turn(&state, &fp3, 0), Some(TriggerKind::ToolCycle));
    // With allowlist -> exempt
    let allow = vec!["poll_status".to_string()];
    assert_eq!(evaluate_turn_with_allowlist(&state, &fp3, 0, &allow), None);
}
