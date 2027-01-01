use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::client::legacy::{connect::HttpConnector, Client};
use hyper_util::rt::{TokioExecutor, TokioIo};
use looplocked::config::{Config, PricingTable};
use looplocked::detect::{evaluate_turn, fingerprint_payload};
use looplocked::proxy::{handle_request, ProxyState};
use looplocked::store::SessionStore;
use looplocked::telemetry::TelemetryEmitter;
use looplocked::types::{BreakerStage, InterventionEvent, InterventionStage, Mode};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::task::JoinSet;

fn percentile(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn print_stats(label: &str, samples_ns: &mut [u64]) -> f64 {
    samples_ns.sort_unstable();
    let p50_us = percentile(samples_ns, 0.50) as f64 / 1000.0;
    let p95_us = percentile(samples_ns, 0.95) as f64 / 1000.0;
    let p99_us = percentile(samples_ns, 0.99) as f64 / 1000.0;
    let max_us = *samples_ns.last().unwrap_or(&0) as f64 / 1000.0;
    println!("{label}:");
    println!("  p50: {p50_us:.2} us ({:.4} ms)", p50_us / 1000.0);
    println!("  p95: {p95_us:.2} us ({:.4} ms)", p95_us / 1000.0);
    println!("  p99: {p99_us:.2} us ({:.4} ms)", p99_us / 1000.0);
    println!("  max: {max_us:.2} us ({:.4} ms)", max_us / 1000.0);
    p99_us
}

#[tokio::main]
async fn main() {
    let payload_bytes = serde_json::to_vec(&json!({
        "model": "gpt-4o",
        "request_id": "bench-req-0",
        "session_id": "bench-session-1",
        "messages": [
            {"role": "system", "content": "You are a helpful coding assistant."},
            {"role": "user", "content": "Please inspect this Rust function and fix the off-by-one bug in the loop boundary condition without repeating prior steps:\n```rust\nfn sum_slice(items: &[i32]) -> i32 {\n  let mut acc = 0;\n  for i in 0..items.len() { acc += items[i]; }\n  return acc;\n}\n```"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "read_file"}}], "content": "Reading the target file now."}
        ]
    }))
    .unwrap();

    // 1. In-process hot-path microbenchmark (10,000 iterations)
    let iterations = 10_000usize;
    let store = SessionStore::new(10_000, Duration::from_secs(300), 8);
    let pricing = Arc::new(PricingTable::default());
    let (telemetry, mut rx) = TelemetryEmitter::new_detached(1024, pricing);

    for i in 0..200 {
        let val: Value = serde_json::from_slice(&payload_bytes).unwrap();
        let (fp, _) = fingerprint_payload(&val);
        let now = Instant::now();
        let _ = evaluate_turn(&store.snapshot(&format!("warm-{i}"), now), &fp, 6);
        store.commit(&format!("warm-{i}"), fp, BreakerStage::Clean, now);
    }

    let mut hot_ns = Vec::with_capacity(iterations);
    for i in 0..iterations {
        let t0 = Instant::now();
        let val: Value = serde_json::from_slice(&payload_bytes).unwrap();
        let (fp, _) = fingerprint_payload(&val);
        let key = format!("sess-{}", i % 256);
        let now = Instant::now();
        let state = store.snapshot(&key, now);
        if let Some(trigger) = evaluate_turn(&state, &fp, 6) {
            let (tokens, cost) = telemetry.calculate_savings(
                val.get("model").and_then(Value::as_str),
                Some(&val),
                payload_bytes.len(),
            );
            telemetry.emit(InterventionEvent {
                session_id: key.clone(),
                mode: Mode::Shadow,
                stage: InterventionStage::ShadowDetect,
                trigger,
                tokens_saved: tokens,
                cost_saved_usd: cost,
                proxy_overhead_us: t0.elapsed().as_micros() as u64,
            });
        }
        store.commit(&key, fp, BreakerStage::Clean, now);
        hot_ns.push(t0.elapsed().as_nanos() as u64);
        while rx.try_recv().is_ok() {}
    }

    let hot_p99 = print_stats(
        "In-process hot-path (10,000 iters, parse + semantic canonical + AST + SimHash + tool-cycle + LRU commit + emit)",
        &mut hot_ns,
    );
    assert!(hot_p99 < 5000.0, "in-process p99 exceeded 5.0 ms: {hot_p99:.2} us");

    // 2. Concurrent loopback HTTP proxy load test (16 workers x 125 reqs = 2,000 requests)
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = up_listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = up_listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            tokio::spawn(async move {
                let svc = service_fn(|req: Request<Incoming>| async move {
                    let _ = req.into_body().collect().await;
                    Ok::<_, Infallible>(
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "application/json")
                            .body(Full::new(Bytes::from_static(
                                br#"{"id":"ok","usage":{"prompt_tokens":50,"completion_tokens":20}}"#,
                            )))
                            .unwrap(),
                    )
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = proxy_listener.local_addr().unwrap();
    let cfg = Config {
        listen: proxy_addr,
        upstream: format!("http://{up_addr}"),
        mode: Mode::Shadow,
        max_sessions: 10_000,
        session_ttl: Duration::from_secs(300),
        window_size: 8,
        simhash_threshold: 6,
        otlp_endpoint: None,
        pricing_config: None,
        telemetry_channel_cap: 1024,
        max_body_bytes: 2 * 1024 * 1024,
        tool_allowlist: Vec::new(),
    };
    let (proxy_tel, _exporter) = TelemetryEmitter::new(1024, None, Arc::new(PricingTable::default()));
    let proxy_store = Arc::new(SessionStore::new(cfg.max_sessions, cfg.session_ttl, cfg.window_size));
    let state = Arc::new(ProxyState::new(cfg, proxy_store, proxy_tel));
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = proxy_listener.accept().await else {
                break;
            };
            let io = TokioIo::new(stream);
            let st = Arc::clone(&state);
            tokio::spawn(async move {
                let svc = service_fn(move |req| {
                    let st = Arc::clone(&st);
                    handle_request(req, st)
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    let workers = 16usize;
    let reqs_per_worker = 125usize;
    let shared_body = Bytes::from(payload_bytes);
    let mut set = JoinSet::new();

    for w in 0..workers {
        let body = shared_body.clone();
        set.spawn(async move {
            let client: Client<HttpConnector, Full<Bytes>> =
                Client::builder(TokioExecutor::new()).build(HttpConnector::new());
            let uri = format!("http://{proxy_addr}/v1/chat/completions");
            let mut times = Vec::with_capacity(reqs_per_worker);
            for i in 0..reqs_per_worker {
                let sid = format!("w{w}-s{}", i % 8);
                let req = Request::builder()
                    .method(Method::POST)
                    .uri(&uri)
                    .header("content-type", "application/json")
                    .header("x-session-id", sid)
                    .body(Full::new(body.clone()))
                    .unwrap();
                let t0 = Instant::now();
                let resp = client.request(req).await.unwrap();
                assert_eq!(resp.status(), StatusCode::OK);
                let _ = resp.into_body().collect().await.unwrap();
                times.push(t0.elapsed().as_nanos() as u64);
            }
            times
        });
    }

    let mut loop_ns = Vec::with_capacity(workers * reqs_per_worker);
    while let Some(res) = set.join_next().await {
        loop_ns.extend(res.unwrap());
    }

    let loop_p99 = print_stats(
        "\nConcurrent loopback HTTP proxy (16 workers x 125 reqs = 2,000 reqs, Shadow Mode)",
        &mut loop_ns,
    );
    assert!(
        loop_p99 < 5000.0,
        "concurrent loopback p99 exceeded 5.0 ms: {loop_p99:.2} us"
    );
    println!("\nGATE PASS: in-process p99 < 5.0 ms AND concurrent loopback p99 < 5.0 ms");
}
