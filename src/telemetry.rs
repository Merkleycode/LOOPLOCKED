use crate::config::PricingTable;
use crate::types::InterventionEvent;
use bytes::Bytes;
use http_body_util::Full;
use hyper::{Method, Request};
use hyper_util::client::legacy::{connect::HttpConnector, Client};
use hyper_util::rt::TokioExecutor;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Estimates prompt/output tokens from an OpenAI-compatible payload, preferring explicit
/// `usage` fields when present and falling back to a fast `bytes / 4` heuristic.
pub fn estimate_tokens(payload: Option<&Value>, raw_bytes: usize) -> (u64, u64) {
    if let Some(usage) = payload.and_then(|v| v.get("usage")) {
        let prompt = usage
            .get("prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or((raw_bytes / 4) as u64);
        let completion = usage
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(prompt / 4);
        return (prompt, completion);
    }
    let input = (raw_bytes / 4).max(1) as u64;
    let output = (input / 2).max(1);
    (input, output)
}

#[derive(Clone)]
pub struct TelemetryEmitter {
    tx: mpsc::Sender<InterventionEvent>,
    dropped_events: Arc<AtomicU64>,
    emitted_events: Arc<AtomicU64>,
    pricing: Arc<PricingTable>,
}

impl TelemetryEmitter {
    /// Creates a non-blocking bounded async telemetry channel.
    /// Spawns a single background consumer that optionally forwards OTLP/HTTP JSON payloads.
    pub fn new(
        capacity: usize,
        otlp_endpoint: Option<String>,
        pricing: Arc<PricingTable>,
    ) -> (Self, tokio::task::JoinHandle<()>) {
        let (tx, rx) = mpsc::channel(capacity.max(1));
        let dropped_events = Arc::new(AtomicU64::new(0));
        let emitted_events = Arc::new(AtomicU64::new(0));

        let handle = tokio::spawn(run_exporter(rx, otlp_endpoint));

        (
            Self {
                tx,
                dropped_events,
                emitted_events,
                pricing,
            },
            handle,
        )
    }

    /// Creates an emitter without spawning a background consumer (useful for unit tests
    /// verifying F5_OTEL_BACKPRESSURE drop-on-full semantics).
    pub fn new_detached(capacity: usize, pricing: Arc<PricingTable>) -> (Self, mpsc::Receiver<InterventionEvent>) {
        let (tx, rx) = mpsc::channel(capacity.max(1));
        let emitter = Self {
            tx,
            dropped_events: Arc::new(AtomicU64::new(0)),
            emitted_events: Arc::new(AtomicU64::new(0)),
            pricing,
        };
        (emitter, rx)
    }

    /// Non-blocking drop-on-full emission (F5_OTEL_BACKPRESSURE).
    /// Returns `true` if queued, `false` if dropped due to backpressure.
    pub fn emit(&self, event: InterventionEvent) -> bool {
        match self.tx.try_send(event) {
            Ok(()) => {
                self.emitted_events.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(_) => {
                self.dropped_events.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    pub fn calculate_savings(
        &self,
        model: Option<&str>,
        payload: Option<&Value>,
        raw_bytes: usize,
    ) -> (u64, f64) {
        let (in_tok, out_tok) = estimate_tokens(payload, raw_bytes);
        let total = in_tok.saturating_add(out_tok);
        let cost = self.pricing.estimate_cost_usd(model, in_tok, out_tok);
        (total, cost)
    }

    pub fn dropped_count(&self) -> u64 {
        self.dropped_events.load(Ordering::Relaxed)
    }

    pub fn emitted_count(&self) -> u64 {
        self.emitted_events.load(Ordering::Relaxed)
    }
}

async fn run_exporter(mut rx: mpsc::Receiver<InterventionEvent>, otlp_endpoint: Option<String>) {
    let client: Client<HttpConnector, Full<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());

    while let Some(ev) = rx.recv().await {
        let Some(endpoint) = otlp_endpoint.as_deref() else {
            continue;
        };

        let otlp_body = json!({
            "resourceLogs": [{
                "resource": {
                    "attributes": [{
                        "key": "service.name",
                        "value": { "stringValue": "loopguard" }
                    }]
                },
                "scopeLogs": [{
                    "logRecords": [{
                        "body": { "stringValue": "loopguard.intervention" },
                        "attributes": [
                            { "key": "session_id", "value": { "stringValue": ev.session_id } },
                            { "key": "mode", "value": { "stringValue": format!("{:?}", ev.mode) } },
                            { "key": "stage", "value": { "stringValue": format!("{:?}", ev.stage) } },
                            { "key": "trigger", "value": { "stringValue": format!("{:?}", ev.trigger) } },
                            { "key": "tokens_saved", "value": { "intValue": ev.tokens_saved } },
                            { "key": "cost_saved_usd", "value": { "doubleValue": ev.cost_saved_usd } },
                            { "key": "proxy_overhead_us", "value": { "intValue": ev.proxy_overhead_us } }
                        ]
                    }]
                }]
            }]
        });

        if let Ok(encoded) = serde_json::to_vec(&otlp_body) {
            if let Ok(req) = Request::builder()
                .method(Method::POST)
                .uri(endpoint)
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(encoded)))
            {
                let _ = client.request(req).await;
            }
        }
    }
}
