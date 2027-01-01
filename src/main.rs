use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use looplocked::config::{Config, PricingTable};
use looplocked::proxy::{handle_request, ProxyState};
use looplocked::store::SessionStore;
use looplocked::telemetry::TelemetryEmitter;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::task::JoinSet;

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = match Config::from_args_and_env() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(1);
        }
    };

    let pricing = Arc::new(PricingTable::load(config.pricing_config.as_ref())?);
    let store = Arc::new(SessionStore::new(
        config.max_sessions,
        config.session_ttl,
        config.window_size,
    ));
    let (telemetry, exporter_handle) = TelemetryEmitter::new(
        config.telemetry_channel_cap,
        config.otlp_endpoint.clone(),
        pricing,
    );
    let listen_addr = config.listen;
    let mode = config.mode;
    let upstream = config.upstream.clone();
    let state = Arc::new(ProxyState::new(config, store, telemetry));

    let listener = TcpListener::bind(listen_addr).await?;
    eprintln!("loopguard listening on {listen_addr} -> {upstream} (mode={mode:?})");

    let mut connections = JoinSet::new();
    let shutdown = shutdown_signal();
    tokio::pin!(shutdown);

    loop {
        tokio::select! {
            _ = &mut shutdown => {
                eprintln!("loopguard shutdown signal received; draining in-flight connections and OTLP queue");
                break;
            }
            accepted = listener.accept() => {
                let Ok((stream, _)) = accepted else {
                    continue;
                };
                let io = TokioIo::new(stream);
                let state = Arc::clone(&state);
                connections.spawn(async move {
                    let service = service_fn(move |req| {
                        let state = Arc::clone(&state);
                        handle_request(req, state)
                    });
                    let _ = http1::Builder::new().serve_connection(io, service).await;
                });
            }
            Some(_) = connections.join_next(), if !connections.is_empty() => {}
        }
    }

    // Stop accepting new connections; wait for in-flight requests to finish.
    drop(listener);
    let _ = tokio::time::timeout(Duration::from_secs(10), async {
        while connections.join_next().await.is_some() {}
    })
    .await;

    // Drop the last ProxyState/TelemetryEmitter sender so run_exporter drains all queued OTLP events.
    drop(state);
    let _ = tokio::time::timeout(Duration::from_secs(5), exporter_handle).await;

    eprintln!("loopguard shutdown complete");
    Ok(())
}
