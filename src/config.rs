use crate::types::Mode;
use serde::Deserialize;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct Config {
    pub listen: SocketAddr,
    pub upstream: String,
    pub mode: Mode,
    pub max_sessions: usize,
    pub session_ttl: Duration,
    pub window_size: usize,
    pub simhash_threshold: u32,
    pub otlp_endpoint: Option<String>,
    pub pricing_config: Option<PathBuf>,
    pub telemetry_channel_cap: usize,
    pub max_body_bytes: usize,
    pub tool_allowlist: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:8080".parse().expect("valid default socket addr"),
            upstream: "http://127.0.0.1:11434".to_string(),
            mode: Mode::Shadow, // Mandatory default: Shadow Mode
            max_sessions: 10_000,
            session_ttl: Duration::from_secs(300),
            window_size: 8,
            simhash_threshold: 6,
            otlp_endpoint: None,
            pricing_config: None,
            telemetry_channel_cap: 1024,
            max_body_bytes: 2 * 1024 * 1024, // 2 MB fail-open body cap
            tool_allowlist: Vec::new(),
        }
    }
}

impl Config {
    pub fn from_args_and_env() -> Result<Self, String> {
        let mut cfg = Self::default();

        if let Ok(v) = env::var("LOOPGUARD_LISTEN") {
            cfg.listen = v.parse().map_err(|e| format!("invalid LOOPGUARD_LISTEN: {e}"))?;
        }
        if let Ok(v) = env::var("LOOPGUARD_UPSTREAM") {
            cfg.upstream = v;
        }
        if let Ok(v) = env::var("LOOPGUARD_MODE") {
            cfg.mode = parse_mode(&v)?;
        }
        if let Ok(v) = env::var("LOOPGUARD_MAX_SESSIONS") {
            cfg.max_sessions = v
                .parse()
                .map_err(|e| format!("invalid LOOPGUARD_MAX_SESSIONS: {e}"))?;
        }
        if let Ok(v) = env::var("LOOPGUARD_SESSION_TTL") {
            let secs: u64 = v
                .parse()
                .map_err(|e| format!("invalid LOOPGUARD_SESSION_TTL: {e}"))?;
            cfg.session_ttl = Duration::from_secs(secs);
        }
        if let Ok(v) = env::var("LOOPGUARD_WINDOW_SIZE") {
            cfg.window_size = v
                .parse()
                .map_err(|e| format!("invalid LOOPGUARD_WINDOW_SIZE: {e}"))?;
        }
        if let Ok(v) = env::var("LOOPGUARD_SIMHASH_THRESHOLD") {
            cfg.simhash_threshold = v
                .parse()
                .map_err(|e| format!("invalid LOOPGUARD_SIMHASH_THRESHOLD: {e}"))?;
        }
        if let Ok(v) = env::var("LOOPGUARD_OTLP_ENDPOINT") {
            if !v.is_empty() {
                cfg.otlp_endpoint = Some(v);
            }
        }
        if let Ok(v) = env::var("LOOPGUARD_MAX_BODY_BYTES") {
            cfg.max_body_bytes = v
                .parse()
                .map_err(|e| format!("invalid LOOPGUARD_MAX_BODY_BYTES: {e}"))?;
        }
        if let Ok(v) = env::var("LOOPGUARD_TOOL_ALLOWLIST") {
            cfg.tool_allowlist = parse_allowlist(&v);
        }
        if let Ok(v) = env::var("LOOPGUARD_PRICING_CONFIG") {
            if !v.is_empty() {
                cfg.pricing_config = Some(PathBuf::from(v));
            }
        }

        let mut args = env::args().skip(1);
        while let Some(arg) = args.next() {
            let next = |args: &mut dyn Iterator<Item = String>, flag: &str| {
                args.next()
                    .ok_or_else(|| format!("missing value for {flag}"))
            };
            match arg.as_str() {
                "--listen" => {
                    let v = next(&mut args, "--listen")?;
                    cfg.listen = v.parse().map_err(|e| format!("invalid --listen: {e}"))?;
                }
                "--upstream" => {
                    cfg.upstream = next(&mut args, "--upstream")?;
                }
                "--mode" => {
                    let v = next(&mut args, "--mode")?;
                    cfg.mode = parse_mode(&v)?;
                }
                "--max-sessions" => {
                    let v = next(&mut args, "--max-sessions")?;
                    cfg.max_sessions = v
                        .parse()
                        .map_err(|e| format!("invalid --max-sessions: {e}"))?;
                }
                "--session-ttl" => {
                    let v = next(&mut args, "--session-ttl")?;
                    let secs: u64 = v
                        .parse()
                        .map_err(|e| format!("invalid --session-ttl: {e}"))?;
                    cfg.session_ttl = Duration::from_secs(secs);
                }
                "--window-size" => {
                    let v = next(&mut args, "--window-size")?;
                    cfg.window_size = v
                        .parse()
                        .map_err(|e| format!("invalid --window-size: {e}"))?;
                }
                "--simhash-threshold" => {
                    let v = next(&mut args, "--simhash-threshold")?;
                    cfg.simhash_threshold = v
                        .parse()
                        .map_err(|e| format!("invalid --simhash-threshold: {e}"))?;
                }
                "--otlp-endpoint" => {
                    cfg.otlp_endpoint = Some(next(&mut args, "--otlp-endpoint")?);
                }
                "--max-body-bytes" => {
                    let v = next(&mut args, "--max-body-bytes")?;
                    cfg.max_body_bytes = v
                        .parse()
                        .map_err(|e| format!("invalid --max-body-bytes: {e}"))?;
                }
                "--tool-allowlist" => {
                    let v = next(&mut args, "--tool-allowlist")?;
                    cfg.tool_allowlist = parse_allowlist(&v);
                }
                "--pricing-config" => {
                    cfg.pricing_config = Some(PathBuf::from(next(&mut args, "--pricing-config")?));
                }
                "-h" | "--help" => {
                    return Err(Self::usage().to_string());
                }
                other => {
                    return Err(format!("unknown argument: {other}\n{}", Self::usage()));
                }
            }
        }

        if cfg.max_body_bytes == 0 {
            return Err("--max-body-bytes must be >= 1".to_string());
        }
        if cfg.max_sessions == 0 {
            return Err("--max-sessions must be >= 1".to_string());
        }
        if cfg.window_size < 2 {
            return Err("--window-size must be >= 2".to_string());
        }
        if cfg.simhash_threshold > 64 {
            return Err("--simhash-threshold must be <= 64".to_string());
        }
        cfg.upstream = cfg.upstream.trim_end_matches('/').to_string();
        Ok(cfg)
    }

    pub fn usage() -> &'static str {
        "Usage: loopguard [OPTIONS]\n\
         \nOptions:\n\
         \t--listen <addr>             Listen address (default: 127.0.0.1:8080)\n\
         \t--upstream <url>            Upstream LLM API base URL (default: http://127.0.0.1:11434)\n\
         \t--mode <shadow|active>      Operating mode (default: shadow)\n\
         \t--max-sessions <n>          Max LRU session entries (default: 10000)\n\
         \t--session-ttl <secs>        Session TTL in seconds (default: 300)\n\
         \t--window-size <n>           Sliding window size per session (default: 8)\n\
         \t--simhash-threshold <bits>  Max Hamming distance for SimHash match (default: 6)\n\
         \t--otlp-endpoint <url>       Optional OTLP/HTTP JSON endpoint\n\
         \t--max-body-bytes <n>        Max buffered request body bytes before fail-open (default: 2097152)\n\
         \t--tool-allowlist <csv>      Comma-separated idempotent tool names exempt from ToolCycle\n\
         \t--pricing-config <path>     Optional JSON pricing table path"
    }
}

fn parse_allowlist(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect()
}

fn parse_mode(raw: &str) -> Result<Mode, String> {
    match raw.to_ascii_lowercase().as_str() {
        "shadow" => Ok(Mode::Shadow),
        "active" => Ok(Mode::Active),
        _ => Err(format!("invalid mode '{raw}': expected 'shadow' or 'active'")),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelPrice {
    pub input_per_1m_usd: f64,
    pub output_per_1m_usd: f64,
}

#[derive(Debug, Clone)]
pub struct PricingTable {
    models: HashMap<String, ModelPrice>,
    default_price: ModelPrice,
}

impl Default for PricingTable {
    fn default() -> Self {
        let mut models = HashMap::new();
        models.insert(
            "gpt-4o".to_string(),
            ModelPrice {
                input_per_1m_usd: 2.50,
                output_per_1m_usd: 10.00,
            },
        );
        models.insert(
            "gpt-4o-mini".to_string(),
            ModelPrice {
                input_per_1m_usd: 0.15,
                output_per_1m_usd: 0.60,
            },
        );
        models.insert(
            "codex".to_string(),
            ModelPrice {
                input_per_1m_usd: 1.50,
                output_per_1m_usd: 6.00,
            },
        );
        models.insert(
            "claude-3-5-sonnet".to_string(),
            ModelPrice {
                input_per_1m_usd: 3.00,
                output_per_1m_usd: 15.00,
            },
        );
        models.insert(
            "claude-sonnet-4".to_string(),
            ModelPrice {
                input_per_1m_usd: 3.00,
                output_per_1m_usd: 15.00,
            },
        );
        models.insert(
            "claude-opus-4".to_string(),
            ModelPrice {
                input_per_1m_usd: 15.00,
                output_per_1m_usd: 75.00,
            },
        );
        models.insert(
            "claude-3-5-haiku".to_string(),
            ModelPrice {
                input_per_1m_usd: 0.80,
                output_per_1m_usd: 4.00,
            },
        );
        Self {
            models,
            default_price: ModelPrice {
                input_per_1m_usd: 1.00,
                output_per_1m_usd: 3.00,
            },
        }
    }
}

impl PricingTable {
    pub fn load(path: Option<&PathBuf>) -> Result<Self, String> {
        let mut table = Self::default();
        if let Some(p) = path {
            let content = fs::read_to_string(p)
                .map_err(|e| format!("failed reading pricing config {}: {e}", p.display()))?;
            let parsed: HashMap<String, ModelPrice> = serde_json::from_str(&content)
                .map_err(|e| format!("failed parsing pricing config {}: {e}", p.display()))?;
            for (k, v) in parsed {
                table.models.insert(k.to_ascii_lowercase(), v);
            }
        }
        Ok(table)
    }

    pub fn estimate_cost_usd(&self, model: Option<&str>, input_tokens: u64, output_tokens: u64) -> f64 {
        let price = model
            .and_then(|m| {
                let lower = m.to_ascii_lowercase();
                self.models.get(&lower).or_else(|| {
                    self.models
                        .iter()
                        .find(|(k, _)| lower.starts_with(k.as_str()))
                        .map(|(_, v)| v)
                })
            })
            .unwrap_or(&self.default_price);
        (input_tokens as f64 / 1_000_000.0) * price.input_per_1m_usd
            + (output_tokens as f64 / 1_000_000.0) * price.output_per_1m_usd
    }
}
