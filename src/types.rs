use serde::Serialize;
use std::collections::VecDeque;
use std::time::Instant;

pub type SessionKey = String;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnFingerprint {
    pub canonical_json_hash: u64,
    pub code_ast_hashes: Vec<u64>,
    pub text_simhash: u64,
    pub tool_name: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakerStage {
    Clean,
    Stage1Injected,
    Stage2Cut,
}

#[derive(Debug, Clone)]
pub struct SessionState {
    pub window: VecDeque<TurnFingerprint>,
    pub breaker_stage: BreakerStage,
    pub last_seen: Instant,
}

impl SessionState {
    pub fn new(now: Instant) -> Self {
        Self {
            window: VecDeque::new(),
            breaker_stage: BreakerStage::Clean,
            last_seen: now,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Mode {
    Shadow,
    Active,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum InterventionStage {
    ShadowDetect,
    Stage1,
    Stage2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TriggerKind {
    Canonical,
    AST,
    SimHash,
    ToolCycle,
}

#[derive(Debug, Clone, Serialize)]
pub struct InterventionEvent {
    pub session_id: String,
    pub mode: Mode,
    pub stage: InterventionStage,
    pub trigger: TriggerKind,
    pub tokens_saved: u64,
    pub cost_saved_usd: f64,
    pub proxy_overhead_us: u64,
}
