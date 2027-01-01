use crate::types::{SessionState, TriggerKind, TurnFingerprint};
use serde_json::Value;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[inline]
fn fnv_byte(h: &mut u64, b: u8) {
    *h ^= u64::from(b);
    *h = h.wrapping_mul(FNV_PRIME);
}

#[inline]
fn fnv_bytes(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        fnv_byte(h, b);
    }
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderRoute {
    OpenAiChat,
    OpenAiResponses,
    AnthropicMessages,
}

impl ProviderRoute {
    pub fn from_path(path: &str) -> Self {
        if path.contains("/responses") {
            Self::OpenAiResponses
        } else if path.contains("/messages") {
            Self::AnthropicMessages
        } else {
            Self::OpenAiChat
        }
    }
}

const CHAT_CANONICAL_FIELDS: &[&str] = &["messages", "model", "tool_choice", "tools"];
const RESPONSES_CANONICAL_FIELDS: &[&str] = &["input", "instructions", "model", "tool_choice", "tools"];
const ANTHROPIC_CANONICAL_FIELDS: &[&str] = &["messages", "model", "system", "tool_choice", "tools"];

/// Computes a deterministic 64-bit hash restricted strictly to semantic fields
/// for the given provider route. Volatile fields (e.g., request_id, timestamps,
/// Anthropic thinking/redacted_thinking blocks) are excluded.
pub fn canonical_json_hash_for_route(value: &Value, route: ProviderRoute) -> u64 {
    let fields = match route {
        ProviderRoute::OpenAiChat => CHAT_CANONICAL_FIELDS,
        ProviderRoute::OpenAiResponses => RESPONSES_CANONICAL_FIELDS,
        ProviderRoute::AnthropicMessages => ANTHROPIC_CANONICAL_FIELDS,
    };
    let mut h = FNV_OFFSET_BASIS;
    match value {
        Value::Object(map) => {
            fnv_byte(&mut h, b'{');
            for &field in fields {
                if let Some(v) = map.get(field) {
                    fnv_bytes(&mut h, field.as_bytes());
                    fnv_byte(&mut h, b':');
                    if route == ProviderRoute::AnthropicMessages && field == "messages" {
                        hash_anthropic_messages(v, &mut h);
                    } else {
                        hash_json_value(v, &mut h);
                    }
                    fnv_byte(&mut h, b',');
                }
            }
            fnv_byte(&mut h, b'}');
        }
        other => hash_json_value(other, &mut h),
    }
    mix64(h)
}

/// Normalizes Anthropic message content arrays, hashing text and tool blocks while
/// skipping volatile `thinking` / `redacted_thinking` blocks.
fn hash_anthropic_messages(value: &Value, h: &mut u64) {
    let Some(msgs) = value.as_array() else {
        hash_json_value(value, h);
        return;
    };
    fnv_byte(h, b'[');
    for msg in msgs {
        let Some(obj) = msg.as_object() else {
            hash_json_value(msg, h);
            fnv_byte(h, b',');
            continue;
        };
        fnv_byte(h, b'{');
        if let Some(role) = obj.get("role") {
            fnv_bytes(h, b"role:");
            hash_json_value(role, h);
            fnv_byte(h, b',');
        }
        if let Some(content) = obj.get("content") {
            fnv_bytes(h, b"content:");
            match content {
                Value::Array(blocks) => {
                    fnv_byte(h, b'[');
                    for blk in blocks {
                        let btype = blk.get("type").and_then(Value::as_str).unwrap_or("");
                        if btype == "thinking" || btype == "redacted_thinking" {
                            continue;
                        }
                        hash_json_value(blk, h);
                        fnv_byte(h, b',');
                    }
                    fnv_byte(h, b']');
                }
                other => hash_json_value(other, h),
            }
            fnv_byte(h, b',');
        }
        fnv_byte(h, b'}');
        fnv_byte(h, b',');
    }
    fnv_byte(h, b']');
}

/// Backwards-compatible canonical JSON hash for OpenAI Chat payloads.
pub fn canonical_json_hash(value: &Value) -> u64 {
    canonical_json_hash_for_route(value, ProviderRoute::OpenAiChat)
}

fn hash_json_value(value: &Value, h: &mut u64) {
    match value {
        Value::Null => fnv_byte(h, b'N'),
        Value::Bool(true) => fnv_byte(h, b'T'),
        Value::Bool(false) => fnv_byte(h, b'F'),
        Value::Number(n) => {
            fnv_byte(h, b'#');
            fnv_bytes(h, n.to_string().as_bytes());
            fnv_byte(h, b';');
        }
        Value::String(s) => {
            fnv_byte(h, b'"');
            fnv_bytes(h, s.as_bytes());
            fnv_byte(h, 0xff);
        }
        Value::Array(arr) => {
            fnv_byte(h, b'[');
            for item in arr {
                hash_json_value(item, h);
                fnv_byte(h, b',');
            }
            fnv_byte(h, b']');
        }
        Value::Object(map) => {
            fnv_byte(h, b'{');
            let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
            keys.sort_unstable();
            for k in keys {
                fnv_bytes(h, k.as_bytes());
                fnv_byte(h, b':');
                if let Some(v) = map.get(k) {
                    hash_json_value(v, h);
                }
                fnv_byte(h, b',');
            }
            fnv_byte(h, b'}');
        }
    }
}

/// Extracts all message text contents and the latest tool name from an OpenAI-compatible
/// chat/tool-call JSON payload.
pub fn extract_payload_parts(value: &Value) -> (String, Option<String>) {
    let mut text = String::new();
    let mut tool_name: Option<String> = None;

    if let Some(messages) = value.get("messages").and_then(Value::as_array) {
        for msg in messages {
            if let Some(content) = msg.get("content") {
                match content {
                    Value::String(s) => {
                        if !text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str(s);
                    }
                    Value::Array(parts) => {
                        for p in parts {
                            if let Some(s) = p.get("text").and_then(Value::as_str) {
                                if !text.is_empty() {
                                    text.push('\n');
                                }
                                text.push_str(s);
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    if let Some(name) = tc
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                    {
                        tool_name = Some(name.to_string());
                    }
                }
            }
            if let Some(name) = msg
                .get("function_call")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
            {
                tool_name = Some(name.to_string());
            }
            if msg.get("role").and_then(Value::as_str) == Some("tool") {
                if let Some(name) = msg.get("name").and_then(Value::as_str) {
                    tool_name = Some(name.to_string());
                }
            }
        }
    }

    if tool_name.is_none() {
        if let Some(name) = value
            .get("tool_choice")
            .and_then(|tc| tc.get("function"))
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
        {
            tool_name = Some(name.to_string());
        }
    }

    (text, tool_name)
}

/// Splits text into fenced code blocks and non-code prose segments.
pub fn split_code_and_prose(input: &str) -> (Vec<&str>, String) {
    let mut blocks = Vec::new();
    let mut prose = String::with_capacity(input.len());
    let mut rest = input;

    while let Some(start) = rest.find("```") {
        prose.push_str(&rest[..start]);
        prose.push(' ');
        let after_open = &rest[start + 3..];
        let body_start = match after_open.find('\n') {
            Some(nl) => &after_open[nl + 1..],
            None => after_open,
        };
        if let Some(end) = body_start.find("```") {
            let code = body_start[..end].trim();
            if !code.is_empty() {
                blocks.push(code);
            }
            rest = &body_start[end + 3..];
        } else {
            // Unclosed fence: treat remainder as a code block (triggers F3 fallback if unbalanced)
            let code = body_start.trim();
            if !code.is_empty() {
                blocks.push(code);
            }
            rest = "";
        }
    }
    prose.push_str(rest);
    (blocks, prose)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokKind {
    Ident,
    Keyword(&'static str),
    Number,
    StringLit,
    Open(char),
    Close(char),
    Op(char),
}

fn is_keyword(tok: &str) -> bool {
    matches!(
        tok,
        "fn" | "def"
            | "func"
            | "function"
            | "let"
            | "const"
            | "var"
            | "mut"
            | "if"
            | "else"
            | "elif"
            | "for"
            | "while"
            | "loop"
            | "return"
            | "match"
            | "switch"
            | "case"
            | "struct"
            | "class"
            | "enum"
            | "impl"
            | "pub"
            | "import"
            | "from"
            | "use"
            | "try"
            | "catch"
            | "async"
            | "await"
            | "true"
            | "false"
            | "none"
            | "null"
    )
}

fn lex_code(code: &str) -> (Vec<TokKind>, bool) {
    let bytes = code.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;
    let mut parse_err = false;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comments: // or #
        if (b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') || b == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment: /* ... */
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                parse_err = true;
                break;
            }
            continue;
        }
        // String literals
        if b == b'"' || b == b'\'' {
            let quote = b;
            i += 1;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                parse_err = true;
            }
            tokens.push(TokKind::StringLit);
            continue;
        }
        // Numbers
        if b.is_ascii_digit() {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_') {
                i += 1;
            }
            tokens.push(TokKind::Number);
            continue;
        }
        // Identifiers / keywords
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &code[start..i];
            if is_keyword(word) {
                tokens.push(TokKind::Keyword(match word {
                    "fn" => "fn",
                    "def" => "def",
                    "func" => "func",
                    "function" => "function",
                    "let" => "let",
                    "const" => "const",
                    "var" => "var",
                    "mut" => "mut",
                    "if" => "if",
                    "else" => "else",
                    "elif" => "elif",
                    "for" => "for",
                    "while" => "while",
                    "loop" => "loop",
                    "return" => "return",
                    "match" => "match",
                    "switch" => "switch",
                    "case" => "case",
                    "struct" => "struct",
                    "class" => "class",
                    "enum" => "enum",
                    "impl" => "impl",
                    "pub" => "pub",
                    "import" => "import",
                    "from" => "from",
                    "use" => "use",
                    "try" => "try",
                    "catch" => "catch",
                    "async" => "async",
                    "await" => "await",
                    "true" => "true",
                    "false" => "false",
                    "none" => "none",
                    _ => "null",
                }));
            } else {
                tokens.push(TokKind::Ident);
            }
            continue;
        }
        // Delimiters
        match b as char {
            c @ ('(' | '{' | '[') => tokens.push(TokKind::Open(c)),
            c @ (')' | '}' | ']') => tokens.push(TokKind::Close(c)),
            c => tokens.push(TokKind::Op(c)),
        }
        i += 1;
    }

    (tokens, parse_err)
}

fn matching_open(close: char) -> char {
    match close {
        ')' => '(',
        '}' => '{',
        ']' => '[',
        _ => '\0',
    }
}

/// Computes a lightweight structural AST hash for a code block.
/// On parse errors (unbalanced delimiters or unclosed literals/comments),
/// returns `(fallback_normalized_token_hash, true)` (F3_AST_PARSE_ERR).
pub fn hash_code_block_ast(code: &str) -> (u64, bool) {
    let (tokens, lex_err) = lex_code(code);
    let mut stack: Vec<(char, u64)> = Vec::new();
    let mut cur = FNV_OFFSET_BASIS;
    let mut unbalanced = lex_err;

    for tok in &tokens {
        match *tok {
            TokKind::Open(c) => {
                stack.push((c, cur));
                cur = FNV_OFFSET_BASIS;
                fnv_byte(&mut cur, c as u8);
            }
            TokKind::Close(c) => {
                if let Some((open_c, mut parent_h)) = stack.pop() {
                    if open_c != matching_open(c) {
                        unbalanced = true;
                        break;
                    }
                    fnv_byte(&mut cur, c as u8);
                    let child = mix64(cur);
                    fnv_bytes(&mut parent_h, &child.to_le_bytes());
                    cur = parent_h;
                } else {
                    unbalanced = true;
                    break;
                }
            }
            TokKind::Ident => fnv_byte(&mut cur, b'I'),
            TokKind::Number => fnv_byte(&mut cur, b'N'),
            TokKind::StringLit => fnv_byte(&mut cur, b'S'),
            TokKind::Keyword(kw) => {
                fnv_byte(&mut cur, b'K');
                fnv_bytes(&mut cur, kw.as_bytes());
            }
            TokKind::Op(c) => {
                fnv_byte(&mut cur, b'O');
                fnv_byte(&mut cur, c as u8);
            }
        }
    }

    if !stack.is_empty() {
        unbalanced = true;
    }

    if unbalanced {
        // F3_AST_PARSE_ERR: fallback to flat normalized code-token hash
        let mut fb = FNV_OFFSET_BASIS;
        for tok in &tokens {
            match *tok {
                TokKind::Ident => fnv_byte(&mut fb, b'I'),
                TokKind::Number => fnv_byte(&mut fb, b'N'),
                TokKind::StringLit => fnv_byte(&mut fb, b'S'),
                TokKind::Keyword(kw) => {
                    fnv_byte(&mut fb, b'K');
                    fnv_bytes(&mut fb, kw.as_bytes());
                }
                TokKind::Open(c) | TokKind::Close(c) | TokKind::Op(c) => {
                    fnv_byte(&mut fb, c as u8);
                }
            }
        }
        (mix64(fb), true)
    } else {
        (mix64(cur), false)
    }
}

/// Computes a 64-bit SimHash over lowercased alphanumeric tokens and bigrams.
pub fn text_simhash(prose: &str) -> u64 {
    let words: Vec<String> = prose
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_ascii_lowercase())
        .collect();
    if words.is_empty() {
        return 0;
    }

    let mut weights = [0i32; 64];
    for w in &words {
        let mut h = FNV_OFFSET_BASIS;
        fnv_bytes(&mut h, w.as_bytes());
        add_simhash_vote(&mut weights, mix64(h), 2);
    }
    for pair in words.windows(2) {
        let mut h = FNV_OFFSET_BASIS;
        fnv_bytes(&mut h, pair[0].as_bytes());
        fnv_byte(&mut h, b' ');
        fnv_bytes(&mut h, pair[1].as_bytes());
        add_simhash_vote(&mut weights, mix64(h), 1);
    }

    let mut out = 0u64;
    for (bit, &weight) in weights.iter().enumerate() {
        if weight >= 0 {
            out |= 1u64 << bit;
        }
    }
    out
}

#[inline]
fn add_simhash_vote(weights: &mut [i32; 64], hash: u64, vote: i32) {
    for (bit, weight) in weights.iter_mut().enumerate() {
        if (hash >> bit) & 1 == 1 {
            *weight += vote;
        } else {
            *weight -= vote;
        }
    }
}

/// Computes the Hamming distance between two 64-bit SimHash fingerprints.
#[inline]
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Extracts text content and latest tool name across OpenAI Chat, OpenAI Responses (Codex),
/// and Anthropic Messages (Claude Code) payload shapes.
pub fn extract_payload_parts_for_route(value: &Value, route: ProviderRoute) -> (String, Option<String>) {
    match route {
        ProviderRoute::OpenAiChat => extract_payload_parts(value),
        ProviderRoute::OpenAiResponses => {
            let mut text = String::new();
            let mut tool_name: Option<String> = None;
            if let Some(instr) = value.get("instructions").and_then(Value::as_str) {
                text.push_str(instr);
            }
            if let Some(input) = value.get("input") {
                match input {
                    Value::String(s) => {
                        if !text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str(s);
                    }
                    Value::Array(items) => {
                        for item in items {
                            if item.get("type").and_then(Value::as_str) == Some("function_call") {
                                if let Some(name) = item.get("name").and_then(Value::as_str) {
                                    tool_name = Some(name.to_string());
                                }
                            }
                            if let Some(content) = item.get("content") {
                                match content {
                                    Value::String(s) => {
                                        if !text.is_empty() {
                                            text.push('\n');
                                        }
                                        text.push_str(s);
                                    }
                                    Value::Array(parts) => {
                                        for p in parts {
                                            if let Some(s) = p.get("text").and_then(Value::as_str) {
                                                if !text.is_empty() {
                                                    text.push('\n');
                                                }
                                                text.push_str(s);
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if tool_name.is_none() {
                if let Some(name) = value.get("tool_choice").and_then(|tc| tc.get("name")).and_then(Value::as_str) {
                    tool_name = Some(name.to_string());
                }
            }
            (text, tool_name)
        }
        ProviderRoute::AnthropicMessages => {
            let mut text = String::new();
            let mut tool_name: Option<String> = None;
            if let Some(sys) = value.get("system") {
                match sys {
                    Value::String(s) => text.push_str(s),
                    Value::Array(blocks) => {
                        for blk in blocks {
                            if blk.get("type").and_then(Value::as_str) == Some("text") {
                                if let Some(s) = blk.get("text").and_then(Value::as_str) {
                                    if !text.is_empty() {
                                        text.push('\n');
                                    }
                                    text.push_str(s);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Some(messages) = value.get("messages").and_then(Value::as_array) {
                for msg in messages {
                    if let Some(content) = msg.get("content") {
                        match content {
                            Value::String(s) => {
                                if !text.is_empty() {
                                    text.push('\n');
                                }
                                text.push_str(s);
                            }
                            Value::Array(blocks) => {
                                for blk in blocks {
                                    let btype = blk.get("type").and_then(Value::as_str).unwrap_or("");
                                    if btype == "thinking" || btype == "redacted_thinking" {
                                        continue;
                                    }
                                    if btype == "tool_use" {
                                        if let Some(name) = blk.get("name").and_then(Value::as_str) {
                                            tool_name = Some(name.to_string());
                                        }
                                    }
                                    if let Some(s) = blk.get("text").and_then(Value::as_str) {
                                        if !text.is_empty() {
                                            text.push('\n');
                                        }
                                        text.push_str(s);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            (text, tool_name)
        }
    }
}

/// Builds a full TurnFingerprint for a specific provider route.
/// Returns `(TurnFingerprint, ast_fallback_count)`.
pub fn fingerprint_payload_for_route(value: &Value, route: ProviderRoute) -> (TurnFingerprint, u64) {
    let canonical = canonical_json_hash_for_route(value, route);
    let (full_text, tool_name) = extract_payload_parts_for_route(value, route);
    let (code_blocks, prose) = split_code_and_prose(&full_text);

    let mut code_ast_hashes = Vec::with_capacity(code_blocks.len());
    let mut fallbacks = 0u64;
    for block in code_blocks {
        let (h, used_fallback) = hash_code_block_ast(block);
        if used_fallback {
            fallbacks += 1;
        }
        code_ast_hashes.push(h);
    }

    let simhash = text_simhash(&prose);

    (
        TurnFingerprint {
            canonical_json_hash: canonical,
            code_ast_hashes,
            text_simhash: simhash,
            tool_name,
        },
        fallbacks,
    )
}

/// Backwards-compatible fingerprint builder for OpenAI Chat payloads.
pub fn fingerprint_payload(value: &Value) -> (TurnFingerprint, u64) {
    fingerprint_payload_for_route(value, ProviderRoute::OpenAiChat)
}

/// Detects repeating tool-transition cycles across the session sliding window plus current turn.
/// Matches:
/// - `ToolA -> ToolB -> ToolA` (and longer `A -> ... -> B -> A -> ... -> B` alternating cycles)
/// - `ToolA -> ToolA -> ToolA` (3 consecutive identical tool calls)
pub fn detect_tool_cycle(state: &SessionState, current_tool: &Option<String>) -> bool {
    let Some(curr) = current_tool.as_deref() else {
        return false;
    };

    let mut seq: Vec<&str> = state
        .window
        .iter()
        .filter_map(|fp| fp.tool_name.as_deref())
        .collect();
    seq.push(curr);

    let n = seq.len();
    if n < 3 {
        return false;
    }

    // Immediate alternating cycle: ToolA -> ToolB -> ToolA
    if seq[n - 1] == seq[n - 3] && seq[n - 1] != seq[n - 2] {
        return true;
    }

    // 3 identical consecutive tool calls: ToolA -> ToolA -> ToolA
    if seq[n - 1] == seq[n - 2] && seq[n - 2] == seq[n - 3] {
        return true;
    }

    // General repeating cycle suffix of length k (2 <= k <= n / 2)
    let max_k = n / 2;
    for k in 2..=max_k {
        if seq[n - k..n] == seq[n - 2 * k..n - k] {
            return true;
        }
    }

    false
}

/// Evaluates whether the incoming fingerprint represents a deterministic loop
/// against the current session window, exempting tools in `tool_allowlist` from
/// `TriggerKind::ToolCycle`.
pub fn evaluate_turn_with_allowlist(
    state: &SessionState,
    fp: &TurnFingerprint,
    simhash_threshold: u32,
    tool_allowlist: &[String],
) -> Option<TriggerKind> {
    if state.window.is_empty() {
        return None;
    }

    // 1. Canonical JSON hash match (sorted keys, stripped whitespace)
    for prev in &state.window {
        if prev.canonical_json_hash == fp.canonical_json_hash {
            return Some(TriggerKind::Canonical);
        }
    }

    // 2. Structural AST hash match for code blocks
    if !fp.code_ast_hashes.is_empty() {
        for prev in &state.window {
            if prev
                .code_ast_hashes
                .iter()
                .any(|h| fp.code_ast_hashes.contains(h))
            {
                return Some(TriggerKind::AST);
            }
        }
    }

    // 3. Per-session tool-transition cycle (exempting allowlisted idempotent polling tools)
    let tool_exempt = fp
        .tool_name
        .as_deref()
        .map(|t| tool_allowlist.iter().any(|a| a.eq_ignore_ascii_case(t)))
        .unwrap_or(false);
    if !tool_exempt && detect_tool_cycle(state, &fp.tool_name) {
        return Some(TriggerKind::ToolCycle);
    }

    // 4. Fuzzy 64-bit SimHash match within Hamming distance threshold
    if fp.text_simhash != 0 {
        for prev in &state.window {
            if prev.text_simhash != 0
                && hamming_distance(prev.text_simhash, fp.text_simhash) <= simhash_threshold
            {
                return Some(TriggerKind::SimHash);
            }
        }
    }

    None
}

/// Backwards-compatible turn evaluator without a tool allowlist.
pub fn evaluate_turn(
    state: &SessionState,
    fp: &TurnFingerprint,
    simhash_threshold: u32,
) -> Option<TriggerKind> {
    evaluate_turn_with_allowlist(state, fp, simhash_threshold, &[])
}
