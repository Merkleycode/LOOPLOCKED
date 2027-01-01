use crate::types::{BreakerStage, SessionKey, SessionState, TurnFingerprint};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::{Duration, Instant};

struct Entry {
    state: SessionState,
    last_seq: u64,
}

struct Inner {
    map: HashMap<SessionKey, Entry>,
    order: VecDeque<(u64, SessionKey)>,
    next_seq: u64,
    evictions: u64,
    expirations: u64,
}

/// Strictly bounded in-memory session store enforcing LRU capacity and TTL expiration.
pub struct SessionStore {
    inner: Mutex<Inner>,
    max_sessions: usize,
    ttl: Duration,
    window_size: usize,
}

impl SessionStore {
    pub fn new(max_sessions: usize, ttl: Duration, window_size: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                map: HashMap::with_capacity(max_sessions.min(1024)),
                order: VecDeque::with_capacity(max_sessions.min(1024)),
                next_seq: 1,
                evictions: 0,
                expirations: 0,
            }),
            max_sessions: max_sessions.max(1),
            ttl,
            window_size: window_size.max(2),
        }
    }

    /// Returns a cloned snapshot of an unexpired session state, or a clean state if absent/expired.
    /// Does not mutate loop state so upstream errors (F6_UPSTREAM_ERR) never advance the breaker.
    pub fn snapshot(&self, key: &str, now: Instant) -> SessionState {
        let Ok(mut inner) = self.inner.lock() else {
            return SessionState::new(now);
        };
        if let Some(entry) = inner.map.get(key) {
            if now.duration_since(entry.state.last_seen) <= self.ttl {
                return entry.state.clone();
            }
            inner.map.remove(key);
            inner.expirations += 1;
        }
        SessionState::new(now)
    }

    /// Commits a turn fingerprint and breaker stage update under strict LRU + TTL bounds.
    pub fn commit(
        &self,
        key: &str,
        fp: TurnFingerprint,
        new_stage: BreakerStage,
        now: Instant,
    ) {
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };

        // Opportunistically expire front entries whose timestamps are stale.
        self.purge_expired_front(&mut inner, now, 8);

        let seq = inner.next_seq;
        inner.next_seq = inner.next_seq.wrapping_add(1);

        let updated_existing = if let Some(entry) = inner.map.get_mut(key) {
            let expired = now.duration_since(entry.state.last_seen) > self.ttl;
            if expired {
                entry.state = SessionState::new(now);
            }
            entry.state.last_seen = now;
            entry.state.breaker_stage = new_stage;
            if entry.state.window.len() >= self.window_size {
                entry.state.window.pop_front();
            }
            entry.state.window.push_back(fp.clone());
            entry.last_seq = seq;
            Some(expired)
        } else {
            None
        };
        if let Some(expired) = updated_existing {
            if expired {
                inner.expirations += 1;
            }
            inner.order.push_back((seq, key.to_string()));
            self.compact_order_if_needed(&mut inner);
            return;
        }

        // F4_LRU_FULL: evict expired/oldest live entries before inserting a new key.
        while inner.map.len() >= self.max_sessions {
            if !self.evict_one_lru(&mut inner, now) {
                break;
            }
        }

        let mut state = SessionState::new(now);
        state.breaker_stage = new_stage;
        state.window.push_back(fp);
        inner.map.insert(
            key.to_string(),
            Entry {
                state,
                last_seq: seq,
            },
        );
        inner.order.push_back((seq, key.to_string()));
        self.compact_order_if_needed(&mut inner);
    }

    fn purge_expired_front(&self, inner: &mut Inner, now: Instant, budget: usize) {
        let mut checked = 0;
        while checked < budget {
            let Some((seq, key)) = inner.order.front().cloned() else {
                break;
            };
            checked += 1;
            let should_pop = match inner.map.get(&key) {
                None => true,
                Some(entry) if entry.last_seq != seq => true,
                Some(entry) if now.duration_since(entry.state.last_seen) > self.ttl => {
                    inner.map.remove(&key);
                    inner.expirations += 1;
                    true
                }
                _ => false,
            };
            if should_pop {
                inner.order.pop_front();
            } else {
                break;
            }
        }
    }

    fn evict_one_lru(&self, inner: &mut Inner, now: Instant) -> bool {
        while let Some((seq, key)) = inner.order.pop_front() {
            if let Some(entry) = inner.map.get(&key) {
                if entry.last_seq == seq {
                    let expired = now.duration_since(entry.state.last_seen) > self.ttl;
                    inner.map.remove(&key);
                    if expired {
                        inner.expirations += 1;
                    } else {
                        inner.evictions += 1;
                    }
                    return true;
                }
            }
        }
        false
    }

    fn compact_order_if_needed(&self, inner: &mut Inner) {
        // Prevent stale sequence entries in `order` from growing unbounded on hot keys.
        let threshold = self.max_sessions.saturating_mul(4).max(64);
        if inner.order.len() > threshold {
            let mut active: Vec<(u64, String)> = inner
                .map
                .iter()
                .map(|(k, e)| (e.last_seq, k.clone()))
                .collect();
            active.sort_unstable_by_key(|(seq, _)| *seq);
            inner.order = active.into_iter().collect();
        }
    }

    pub fn len(&self) -> usize {
        self.inner.lock().map(|i| i.map.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn evictions(&self) -> u64 {
        self.inner.lock().map(|i| i.evictions).unwrap_or(0)
    }

    pub fn expirations(&self) -> u64 {
        self.inner.lock().map(|i| i.expirations).unwrap_or(0)
    }
}
