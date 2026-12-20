//! Diagnostic and golden-harness hook bus mirroring `captures/manifest.jsonl`.

use std::collections::HashMap;

/// One captured tensor dump from a hook point.
#[derive(Debug, Clone)]
pub struct Dump {
    pub call: usize,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Optional per-tag tensor capture bus.
///
/// When disabled, `record` is a single branch with zero allocation.
/// When enabled, records up to `max_calls` dumps per tag (call 0 = prefill,
/// calls 1.. = decode steps), matching the golden capture kit's `GOLDEN_MAX_CALLS=4`.
#[derive(Debug, Default)]
pub struct HookBus {
    enabled: bool,
    max_calls: usize,
    counts: HashMap<String, usize>,
    dumps: HashMap<String, Vec<Dump>>,
}

impl HookBus {
    pub fn disabled() -> Self {
        Self::default()
    }

    pub fn recording(max_calls: usize) -> Self {
        Self {
            enabled: true,
            max_calls,
            counts: HashMap::new(),
            dumps: HashMap::new(),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn record(&mut self, tag: &str, shape: &[usize], data: &[f32]) {
        if !self.enabled {
            return;
        }
        let c = self.counts.entry(tag.to_string()).or_insert(0);
        let call = *c;
        *c += 1;
        if call < self.max_calls {
            self.dumps.entry(tag.to_string()).or_default().push(Dump {
                call,
                shape: shape.to_vec(),
                data: data.to_vec(),
            });
        }
    }

    pub fn dumps(&self) -> &HashMap<String, Vec<Dump>> {
        &self.dumps
    }

    pub fn get(&self, tag: &str, call: usize) -> Option<&Dump> {
        self.dumps
            .get(tag)
            .and_then(|v| v.iter().find(|d| d.call == call))
    }
}
