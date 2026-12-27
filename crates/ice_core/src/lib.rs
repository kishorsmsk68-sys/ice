//! ICE Rust Core — GIL-free multi-threaded utilities exposed to Python via PyO3.
//!
//! Tier 1 modules:
//!   - `compute_cache_key`   : deterministic SHA-256 short key (Asset Bus)
//!   - `redact_string`       : fast RegexSet-style secret/token redaction
//!   - `score_memory_turns`  : parallel (`rayon`) IDF + recency + importance + pin scorer

use crossbeam_channel::{bounded, Receiver, Sender, TryRecvError};
use pyo3::prelude::*;
use rayon::prelude::*;
use regex::Regex;
use rstar::{RTree, RTreeObject, AABB};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const STOP_WORDS: &[&str] = &[
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "on", "for", "with", "at", "by", "from", "as", "it", "this", "that",
    "and", "or", "but", "i", "me", "my", "you", "your", "we", "our", "do",
    "did", "does", "can", "could", "what", "how", "why", "when", "where",
];

fn token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[a-z0-9_]{2,}").expect("valid token regex"))
}

fn secret_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(sk-[a-z0-9_-]{12,}|hf_[a-z0-9]{12,}|gh[pousr]_[a-z0-9]{12,}|bearer\s+[a-z0-9._+/=-]{12,})")
            .expect("valid secret regex")
    })
}

fn tokenize(text: &str) -> HashSet<String> {
    let lower = text.to_lowercase();
    token_re()
        .find_iter(&lower)
        .map(|m| m.as_str())
        .filter(|t| !STOP_WORDS.contains(t))
        .map(str::to_string)
        .collect()
}

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pyfunction]
fn compute_cache_key(tool: &str, spec: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(tool.as_bytes());
    hasher.update(b":");
    hasher.update(spec.trim().as_bytes());
    let digest = hasher.finalize();
    digest.iter().take(8).map(|b| format!("{:02x}", b)).collect()
}

#[pyfunction]
fn redact_string(text: &str) -> String {
    secret_re().replace_all(text, "[REDACTED]").into_owned()
}

/// Parallel multi-signal memory scorer matching `SelectiveChatRetriever`.
/// Each turn tuple: (id, text, topic, importance, pinned, ts).
/// Returns sorted `Vec<(id, score)>` descending.
#[pyfunction]
fn score_memory_turns(
    query: &str,
    turns: Vec<(i64, String, String, f64, bool, f64)>,
    target_topic: &str,
    half_life_days: f64,
    now_ts: f64,
) -> Vec<(i64, f64)> {
    if turns.is_empty() {
        return Vec::new();
    }
    let q_tokens = tokenize(query);
    let topic_norm = target_topic.trim().to_lowercase();
    let decay_lambda = (2.0_f64).ln() / (half_life_days * 86400.0).max(1.0);
    let n_docs = turns.len() as f64;

    // Parallel tokenization
    let doc_tokens: Vec<HashSet<String>> = turns
        .par_iter()
        .map(|(_, text, topic, _, _, _)| tokenize(&format!("{} {}", text, topic)))
        .collect();

    // Document frequencies for query tokens
    let mut df: HashMap<&str, usize> = HashMap::new();
    for tok_set in &doc_tokens {
        for qt in &q_tokens {
            if tok_set.contains(qt) {
                *df.entry(qt.as_str()).or_insert(0) += 1;
            }
        }
    }

    let max_q_weight: f64 = q_tokens
        .iter()
        .map(|t| ((n_docs + 1.0) / (*df.get(t.as_str()).unwrap_or(&0) as f64 + 1.0)).ln() + 1.0)
        .sum::<f64>()
        .max(1.0);

    // Parallel scoring across CPU cores
    let mut scored: Vec<(i64, f64, f64)> = turns
        .par_iter()
        .zip(doc_tokens.par_iter())
        .filter_map(|((id, _, topic, importance, pinned, ts), tok_set)| {
            let topic_match = !topic_norm.is_empty() && topic.trim().to_lowercase() == topic_norm;
            let lexical = if !q_tokens.is_empty() {
                let overlap_w: f64 = q_tokens
                    .iter()
                    .filter(|t| tok_set.contains(*t))
                    .map(|t| ((n_docs + 1.0) / (*df.get(t.as_str()).unwrap_or(&0) as f64 + 1.0)).ln() + 1.0)
                    .sum();
                if overlap_w == 0.0 && !(*pinned && topic_match) {
                    return None;
                }
                overlap_w / max_q_weight
            } else {
                0.0
            };
            let age_s = (now_ts - *ts).max(0.0);
            let recency = (-decay_lambda * age_s).exp();
            let imp_norm = (*importance / 5.0).min(1.0);
            let topic_bonus = if topic_match { 1.0 } else { 0.0 };
            let pin_bonus = if *pinned { 0.30 } else { 0.0 };
            let score = 0.55 * lexical + 0.25 * recency + 0.15 * imp_norm + 0.05 * topic_bonus + pin_bonus;
            Some((*id, (score * 10000.0).round() / 10000.0, *ts))
        })
        .collect();

    scored.par_sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
    });
    scored.into_iter().map(|(id, score, _)| (id, score)).collect()
}

/// Lock-free bounded inter-agent event bus powered by `crossbeam-channel`.
#[pyclass]
struct EventBus {
    tx: Sender<(String, String)>,
    rx: Receiver<(String, String)>,
}

#[pymethods]
impl EventBus {
    #[new]
    #[pyo3(signature = (capacity=1024))]
    fn new(capacity: usize) -> Self {
        let (tx, rx) = bounded(capacity.max(1));
        Self { tx, rx }
    }

    fn publish(&self, topic: String, payload_json: String) -> bool {
        self.tx.try_send((topic, payload_json)).is_ok()
    }

    #[pyo3(signature = (max_items=64))]
    fn poll(&self, max_items: usize) -> Vec<(String, String)> {
        let mut out = Vec::with_capacity(max_items.min(64));
        for _ in 0..max_items {
            match self.rx.try_recv() {
                Ok(msg) => out.push(msg),
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
            }
        }
        out
    }

    fn __len__(&self) -> usize {
        self.rx.len()
    }
}

#[derive(Clone)]
struct BBoxEntry {
    id: String,
    min: [f64; 3],
    max: [f64; 3],
}

impl RTreeObject for BBoxEntry {
    type Envelope = AABB<[f64; 3]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners(self.min, self.max)
    }
}

/// Fast R*-tree 2D/3D spatial collision & UI hit-test index (`rstar`).
#[pyclass]
struct SpatialIndex3D {
    tree: RTree<BBoxEntry>,
}

#[pymethods]
impl SpatialIndex3D {
    #[new]
    fn new() -> Self {
        Self { tree: RTree::new() }
    }

    fn insert(&mut self, id: String, min_xyz: [f64; 3], max_xyz: [f64; 3]) {
        self.tree.insert(BBoxEntry {
            id,
            min: min_xyz,
            max: max_xyz,
        });
    }

    fn query_overlaps(&self, min_xyz: [f64; 3], max_xyz: [f64; 3]) -> Vec<String> {
        let env = AABB::from_corners(min_xyz, max_xyz);
        self.tree
            .locate_in_envelope_intersecting(&env)
            .map(|e| e.id.clone())
            .collect()
    }

    fn __len__(&self) -> usize {
        self.tree.size()
    }
}

/// Parallel byte-buffer motion/change ratio (0.0..=1.0) for screen monitoring.
#[pyfunction]
#[pyo3(signature = (prev, curr, threshold=12))]
fn frame_diff_ratio(prev: &[u8], curr: &[u8], threshold: u8) -> f64 {
    let n = prev.len().min(curr.len());
    if n == 0 {
        return 0.0;
    }
    let changed: usize = prev[..n]
        .par_iter()
        .zip(curr[..n].par_iter())
        .filter(|(a, b)| a.abs_diff(**b) > threshold)
        .count();
    changed as f64 / n as f64
}

/// Parallel grayscale frame metrics: (mean_luma, contrast_std, edge_density).
#[pyfunction]
fn frame_luma_contrast_edges(gray: &[u8], width: usize, height: usize) -> (f64, f64, f64) {
    let n = gray.len().min(width.saturating_mul(height));
    if n == 0 || width < 3 || height < 3 {
        return (0.0, 0.0, 0.0);
    }
    let slice = &gray[..n];
    let sum: f64 = slice.par_iter().map(|&v| v as f64).sum();
    let mean = sum / n as f64;
    let var_sum: f64 = slice
        .par_iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum();
    let std = (var_sum / n as f64).sqrt();

    let interior_rows = height - 2;
    let edge_sum: f64 = (1..height - 1)
        .into_par_iter()
        .map(|y| {
            let row = y * width;
            let mut local = 0.0_f64;
            for x in 1..width - 1 {
                let i = row + x;
                let gx = (slice[i + 1] as f64 - slice[i - 1] as f64).abs();
                let gy = (slice[i + width] as f64 - slice[i - width] as f64).abs();
                local += gx + gy;
            }
            local
        })
        .sum();
    let edge_density = edge_sum / ((interior_rows * (width - 2)) as f64);
    (
        (mean * 100.0).round() / 100.0,
        (std * 100.0).round() / 100.0,
        (edge_density * 100.0).round() / 100.0,
    )
}

#[pymodule]
fn ice_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(compute_cache_key, m)?)?;
    m.add_function(wrap_pyfunction!(redact_string, m)?)?;
    m.add_function(wrap_pyfunction!(score_memory_turns, m)?)?;
    m.add_function(wrap_pyfunction!(frame_diff_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(frame_luma_contrast_edges, m)?)?;
    m.add_class::<EventBus>()?;
    m.add_class::<SpatialIndex3D>()?;
    Ok(())
}
