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

fn sep_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\s*(?:,\s*(?:and\s+|then\s+)?|\s+and\s+|\s+then\s+|\s+also\s+|\s*&\s*)\s*")
            .expect("valid sep regex")
    })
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

/// Split a multi-target voice/text command into atomic sub-commands.
/// Example: "open youtube, gemini, chatgpt and calculator and notepad"
///       -> ["open youtube", "open gemini", "open chatgpt", "open calculator", "open notepad"]
#[pyfunction]
fn split_multi_command(text: &str) -> Vec<String> {
    let cleaned = text.trim();
    if cleaned.is_empty() {
        return Vec::new();
    }
    let raw_parts: Vec<String> = sep_re()
        .split(cleaned)
        .map(|s| s.trim().trim_matches('.').trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if raw_parts.len() <= 1 {
        return raw_parts;
    }

    let leading_verbs = ["open", "close", "launch", "start", "minimize", "maximize", "delete", "create", "remove"];
    let first_lower = raw_parts[0].to_lowercase();
    let active_verb = leading_verbs
        .iter()
        .find(|v| first_lower.starts_with(&format!("{} ", v)))
        .copied();

    let mut out = Vec::with_capacity(raw_parts.len());
    for (idx, part) in raw_parts.iter().enumerate() {
        if idx == 0 {
            out.push(part.clone());
            continue;
        }
        let pl = part.to_lowercase();
        let has_verb = leading_verbs.iter().any(|v| pl.starts_with(&format!("{} ", v)));
        if !has_verb {
            if let Some(v) = active_verb {
                // Avoid duplicating filler words like "also open"
                out.push(format!("{} {}", v, part));
                continue;
            }
        }
        out.push(part.clone());
    }
    out
}

/// Fast Google AI Edge Gallery-style progressive-disclosure SKILL.md matcher.
/// `skills`: Vec<(name, description)>. Returns top matching skill names descending.
#[pyfunction]
#[pyo3(signature = (prompt, skills, top_k=2))]
fn match_skills(prompt: &str, skills: Vec<(String, String)>, top_k: usize) -> Vec<String> {
    if skills.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let p_tokens = tokenize(prompt);
    if p_tokens.is_empty() {
        return Vec::new();
    }
    let mut scored: Vec<(String, usize)> = skills
        .par_iter()
        .filter_map(|(name, desc)| {
            let s_tokens = tokenize(&format!("{} {}", name.replace('-', " "), desc));
            let name_tokens = tokenize(&name.replace('-', " "));
            let desc_hits = p_tokens.intersection(&s_tokens).count();
            let name_hits = p_tokens.intersection(&name_tokens).count();
            let total = desc_hits + (name_hits * 2);
            if total > 0 {
                Some((name.clone(), total))
            } else {
                None
            }
        })
        .collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.into_iter().take(top_k).map(|(n, _)| n).collect()
}

fn is_protected_system_path_single(path: &std::path::Path) -> bool {
    let raw = path.to_string_lossy().replace('/', "\\").to_lowercase();
    // Strip Windows extended-length prefix (\\?\) before checking
    let norm = raw.strip_prefix("\\\\?\\").unwrap_or(&raw);
    let trimmed = norm.trim_end_matches('\\');
    if trimmed.is_empty() {
        return true;
    }
    // Extract optional drive prefix (e.g. "c:") and lexically normalize '.' / '..'
    let (has_drive, rest) = if trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':' {
        (true, &trimmed[2..])
    } else {
        (false, trimmed)
    };
    let mut parts: Vec<&str> = Vec::new();
    for seg in rest.split('\\') {
        match seg {
            "" | "." => continue,
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    // Block drive roots like "c:" or "d:" (or traversal up to root)
    if parts.is_empty() && has_drive {
        return true;
    }
    if parts.is_empty() {
        return false;
    }
    // Block core Windows system directories on any drive root (e.g. C:\Windows)
    let top = parts[0];
    if matches!(
        top,
        "windows"
            | "program files"
            | "program files (x86)"
            | "programdata"
            | "recovery"
            | "system volume information"
            | "$recycle.bin"
            | "perflogs"
            | "boot"
    ) {
        return true;
    }
    // Block sensitive user profile dirs for ANY username (<drive>\Users\<user>\...)
    if parts.len() >= 3 && top == "users" {
        let user_sub = parts[2];
        if matches!(user_sub, ".ssh" | ".gnupg" | ".aws" | ".kube") {
            return true;
        }
        if user_sub == ".config" && parts.get(3) == Some(&"gcloud") {
            return true;
        }
    }
    // Block git metadata directories anywhere
    if parts.iter().any(|p| *p == ".git") {
        return true;
    }
    false
}

fn is_protected_system_path(path: &std::path::Path) -> bool {
    if is_protected_system_path_single(path) {
        return true;
    }
    // Also check canonical target to catch symlinks/junctions pointing at protected paths
    if let Ok(canon) = std::fs::canonicalize(path) {
        if is_protected_system_path_single(&canon) {
            return true;
        }
    }
    false
}

#[pyfunction]
#[pyo3(signature = (dir_path, limit=100))]
fn fs_list_dir(dir_path: &str, limit: usize) -> PyResult<Vec<(String, bool, u64)>> {
    let entries = std::fs::read_dir(dir_path)
        .map_err(|e| pyo3::exceptions::PyOSError::new_err(e.to_string()))?;
    let mut out = Vec::new();
    for entry in entries.flatten().take(limit) {
        let name = entry.file_name().to_string_lossy().to_string();
        let meta = entry.metadata();
        let (is_dir, size) = match meta {
            Ok(m) => (m.is_dir(), if m.is_dir() { 0 } else { m.len() }),
            Err(_) => (false, 0),
        };
        out.push((name, is_dir, size));
    }
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.to_lowercase().cmp(&b.0.to_lowercase())));
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (root_path, query, max_results=25))]
fn fs_find_files(root_path: &str, query: &str, max_results: usize) -> Vec<String> {
    let q = query.trim().to_lowercase();
    if q.is_empty() || max_results == 0 {
        return Vec::new();
    }
    let mut results = Vec::new();
    let mut stack = vec![std::path::PathBuf::from(root_path)];
    while let Some(dir) = stack.pop() {
        if results.len() >= max_results {
            break;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let fname = entry.file_name().to_string_lossy().to_lowercase();
            if fname.contains(&q) {
                results.push(p.to_string_lossy().to_string());
                if results.len() >= max_results {
                    break;
                }
            }
            if p.is_dir() && fname != ".git" && fname != "node_modules" && fname != "target" {
                stack.push(p);
            }
        }
    }
    results
}

#[pyfunction]
fn fs_create_dir(dir_path: &str) -> PyResult<bool> {
    let p = std::path::Path::new(dir_path);
    if is_protected_system_path(p) {
        return Ok(false);
    }
    std::fs::create_dir_all(p)
        .map_err(|e| pyo3::exceptions::PyOSError::new_err(e.to_string()))?;
    Ok(true)
}

#[pyfunction]
#[pyo3(signature = (file_path, content=""))]
fn fs_create_file(file_path: &str, content: &str) -> PyResult<bool> {
    let p = std::path::Path::new(file_path);
    if is_protected_system_path(p) {
        return Ok(false);
    }
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    std::fs::write(p, content)
        .map_err(|e| pyo3::exceptions::PyOSError::new_err(e.to_string()))?;
    Ok(true)
}

#[pyfunction]
fn fs_rename_or_move(src: &str, dst: &str) -> PyResult<bool> {
    let ps = std::path::Path::new(src);
    let pd = std::path::Path::new(dst);
    if is_protected_system_path(ps) || is_protected_system_path(pd) {
        return Ok(false);
    }
    std::fs::rename(ps, pd)
        .map_err(|e| pyo3::exceptions::PyOSError::new_err(e.to_string()))?;
    Ok(true)
}

/// Freefall/Skydive-style safety-gated delete:
/// blocks system paths and requires `confirm_delete=True`.
#[pyfunction]
#[pyo3(signature = (target_path, confirm_delete=false))]
fn fs_safe_delete(target_path: &str, confirm_delete: bool) -> (bool, String) {
    let p = std::path::Path::new(target_path);
    if is_protected_system_path(p) {
        return (false, format!("BLOCKED: protected system path '{}'", target_path));
    }
    if !p.exists() {
        return (false, format!("Path not found: '{}'", target_path));
    }
    if !confirm_delete {
        return (false, format!("CONFIRM_REQUIRED: delete '{}'", target_path));
    }
    let res = if p.is_dir() {
        std::fs::remove_dir_all(p)
    } else {
        std::fs::remove_file(p)
    };
    match res {
        Ok(()) => (true, format!("Deleted '{}'", target_path)),
        Err(e) => (false, format!("Delete failed: {}", e)),
    }
}

#[pymodule]
fn ice_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(compute_cache_key, m)?)?;
    m.add_function(wrap_pyfunction!(redact_string, m)?)?;
    m.add_function(wrap_pyfunction!(score_memory_turns, m)?)?;
    m.add_function(wrap_pyfunction!(frame_diff_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(frame_luma_contrast_edges, m)?)?;
    m.add_function(wrap_pyfunction!(split_multi_command, m)?)?;
    m.add_function(wrap_pyfunction!(match_skills, m)?)?;
    m.add_function(wrap_pyfunction!(fs_list_dir, m)?)?;
    m.add_function(wrap_pyfunction!(fs_find_files, m)?)?;
    m.add_function(wrap_pyfunction!(fs_create_dir, m)?)?;
    m.add_function(wrap_pyfunction!(fs_create_file, m)?)?;
    m.add_function(wrap_pyfunction!(fs_rename_or_move, m)?)?;
    m.add_function(wrap_pyfunction!(fs_safe_delete, m)?)?;
    m.add_class::<EventBus>()?;
    m.add_class::<SpatialIndex3D>()?;
    Ok(())
}
