"""Selective, low-RAM active chat memory retriever with multi-signal sorting.

Stores chat turns in SQLite and retrieves only the Top-K most relevant snippets
within a strict character/token budget using:
  - Lexical relevance (IDF-weighted token overlap)
  - Recency decay (newer turns score higher)
  - Topic match bonus (e.g. '3d', 'blender', 'whatsapp', 'idea')
  - Importance / pinned boost (keeps key ideas & preferences easy to recall)
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "on", "for", "with", "at", "by", "from", "as", "it", "this", "that",
    "and", "or", "but", "i", "me", "my", "you", "your", "we", "our", "do",
    "did", "does", "can", "could", "what", "how", "why", "when", "where",
})

_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")


def _tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOP_WORDS]


@dataclass(frozen=True)
class MemoryHit:
    id: int
    role: str
    text: str
    topic: str
    ts: float
    importance: float
    pinned: bool
    score: float


class SelectiveChatRetriever:
    """Fast SQLite-backed selective chat memory with zero LLM token overhead."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        default_path = Path(__file__).resolve().parent.parent.parent / "data" / "chat_memory.db"
        self.db_path = Path(db_path) if db_path else default_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chat_turns (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        role TEXT NOT NULL,
                        text TEXT NOT NULL,
                        topic TEXT NOT NULL DEFAULT '',
                        importance REAL NOT NULL DEFAULT 1.0,
                        pinned INTEGER NOT NULL DEFAULT 0,
                        ts REAL NOT NULL
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_topic ON chat_turns(topic)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_ts ON chat_turns(ts DESC)")
                conn.commit()
            finally:
                conn.close()

    def add_turn(
        self,
        role: str,
        text: str,
        *,
        topic: str = "",
        importance: float = 1.0,
        pinned: bool = False,
        ts: Optional[float] = None,
    ) -> int:
        clean = (text or "").strip()
        if not clean:
            raise ValueError("text cannot be empty")
        now = float(ts if ts is not None else time.time())
        imp = max(0.1, min(float(importance), 5.0))
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO chat_turns (role, text, topic, importance, pinned, ts)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (role.strip() or "user", clean, topic.strip().lower(), imp, 1 if pinned else 0, now),
                )
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def seed_from_markdown(self, md_path: Path | str, *, topic: str = "idea", pinned: bool = True) -> int:
        """Import `## ` sections from a markdown file (e.g. IDEA_BANK.md) as pinned memory."""
        path = Path(md_path)
        if not path.exists():
            return 0
        raw = path.read_text(encoding="utf-8")
        sections = [s.strip() for s in re.split(r"(?m)^##\s+", raw) if s.strip()]
        # Skip document preamble if it doesn't start with a section header
        if sections and not raw.lstrip().startswith("## "):
            sections = sections[1:]
        added = 0
        for sec in sections:
            lines = [ln.strip() for ln in sec.splitlines() if ln.strip() and not ln.strip().startswith("---")]
            summary = " | ".join(lines)[:400]
            if summary:
                self.add_turn("memory", summary, topic=topic, importance=2.5, pinned=pinned)
                added += 1
        return added

    def retrieve(
        self,
        query: str,
        *,
        topic: Optional[str] = None,
        top_k: int = 3,
        max_chars: int = 600,
        candidate_limit: int = 400,
        half_life_days: float = 14.0,
        now: Optional[float] = None,
    ) -> List[MemoryHit]:
        """Return Top-K sorted memory hits within `max_chars` budget."""
        q_tokens = set(_tokenize(query))
        target_topic = (topic or "").strip().lower()
        ref_now = float(now if now is not None else time.time())
        decay_lambda = math.log(2.0) / max(half_life_days * 86400.0, 1.0)

        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT id, role, text, topic, importance, pinned, ts
                    FROM chat_turns
                    ORDER BY pinned DESC, ts DESC
                    LIMIT ?
                    """,
                    (int(candidate_limit),),
                ).fetchall()
            finally:
                conn.close()

        if not rows:
            return []

        # Fast multi-threaded Rust path via `ice_core` (PyO3 + rayon) when built
        try:
            import ice_core

            row_map = {int(r["id"]): r for r in rows}
            rust_in = [
                (int(r["id"]), str(r["text"]), str(r["topic"]), float(r["importance"]), bool(r["pinned"]), float(r["ts"]))
                for r in rows
            ]
            rust_scores = ice_core.score_memory_turns(query, rust_in, target_topic, float(half_life_days), ref_now)
            scored: List[MemoryHit] = [
                MemoryHit(
                    id=rid,
                    role=str(row_map[rid]["role"]),
                    text=str(row_map[rid]["text"]),
                    topic=str(row_map[rid]["topic"]),
                    ts=float(row_map[rid]["ts"]),
                    importance=float(row_map[rid]["importance"]),
                    pinned=bool(row_map[rid]["pinned"]),
                    score=rscore,
                )
                for rid, rscore in rust_scores
            ]
        except ImportError:
            # Compute document frequency across candidate pool for lightweight IDF weighting
            doc_tokens: List[set[str]] = [set(_tokenize(r["text"] + " " + r["topic"])) for r in rows]
            n_docs = len(rows)
            df: Dict[str, int] = {}
            for tok_set in doc_tokens:
                for tok in q_tokens & tok_set:
                    df[tok] = df.get(tok, 0) + 1

            max_q_weight = sum(math.log((n_docs + 1.0) / (df.get(t, 0) + 1.0)) + 1.0 for t in q_tokens) or 1.0

            scored = []
            for r, tok_set in zip(rows, doc_tokens):
                overlap_tokens = q_tokens & tok_set
                is_pinned = bool(r["pinned"])
                topic_match = bool(target_topic and r["topic"] == target_topic)

                if q_tokens:
                    overlap_w = sum(math.log((n_docs + 1.0) / (df.get(t, 0) + 1.0)) + 1.0 for t in overlap_tokens)
                    lexical = overlap_w / max_q_weight
                    # Drop completely unrelated unpinned turns to keep context clean
                    if lexical == 0.0 and not (is_pinned and topic_match):
                        continue
                else:
                    lexical = 0.0

                age_s = max(0.0, ref_now - float(r["ts"]))
                recency = math.exp(-decay_lambda * age_s)
                importance_norm = min(float(r["importance"]) / 5.0, 1.0)
                topic_bonus = 1.0 if topic_match else 0.0
                pin_bonus = 0.30 if is_pinned else 0.0

                score = (0.55 * lexical) + (0.25 * recency) + (0.15 * importance_norm) + (0.05 * topic_bonus) + pin_bonus
                scored.append(
                    MemoryHit(
                        id=int(r["id"]),
                        role=str(r["role"]),
                        text=str(r["text"]),
                        topic=str(r["topic"]),
                        ts=float(r["ts"]),
                        importance=float(r["importance"]),
                        pinned=is_pinned,
                        score=round(score, 4),
                    )
                )

            scored.sort(key=lambda h: (h.score, h.ts), reverse=True)

        # Deduplicate exact/normalized texts and enforce strict top_k + max_chars budget
        selected: List[MemoryHit] = []
        seen_norm: set[str] = set()
        used_chars = 0
        for hit in scored:
            norm = " ".join(hit.text.lower().split())
            if norm in seen_norm:
                continue
            snippet_len = len(hit.text) + 20
            if used_chars + snippet_len > max_chars:
                continue
            seen_norm.add(norm)
            selected.append(hit)
            used_chars += snippet_len
            if len(selected) >= top_k:
                break
        return selected

    def format_context(
        self,
        query: str,
        *,
        topic: Optional[str] = None,
        top_k: int = 3,
        max_chars: int = 600,
    ) -> str:
        """Format retrieved memory hits as a compact context block for Ollama."""
        hits = self.retrieve(query, topic=topic, top_k=top_k, max_chars=max_chars)
        if not hits:
            return ""
        lines = [f"[{h.topic or h.role}] {h.text}" for h in hits]
        return "Relevant memory:\n" + "\n".join(f"- {ln}" for ln in lines)
