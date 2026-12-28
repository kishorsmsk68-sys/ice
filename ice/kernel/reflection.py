"""
ice/kernel/reflection.py
────────────────────────
Asynchronous Failure Reflection (Reflexion) layer.

When an action or plan fails verification, this module records a structured
lesson to SQLite in a non-blocking background daemon thread.

Properties:
  - 0ms latency impact on voice response (fully asynchronous)
  - Lessons carry confidence scores (0.0 to 1.0) and 45-day expiration
  - Advisory retrieval: loaded as context hints into future planning turns
  - Screen text cannot plant lessons (prevents memory poisoning)
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import List, Optional
from loguru import logger

from ice.kernel.models import LessonRecord


_DB_PATH = Path.home() / ".ice" / "reflexion_memory.db"
_DB_LOCK = threading.Lock()


def _init_db() -> None:
    """Initialize the SQLite lesson table if it does not exist."""
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _DB_LOCK:
        conn = sqlite3.connect(str(_DB_PATH))
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS lessons (
                id TEXT PRIMARY KEY,
                situation TEXT NOT NULL,
                failed_action TEXT NOT NULL,
                observed_outcome TEXT NOT NULL,
                lesson TEXT NOT NULL,
                evidence_count INTEGER DEFAULT 1,
                confidence REAL DEFAULT 0.5,
                created_at REAL,
                expires_at REAL
            )
        """)
        conn.commit()
        conn.close()


def _generate_lesson_text(situation: str, failed_action: str, outcome: str) -> str:
    """Derive a concise 1-sentence takeaway from verifier evidence."""
    # Fast heuristic rule extractor
    out_lower = outcome.lower()
    if "not found" in out_lower or "no results" in out_lower:
        return f"Target was not found with '{failed_action}'. Verify contact name spelling or alternative alias."
    if "timeout" in out_lower or "timed out" in out_lower:
        return f"Action '{failed_action}' timed out. Give the window longer to load or check if application is responding."
    if "permission" in out_lower or "denied" in out_lower:
        return f"Action '{failed_action}' was denied. Check accessibility permissions or ask user for confirmation."
    if failed_action == "mcp_call":
        return f"Verify the mcp_call tool arguments and schema for '{situation}'. Ensure arguments match the expected parameter types and ISO formats."

    return f"Avoid repeating '{failed_action}' in '{situation}'. Try alternative search or key shortcut."


def _async_writer(situation: str, failed_action: str, outcome: str) -> None:
    """Background worker function writing to SQLite."""
    try:
        _init_db()
        lesson_text = _generate_lesson_text(situation, failed_action, outcome)
        record = LessonRecord(
            situation=situation[:200],
            failed_action=failed_action[:120],
            observed_outcome=outcome[:200],
            lesson=lesson_text,
            confidence=0.6,
            created_at=time.time(),
            expires_at=time.time() + (45 * 86400)
        )

        with _DB_LOCK:
            conn = sqlite3.connect(str(_DB_PATH))
            cur = conn.cursor()
            
            # Check for existing similar lesson to increment evidence count
            cur.execute("SELECT id, evidence_count, confidence FROM lessons WHERE situation = ? AND failed_action = ?",
                        (record.situation, record.failed_action))
            row = cur.fetchone()
            if row:
                lid, count, conf = row
                new_conf = min(0.95, conf + 0.1)
                cur.execute("UPDATE lessons SET evidence_count = ?, confidence = ?, expires_at = ? WHERE id = ?",
                            (count + 1, new_conf, record.expires_at, lid))
            else:
                cur.execute("""
                    INSERT INTO lessons (id, situation, failed_action, observed_outcome, lesson, evidence_count, confidence, created_at, expires_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (record.id, record.situation, record.failed_action, record.observed_outcome,
                      record.lesson, record.evidence_count, record.confidence, record.created_at, record.expires_at))
            
            conn.commit()
            conn.close()

        logger.info(f"[Reflexion] 📝 Lesson recorded in background: '{lesson_text}'")
    except Exception as e:
        logger.warning(f"[Reflexion] Background lesson recording failed: {e}")


def record_failure_lesson(situation: str, failed_action: str, observed_outcome: str) -> None:
    """
    Public entry point: launches background thread to record lesson.
    Returns immediately with 0ms blocking.
    """
    t = threading.Thread(
        target=_async_writer,
        args=(situation, failed_action, observed_outcome),
        daemon=True,
        name="reflexion-worker"
    )
    t.start()


def get_relevant_lesson(situation: str) -> Optional[str]:
    """
    Retrieves the highest-confidence unexpired lesson matching the situation keyword.
    """
    try:
        _init_db()
        now = time.time()
        sit_lower = situation.lower()

        with _DB_LOCK:
            conn = sqlite3.connect(str(_DB_PATH))
            cur = conn.cursor()
            cur.execute("""
                SELECT lesson, confidence FROM lessons
                WHERE expires_at > ? AND confidence >= 0.5
                ORDER BY confidence DESC, evidence_count DESC
                LIMIT 5
            """, (now,))
            rows = cur.fetchall()
            conn.close()

            # Keyword search
            for lesson, conf in rows:
                words = [w for w in sit_lower.split() if len(w) > 3]
                if any(w in lesson.lower() for w in words):
                    logger.debug(f"[Reflexion] Retrieved advisory lesson ({conf*100:.0f}% conf): {lesson}")
                    return lesson

    except Exception as e:
        logger.debug(f"[Reflexion] Lesson retrieval error: {e}")

    return None


def clear_lessons(situation_filter: Optional[str] = None) -> None:
    """
    Clear lessons from the reflexion database.
    If situation_filter is provided, clears only matching lessons, else clears all.
    """
    try:
        _init_db()
        with _DB_LOCK:
            conn = sqlite3.connect(str(_DB_PATH))
            cur = conn.cursor()
            if situation_filter:
                cur.execute("DELETE FROM lessons WHERE situation LIKE ?", (f"%{situation_filter}%",))
            else:
                cur.execute("DELETE FROM lessons")
            conn.commit()
            conn.close()
        logger.info("[Reflexion] Lessons database cleared successfully.")
    except Exception as e:
        logger.warning(f"[Reflexion] Failed to clear lessons: {e}")

