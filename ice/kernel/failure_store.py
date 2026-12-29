"""
ice/kernel/failure_store.py
============================
Persistent Failure & Success Memory for ICE AI.

Every action failure is stored in SQLite so ICE NEVER repeats the same
mistake across sessions. Every successful recovery is also stored so ICE
can short-circuit to the known fix next time.

Schema
------
failures(id, task_text, action_json, error_class, error_msg,
         app_name, screenshot_hash, timestamp, resolved_by, resolved_action)

success_patterns(id, task_text, action_sequence_json,
                 app_name, success_count, last_used)

PII Safety
----------
task_text is scrubbed before storage:
  - email addresses     → [REDACTED_EMAIL]
  - phone numbers       → [REDACTED_PHONE]
  - passwords/tokens    → [REDACTED_CRED]
  - API keys (nvapi-..) → [REDACTED_KEY]
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from loguru import logger

# ── Storage path ──────────────────────────────────────────────────────────────
DB_PATH = Path.home() / ".ice" / "failures.db"

# ── PII redaction patterns ────────────────────────────────────────────────────
_PII_PATTERNS = [
    (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',   "[REDACTED_EMAIL]"),
    (r'\b(?:\+?\d[\d\s\-]{8,13}\d)\b',                          "[REDACTED_PHONE]"),
    (r'(?i)(password|passwd|pass|pwd|token|secret|apikey|api_key)\s*[:=]\s*\S+', "[REDACTED_CRED]"),
    (r'nvapi-[A-Za-z0-9_\-]{20,}',                              "[REDACTED_KEY]"),
    (r'sk-[A-Za-z0-9]{32,}',                                    "[REDACTED_KEY]"),
]


def _scrub(text: str) -> str:
    """Strip PII from text before writing to disk."""
    for pattern, replacement in _PII_PATTERNS:
        text = re.sub(pattern, replacement, text)
    return text[:500]  # cap length


# ── Database bootstrap ────────────────────────────────────────────────────────

def _get_db() -> sqlite3.Connection:
    """Open (or create) the failures database. Thread-safe via check_same_thread=False."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=5.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")  # allow concurrent reads while writing
    con.execute("""
        CREATE TABLE IF NOT EXISTS failures (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            task_text        TEXT NOT NULL,
            action_json      TEXT,
            error_class      TEXT,
            error_msg        TEXT,
            app_name         TEXT DEFAULT '',
            screenshot_hash  TEXT DEFAULT '',
            timestamp        TEXT NOT NULL,
            resolved_by      TEXT,
            resolved_action  TEXT
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS success_patterns (
            id                   INTEGER PRIMARY KEY AUTOINCREMENT,
            task_text            TEXT NOT NULL,
            action_sequence_json TEXT,
            app_name             TEXT DEFAULT '',
            success_count        INTEGER DEFAULT 1,
            last_used            TEXT NOT NULL
        )
    """)
    con.execute("CREATE INDEX IF NOT EXISTS idx_failures_app ON failures(app_name)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_success_task ON success_patterns(task_text)")
    con.commit()
    return con


# ── Public API ────────────────────────────────────────────────────────────────

def log_failure(
    task_text: str,
    action: dict,
    error_class: str,
    error_msg: str = "",
    app_name: str = "",
    screenshot=None,
) -> None:
    """
    Persist a failure record immediately after a failed action.
    Call this on EVERY failure — even ones the waterfall recovers from.

    Args:
        task_text:   The natural-language command that was being executed.
        action:      The action dict {action, params} that failed.
        error_class: ErrorClass enum value as string.
        error_msg:   Exception message or verifier reason string.
        app_name:    Active application at time of failure (optional).
        screenshot:  PIL Image for perceptual hash (optional).
    """
    screenshot_hash = ""
    if screenshot is not None:
        try:
            import numpy as np
            arr = np.array(screenshot.resize((64, 64))).astype(np.uint8)
            screenshot_hash = hashlib.md5(arr.tobytes()).hexdigest()
        except Exception:
            pass

    try:
        with _get_db() as con:
            con.execute(
                """INSERT INTO failures
                   (task_text, action_json, error_class, error_msg,
                    app_name, screenshot_hash, timestamp)
                   VALUES (?,?,?,?,?,?,?)""",
                (
                    _scrub(task_text),
                    json.dumps(action),
                    str(error_class),
                    _scrub(str(error_msg)),
                    app_name[:100],
                    screenshot_hash,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        logger.debug(f"[FailureStore] Logged failure: {error_class} in '{app_name}'")
    except Exception as exc:
        logger.warning(f"[FailureStore] Could not write failure record: {exc}")


def search_failures(task_text: str, app_name: str = "", limit: int = 5, resolved_only: bool = True) -> list[dict]:
    """
    Find similar past failures that were logged.
    If resolved_only is True, returns only failures that have a remediation strategy recorded.
    Uses word-overlap similarity and app-context scoring.
    """
    try:
        import re
        query_words = set(re.findall(r"\w+", task_text.lower()))
        with _get_db() as con:
            sql = """SELECT task_text, error_class, error_msg, app_name, resolved_by, resolved_action
                     FROM failures """
            if resolved_only:
                sql += "WHERE resolved_by IS NOT NULL "
            sql += "ORDER BY timestamp DESC LIMIT 300"
            rows = con.execute(sql).fetchall()

        results = []
        for row in rows:
            stored_words = set(re.findall(r"\w+", row["task_text"].lower()))
            if not stored_words:
                continue
            overlap = len(query_words & stored_words) / max(len(query_words), 1)
            score = overlap

            # App context bonus
            row_app = (row["app_name"] or "").lower()
            if app_name and row_app and (app_name.lower() in row_app or row_app in app_name.lower()):
                score += 0.3
            if row["resolved_by"]:
                score += 0.1

            if score >= 0.35:
                results.append({
                    "error_class":      row["error_class"],
                    "error_msg":        row["error_msg"],
                    "app_name":         row["app_name"],
                    "resolved_by":      row["resolved_by"],
                    "resolved_action":  row["resolved_action"],
                    "similarity":       score,
                })

        # Sort by similarity descending
        results.sort(key=lambda r: r["similarity"], reverse=True)
        return results[:limit]

    except Exception as exc:
        logger.warning(f"[FailureStore] search_failures error: {exc}")
        return []


def get_failure_reflection_context(task_text: str, app_name: str = "", limit: int = 3) -> str:
    """
    Reflexion Verbal Memory retrieval contract:
    Retrieves relevant past failure lessons and formats them as a prompt context block.
    """
    failures = search_failures(task_text, app_name=app_name, limit=limit, resolved_only=False)
    if not failures:
        return ""

    lines = ["[REFLEXION MEMORY: Lessons from past failures on similar tasks]"]
    for f in failures:
        err_cls = f.get("error_class") or "FAILURE"
        err_msg = (f.get("error_msg") or "Operation failed")[:100]
        f_app = f.get("app_name") or app_name or "application"
        if f.get("resolved_by"):
            res_by = f["resolved_by"]
            res_act = f.get("resolved_action")
            action_desc = f" ({res_act})" if res_act else ""
            lines.append(f"- Previous failure ({err_cls}): '{err_msg}' in '{f_app}' -> Remediation: {res_by}{action_desc}")
        else:
            lines.append(f"- Previous failure ({err_cls}): '{err_msg}' in '{f_app}' -> Note: Avoid repeating this exact action sequence")
    lines.append("[END REFLEXION MEMORY]")
    return "\n".join(lines)


def clear_failures(task_filter: Optional[str] = None) -> None:
    """Clear failures from store, optionally filtering by task_text pattern."""
    try:
        with _get_db() as con:
            if task_filter:
                con.execute("DELETE FROM failures WHERE task_text LIKE ?", (f"%{task_filter}%",))
            else:
                con.execute("DELETE FROM failures")
    except Exception as exc:
        logger.warning(f"[FailureStore] clear_failures error: {exc}")


def mark_resolved(
    task_text: str,
    strategy_used: str,
    resolved_action: Any = None,
) -> None:
    """
    Update the most recent unresolved failure for this task with what fixed it.
    Call this after a successful recovery.
    """
    try:
        scrubbed = _scrub(task_text)
        with _get_db() as con:
            con.execute(
                """UPDATE failures
                   SET resolved_by = ?, resolved_action = ?
                   WHERE id = (
                       SELECT id FROM failures
                       WHERE task_text LIKE ? AND resolved_by IS NULL
                       ORDER BY timestamp DESC LIMIT 1
                   )""",
                (
                    strategy_used,
                    json.dumps(resolved_action) if resolved_action else None,
                    f"%{scrubbed[:40]}%",
                ),
            )
        logger.debug(f"[FailureStore] Marked resolved via: {strategy_used}")
    except Exception as exc:
        logger.warning(f"[FailureStore] mark_resolved error: {exc}")


def log_success(
    task_text: str,
    action_sequence: list[dict],
    app_name: str = "",
) -> None:
    """
    Record a successful action sequence so ICE can reference it next time.
    Increments success_count if the same pattern is already stored.
    """
    try:
        scrubbed = _scrub(task_text)
        now = datetime.now(timezone.utc).isoformat()
        with _get_db() as con:
            existing = con.execute(
                "SELECT id, success_count FROM success_patterns WHERE task_text=? AND app_name=?",
                (scrubbed, app_name),
            ).fetchone()
            if existing:
                con.execute(
                    "UPDATE success_patterns SET success_count=?, last_used=? WHERE id=?",
                    (existing["success_count"] + 1, now, existing["id"]),
                )
            else:
                con.execute(
                    """INSERT INTO success_patterns
                       (task_text, action_sequence_json, app_name, success_count, last_used)
                       VALUES (?,?,?,1,?)""",
                    (scrubbed, json.dumps(action_sequence), app_name, now),
                )
        logger.debug(f"[FailureStore] Logged success for: {scrubbed[:60]}")
    except Exception as exc:
        logger.warning(f"[FailureStore] log_success error: {exc}")


def get_recent_failures(limit: int = 20) -> list[dict]:
    """Return the N most recent failure records (for health dashboard)."""
    try:
        with _get_db() as con:
            rows = con.execute(
                """SELECT task_text, error_class, app_name, timestamp, resolved_by
                   FROM failures ORDER BY timestamp DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception as exc:
        logger.warning(f"[FailureStore] get_recent_failures error: {exc}")
        return []
