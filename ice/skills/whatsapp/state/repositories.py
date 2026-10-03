"""
ice/skills/whatsapp/state/repositories.py
──────────────────────────────────────────
Repository layer providing typed CRUD operations over SQLite.

WHY DOES IT EXIST?
  Isolates raw SQL from the rest of the skill.  Every module uses
  repositories instead of writing inline SQL.

WHAT FAILURE DOES IT PREVENT?
  SQL injection (parameterized queries), schema drift (single source
  of column names), and transaction misuse.

CAN IT BE TESTED INDEPENDENTLY?  Yes — uses in-memory Database.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from .database import Database


class ContactRepo:
    def __init__(self, db: Database):
        self._db = db

    def upsert(self, jid: str, **fields) -> None:
        now = time.time()
        existing = self._db.fetchone(
            "SELECT id FROM contacts WHERE jid = ?", (jid,)
        )
        if existing:
            sets = ", ".join(f"{k} = ?" for k in fields)
            vals = list(fields.values()) + [now, jid]
            self._db.execute(
                f"UPDATE contacts SET {sets}, updated_at = ? WHERE jid = ?",
                tuple(vals),
            )
        else:
            cols = ["jid"] + list(fields.keys()) + ["updated_at"]
            placeholders = ", ".join("?" for _ in cols)
            vals = [jid] + list(fields.values()) + [now]
            self._db.execute(
                f"INSERT INTO contacts({', '.join(cols)}) VALUES ({placeholders})",
                tuple(vals),
            )
        self._db.conn.commit()

    def find_by_jid(self, jid: str) -> Optional[Dict[str, Any]]:
        row = self._db.fetchone("SELECT * FROM contacts WHERE jid = ?", (jid,))
        return dict(row) if row else None

    def find_by_name(self, name: str) -> List[Dict[str, Any]]:
        normalized = name.strip().lower()
        rows = self._db.fetchall(
            "SELECT * FROM contacts WHERE normalized_name LIKE ?",
            (f"%{normalized}%",),
        )
        return [dict(r) for r in rows]

    def find_by_phone(self, phone: str) -> Optional[Dict[str, Any]]:
        row = self._db.fetchone(
            "SELECT * FROM contacts WHERE phone = ?", (phone,)
        )
        return dict(row) if row else None

    def get_all(self, limit: int = 500) -> List[Dict[str, Any]]:
        rows = self._db.fetchall(
            "SELECT * FROM contacts ORDER BY updated_at DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in rows]


class MessageRepo:
    def __init__(self, db: Database):
        self._db = db

    def insert(self, message_id: str, chat_id: str, timestamp: float,
               **fields) -> None:
        cols = ["message_id", "chat_id", "timestamp"] + list(fields.keys())
        placeholders = ", ".join("?" for _ in cols)
        vals = [message_id, chat_id, timestamp] + list(fields.values())
        self._db.execute(
            f"INSERT OR IGNORE INTO messages({', '.join(cols)}) VALUES ({placeholders})",
            tuple(vals),
        )
        self._db.conn.commit()

    def update_status(self, message_id: str, status: str) -> None:
        now = time.time()
        self._db.execute(
            "UPDATE messages SET status = ?, updated_at = ? WHERE message_id = ?",
            (status, now, message_id),
        )
        self._db.conn.commit()

    def find_by_id(self, message_id: str) -> Optional[Dict[str, Any]]:
        row = self._db.fetchone(
            "SELECT * FROM messages WHERE message_id = ?", (message_id,)
        )
        return dict(row) if row else None

    def find_by_chat(self, chat_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self._db.fetchall(
            "SELECT * FROM messages WHERE chat_id = ? "
            "ORDER BY timestamp DESC LIMIT ?",
            (chat_id, limit),
        )
        return [dict(r) for r in rows]

    def search_fts(self, query: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Full-text search using FTS5. Does NOT send data to LLM."""
        rows = self._db.fetchall(
            "SELECT m.* FROM messages_fts fts "
            "JOIN messages m ON fts.message_id = m.message_id "
            "WHERE messages_fts MATCH ? "
            "ORDER BY rank LIMIT ?",
            (query, limit),
        )
        return [dict(r) for r in rows]


class OperationRepo:
    def __init__(self, db: Database):
        self._db = db

    def create(self, operation_id: str, op_type: str, target: str,
               idempotency_key: str, payload_hash: str = "") -> None:
        now = time.time()
        self._db.execute(
            "INSERT INTO operations"
            "(operation_id, type, target, state, verification_state,"
            " idempotency_key, payload_hash, created_at, updated_at)"
            " VALUES (?, ?, ?, 'CREATED', 'PENDING', ?, ?, ?, ?)",
            (operation_id, op_type, target, idempotency_key, payload_hash,
             now, now),
        )
        self._db.conn.commit()

    def update_state(self, operation_id: str, state: str,
                     **extra_fields) -> None:
        now = time.time()
        sets = ["state = ?", "updated_at = ?"]
        vals: list = [state, now]
        for k, v in extra_fields.items():
            sets.append(f"{k} = ?")
            vals.append(v)
        vals.append(operation_id)
        self._db.execute(
            f"UPDATE operations SET {', '.join(sets)} WHERE operation_id = ?",
            tuple(vals),
        )
        self._db.conn.commit()

    def find_by_id(self, operation_id: str) -> Optional[Dict[str, Any]]:
        row = self._db.fetchone(
            "SELECT * FROM operations WHERE operation_id = ?", (operation_id,)
        )
        return dict(row) if row else None

    def find_by_idempotency_key(self, key: str) -> Optional[Dict[str, Any]]:
        row = self._db.fetchone(
            "SELECT * FROM operations WHERE idempotency_key = ?", (key,)
        )
        return dict(row) if row else None

    def find_in_state(self, state: str) -> List[Dict[str, Any]]:
        rows = self._db.fetchall(
            "SELECT * FROM operations WHERE state = ?", (state,)
        )
        return [dict(r) for r in rows]

    def find_reconciliation_required(self) -> List[Dict[str, Any]]:
        rows = self._db.fetchall(
            "SELECT * FROM operations WHERE state IN ('UNKNOWN', 'RECONCILIATION_REQUIRED', 'DISPATCHING')"
        )
        return [dict(r) for r in rows]


class OutboxRepo:
    def __init__(self, db: Database):
        self._db = db

    def create(self, outbox_id: str, operation_id: str,
               idempotency_key: str, recipient_jid: str,
               payload_hash: str = "") -> None:
        now = time.time()
        self._db.execute(
            "INSERT INTO outbox"
            "(outbox_id, operation_id, idempotency_key, recipient_jid,"
            " payload_hash, state, created_at)"
            " VALUES (?, ?, ?, ?, ?, 'CREATED', ?)",
            (outbox_id, operation_id, idempotency_key, recipient_jid,
             payload_hash, now),
        )
        self._db.conn.commit()

    def update_state(self, outbox_id: str, state: str,
                     attempt_count: Optional[int] = None,
                     next_attempt_at: Optional[float] = None) -> None:
        sets = ["state = ?"]
        vals: list = [state]
        if attempt_count is not None:
            sets.append("attempt_count = ?")
            vals.append(attempt_count)
        if next_attempt_at is not None:
            sets.append("next_attempt_at = ?")
            vals.append(next_attempt_at)
        vals.append(outbox_id)
        self._db.execute(
            f"UPDATE outbox SET {', '.join(sets)} WHERE outbox_id = ?",
            tuple(vals),
        )
        self._db.conn.commit()

    def find_ready(self, now: Optional[float] = None) -> List[Dict[str, Any]]:
        if now is None:
            now = time.time()
        rows = self._db.fetchall(
            "SELECT * FROM outbox WHERE state IN ('CREATED', 'READY') "
            "AND next_attempt_at <= ? ORDER BY created_at ASC",
            (now,),
        )
        return [dict(r) for r in rows]

    def find_by_operation(self, operation_id: str) -> Optional[Dict[str, Any]]:
        row = self._db.fetchone(
            "SELECT * FROM outbox WHERE operation_id = ?", (operation_id,)
        )
        return dict(row) if row else None


class EventRepo:
    def __init__(self, db: Database):
        self._db = db

    def insert_batch(self, events: List[Dict[str, Any]]) -> int:
        """
        Insert a batch of normalized events in a single transaction.
        Duplicates (by event_id) are silently skipped (idempotent).
        Returns the count of newly inserted events.
        """
        inserted = 0
        with self._db.transaction() as conn:
            for evt in events:
                try:
                    conn.execute(
                        "INSERT OR IGNORE INTO events"
                        "(event_id, event_type, source, sequence, payload, created_at)"
                        " VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            evt["event_id"],
                            evt["event_type"],
                            evt.get("source", "unknown"),
                            evt.get("sequence"),
                            json.dumps(evt.get("payload")) if evt.get("payload") else None,
                            evt.get("created_at", time.time()),
                        ),
                    )
                    if conn.execute("SELECT changes()").fetchone()[0] > 0:
                        inserted += 1
                except Exception:
                    pass  # duplicate — safe to skip
        return inserted

    def mark_processed(self, event_id: str) -> None:
        self._db.execute(
            "UPDATE events SET processed = 1 WHERE event_id = ?",
            (event_id,),
        )
        self._db.conn.commit()

    def find_unprocessed(self, limit: int = 100) -> List[Dict[str, Any]]:
        rows = self._db.fetchall(
            "SELECT * FROM events WHERE processed = 0 "
            "ORDER BY COALESCE(sequence, created_at) ASC LIMIT ?",
            (limit,),
        )
        return [dict(r) for r in rows]


class MediaRepo:
    def __init__(self, db: Database):
        self._db = db

    def find_by_hash(self, sha256: str) -> Optional[Dict[str, Any]]:
        row = self._db.fetchone(
            "SELECT * FROM media WHERE sha256 = ?", (sha256,)
        )
        return dict(row) if row else None

    def insert(self, media_id: str, sha256: str, mime: str,
               size: int, path: str) -> None:
        self._db.execute(
            "INSERT OR IGNORE INTO media(media_id, sha256, mime, size, path)"
            " VALUES (?, ?, ?, ?, ?)",
            (media_id, sha256, mime, size, path),
        )
        self._db.conn.commit()


class CapabilityRepo:
    def __init__(self, db: Database):
        self._db = db

    def upsert(self, feature_name: str, supported: bool, verified: bool,
               state: str, contract_json: Optional[str] = None) -> None:
        now = time.time()
        self._db.execute(
            "INSERT INTO capabilities(feature_name, supported, verified, state,"
            " last_verified, contract_json)"
            " VALUES (?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(feature_name) DO UPDATE SET"
            " supported=excluded.supported, verified=excluded.verified,"
            " state=excluded.state, last_verified=excluded.last_verified,"
            " contract_json=excluded.contract_json",
            (feature_name, int(supported), int(verified), state, now,
             contract_json),
        )
        self._db.conn.commit()

    def get(self, feature_name: str) -> Optional[Dict[str, Any]]:
        row = self._db.fetchone(
            "SELECT * FROM capabilities WHERE feature_name = ?",
            (feature_name,),
        )
        return dict(row) if row else None

    def get_all(self) -> List[Dict[str, Any]]:
        rows = self._db.fetchall("SELECT * FROM capabilities")
        return [dict(r) for r in rows]


class HealthRepo:
    def __init__(self, db: Database):
        self._db = db

    def upsert(self, component: str, status: str,
               details: Optional[str] = None) -> None:
        now = time.time()
        self._db.execute(
            "INSERT INTO health(component, status, last_checked, details)"
            " VALUES (?, ?, ?, ?)"
            " ON CONFLICT(component) DO UPDATE SET"
            " status=excluded.status, last_checked=excluded.last_checked,"
            " details=excluded.details",
            (component, status, now, details),
        )
        self._db.conn.commit()

    def get(self, component: str) -> Optional[Dict[str, Any]]:
        row = self._db.fetchone(
            "SELECT * FROM health WHERE component = ?", (component,)
        )
        return dict(row) if row else None

    def get_all(self) -> List[Dict[str, Any]]:
        rows = self._db.fetchall("SELECT * FROM health")
        return [dict(r) for r in rows]
