"""
ice/skills/whatsapp/state/database.py
──────────────────────────────────────
SQLite database engine for the WhatsApp Digital Twin.

WHY DOES IT EXIST?
  Provides a single, local-first persistent store (SQLite + WAL) for all
  WhatsApp state: contacts, messages, outbox, events, capabilities, health.

WHAT FAILURE DOES IT PREVENT?
  Data loss on crash (WAL + transactions), inconsistent state (foreign keys),
  and full-table scans on search (FTS5 + indexes).

DOES IT INCREASE CPU/RAM?  Minimal — SQLite is in-process, no server needed.
CAN IT BE TESTED INDEPENDENTLY?  Yes — uses an in-memory DB for tests.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Optional

from loguru import logger

# ── Schema version for migration tracking ─────────────────────────────────

SCHEMA_VERSION = 1

# ── DDL ───────────────────────────────────────────────────────────────────

_SCHEMA_SQL = """
-- ── contacts ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS contacts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    jid             TEXT    NOT NULL UNIQUE,
    phone           TEXT,
    display_name    TEXT    NOT NULL DEFAULT '',
    normalized_name TEXT    NOT NULL DEFAULT '',
    aliases         TEXT    NOT NULL DEFAULT '[]',    -- JSON array
    is_group        INTEGER NOT NULL DEFAULT 0,
    is_blocked      INTEGER NOT NULL DEFAULT 0,
    last_verified_at REAL,
    source          TEXT    NOT NULL DEFAULT 'unknown',
    source_version  TEXT,
    updated_at      REAL    NOT NULL DEFAULT (strftime('%s', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_contacts_jid ON contacts(jid);
CREATE INDEX IF NOT EXISTS idx_contacts_normalized ON contacts(normalized_name);

-- ── chats ────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS chats (
    chat_id         TEXT    PRIMARY KEY,
    contact_id      INTEGER REFERENCES contacts(id),
    last_message_at REAL,
    unread_count    INTEGER NOT NULL DEFAULT 0,
    pinned          INTEGER NOT NULL DEFAULT 0,
    updated_at      REAL    NOT NULL DEFAULT (strftime('%s', 'now'))
);

-- ── groups ───────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS groups_meta (
    group_id        TEXT    PRIMARY KEY,
    subject         TEXT    NOT NULL DEFAULT '',
    creation_time   REAL,
    owner_jid       TEXT,
    updated_at      REAL    NOT NULL DEFAULT (strftime('%s', 'now'))
);

-- ── messages ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS messages (
    message_id      TEXT    PRIMARY KEY,
    chat_id         TEXT    NOT NULL,
    sender_jid      TEXT,
    recipient_jid   TEXT,
    direction       TEXT    NOT NULL DEFAULT 'INCOMING',
    message_type    TEXT    NOT NULL DEFAULT 'TEXT',
    text            TEXT,
    media_id        TEXT,
    status          TEXT    NOT NULL DEFAULT 'PENDING',
    timestamp       REAL    NOT NULL,
    source          TEXT    NOT NULL DEFAULT 'unknown',
    source_version  TEXT,
    updated_at      REAL    NOT NULL DEFAULT (strftime('%s', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_messages_chat_ts ON messages(chat_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_messages_sender_ts ON messages(sender_jid, timestamp);

-- ── messages FTS5 ────────────────────────────────────────────────────────
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    message_id,
    text,
    content='messages',
    content_rowid='rowid',
    tokenize='unicode61'
);

-- Triggers to keep FTS in sync
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, message_id, text)
    VALUES (new.rowid, new.message_id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, message_id, text)
    VALUES ('delete', old.rowid, old.message_id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, message_id, text)
    VALUES ('delete', old.rowid, old.message_id, old.text);
    INSERT INTO messages_fts(rowid, message_id, text)
    VALUES (new.rowid, new.message_id, new.text);
END;

-- ── message_states ───────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS message_states (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id      TEXT    NOT NULL REFERENCES messages(message_id),
    state           TEXT    NOT NULL,
    timestamp       REAL    NOT NULL,
    source          TEXT
);

-- ── receipts ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS receipts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id      TEXT    NOT NULL,
    participant_jid TEXT    NOT NULL,
    status          TEXT    NOT NULL,
    timestamp       REAL    NOT NULL
);

-- ── reactions ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS reactions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id      TEXT    NOT NULL,
    participant_jid TEXT    NOT NULL,
    reaction        TEXT    NOT NULL,
    timestamp       REAL    NOT NULL
);

-- ── media ────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS media (
    media_id    TEXT    PRIMARY KEY,
    sha256      TEXT    NOT NULL,
    mime        TEXT    NOT NULL DEFAULT 'application/octet-stream',
    size        INTEGER NOT NULL DEFAULT 0,
    path        TEXT    NOT NULL,
    created_at  REAL    NOT NULL DEFAULT (strftime('%s', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_media_sha256 ON media(sha256);

-- ── operations ───────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS operations (
    operation_id        TEXT    PRIMARY KEY,
    type                TEXT    NOT NULL,
    target              TEXT    NOT NULL DEFAULT '',
    state               TEXT    NOT NULL DEFAULT 'CREATED',
    verification_state  TEXT    NOT NULL DEFAULT 'PENDING',
    transport_message_id TEXT,
    idempotency_key     TEXT,
    payload_hash        TEXT,
    last_evidence       TEXT,
    last_error          TEXT,
    attempt_count       INTEGER NOT NULL DEFAULT 0,
    max_attempts        INTEGER NOT NULL DEFAULT 5,
    created_at          REAL    NOT NULL DEFAULT (strftime('%s', 'now')),
    updated_at          REAL    NOT NULL DEFAULT (strftime('%s', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_operations_state ON operations(state);
CREATE INDEX IF NOT EXISTS idx_operations_idemp ON operations(idempotency_key);

-- ── outbox ───────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS outbox (
    outbox_id       TEXT    PRIMARY KEY,
    operation_id    TEXT    NOT NULL REFERENCES operations(operation_id),
    idempotency_key TEXT    NOT NULL,
    recipient_jid   TEXT    NOT NULL,
    payload_hash    TEXT    NOT NULL DEFAULT '',
    state           TEXT    NOT NULL DEFAULT 'CREATED',
    attempt_count   INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL    NOT NULL DEFAULT 0,
    created_at      REAL    NOT NULL DEFAULT (strftime('%s', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_outbox_state_next ON outbox(state, next_attempt_at);

-- ── events ───────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS events (
    event_id    TEXT    PRIMARY KEY,
    event_type  TEXT    NOT NULL,
    source      TEXT    NOT NULL DEFAULT 'unknown',
    sequence    INTEGER,                           -- NULL if source has no trustworthy sequence
    payload     TEXT,                              -- JSON
    processed   INTEGER NOT NULL DEFAULT 0,
    created_at  REAL    NOT NULL DEFAULT (strftime('%s', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_events_seq ON events(sequence);
CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);

-- ── sessions ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS sessions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    connected_at    REAL,
    disconnected_at REAL,
    state           TEXT    NOT NULL DEFAULT 'DISCONNECTED'
);

-- ── capabilities ─────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS capabilities (
    feature_name    TEXT    PRIMARY KEY,
    supported       INTEGER NOT NULL DEFAULT 0,
    verified        INTEGER NOT NULL DEFAULT 0,
    state           TEXT    NOT NULL DEFAULT 'UNSUPPORTED',
    last_verified   REAL,
    contract_json   TEXT                              -- JSON Feature Contract
);

-- ── health ───────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS health (
    component       TEXT    PRIMARY KEY,
    status          TEXT    NOT NULL DEFAULT 'OFFLINE',
    last_checked    REAL    NOT NULL DEFAULT (strftime('%s', 'now')),
    details         TEXT                              -- JSON
);

-- ── schema_version ───────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS schema_version (
    version     INTEGER NOT NULL,
    applied_at  REAL    NOT NULL DEFAULT (strftime('%s', 'now'))
);
"""


class Database:
    """
    Thread-safe SQLite database wrapper with WAL, foreign keys, and FTS5.

    Usage:
        db = Database(Path("data/whatsapp.db"))
        db.initialize()
        with db.transaction() as conn:
            conn.execute("INSERT INTO ...")
    """

    def __init__(self, db_path: Optional[Path] = None):
        """
        Args:
            db_path: Path to the SQLite file.  None = in-memory (for tests).
        """
        self._db_path = str(db_path) if db_path else ":memory:"
        self._local = threading.local()
        self._lock = threading.Lock()
        self._initialized = False

    # ── Connection management ─────────────────────────────────────────────

    def _get_connection(self) -> sqlite3.Connection:
        """Get or create a thread-local connection."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self._db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            self._local.conn = conn
        return conn

    @property
    def conn(self) -> sqlite3.Connection:
        return self._get_connection()

    # ── Initialization ────────────────────────────────────────────────────

    def initialize(self) -> None:
        """Create all tables and apply migrations if needed."""
        with self._lock:
            if self._initialized:
                return
            conn = self._get_connection()
            conn.executescript(_SCHEMA_SQL)
            # Record schema version
            existing = conn.execute(
                "SELECT MAX(version) FROM schema_version"
            ).fetchone()[0]
            if existing is None or existing < SCHEMA_VERSION:
                conn.execute(
                    "INSERT INTO schema_version(version) VALUES (?)",
                    (SCHEMA_VERSION,),
                )
                conn.commit()
            self._initialized = True
            logger.info(
                f"[WhatsApp DB] Initialized (v{SCHEMA_VERSION}) "
                f"at {self._db_path}"
            )

    # ── Transaction context manager ───────────────────────────────────────

    class _Transaction:
        def __init__(self, conn: sqlite3.Connection):
            self._conn = conn

        def __enter__(self) -> sqlite3.Connection:
            self._conn.execute("BEGIN")
            return self._conn

        def __exit__(self, exc_type, exc_val, exc_tb):
            if exc_type:
                self._conn.rollback()
            else:
                self._conn.commit()
            return False

    def transaction(self) -> _Transaction:
        """Returns a context manager that wraps a BEGIN / COMMIT / ROLLBACK."""
        return self._Transaction(self._get_connection())

    # ── Convenience ───────────────────────────────────────────────────────

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        return self._get_connection().execute(sql, params)

    def executemany(self, sql: str, params_seq) -> sqlite3.Cursor:
        return self._get_connection().executemany(sql, params_seq)

    def fetchone(self, sql: str, params: tuple = ()) -> Optional[sqlite3.Row]:
        return self._get_connection().execute(sql, params).fetchone()

    def fetchall(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self._get_connection().execute(sql, params).fetchall()

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn:
            conn.close()
            self._local.conn = None
