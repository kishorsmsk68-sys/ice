import json
import sqlite3
import time
from typing import List
from ice.skills.whatsapp.events.models import CanonicalEvent, EventType
from ice.skills.whatsapp.state.database import Database
# Assuming EventRepo is available here, though we do direct projection for state.
from ice.skills.whatsapp.state.repositories import EventRepo

class EventProjector:
    """
    Projects CanonicalEvents into the SQLite state representation.
    
    Why: Separates the event log from the queryable state. 
    Failure prevented: Corrupted state from partial updates. We project in a single transaction
    and ensure idempotency so duplicate events don't ruin the database.
    """
    
    def __init__(self, db: Database, event_repo: EventRepo = None):
        self.db = db
        self.event_repo = event_repo
        
    def project_batch(self, events: List[CanonicalEvent]) -> None:
        """
        Projects a batch of events into state tables within a single transaction.
        Idempotent operation: duplicate events (same event_id) must not corrupt state.
        """
        with self.db.transaction() as conn:
            for event in events:
                self._project_event(conn, event)
                
    def _project_event(self, conn: sqlite3.Connection, event: CanonicalEvent) -> None:
        cursor = conn.cursor()
        
        # Check if event was already processed to maintain idempotency
        cursor.execute("SELECT 1 FROM events WHERE id = ?", (event.event_id,))
        if cursor.fetchone():
            return # Skip if already processed
            
        # Log the event
        cursor.execute(
            "INSERT INTO events (id, type, source, sequence, payload, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (event.event_id, event.event_type.value, event.source, event.sequence, json.dumps(event.payload), event.created_at)
        )
        
        # Project based on type
        if event.event_type == EventType.MESSAGE_RECEIVED:
            self._project_message(conn, event.payload)
        elif event.event_type == EventType.MESSAGE_STATE_CHANGED:
            self._project_message_state(conn, event.payload)
        elif event.event_type == EventType.CONTACT_UPDATED:
            self._project_contact(conn, event.payload)
        elif event.event_type == EventType.RECEIPT_UPDATED:
            self._project_receipt(conn, event.payload)
        elif event.event_type == EventType.REACTION_UPDATED:
            self._project_reaction(conn, event.payload)

    def _project_message(self, conn: sqlite3.Connection, payload: dict) -> None:
        message_id = payload.get("id")
        chat_id = payload.get("chat_id")
        sender_id = payload.get("sender_id")
        content = payload.get("content", "")
        timestamp = payload.get("timestamp", time.time())
        
        if not message_id or not chat_id:
            return
            
        conn.execute(
            '''
            INSERT INTO messages (id, chat_id, sender_id, content, timestamp) 
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                content=excluded.content,
                timestamp=excluded.timestamp
            ''',
            (message_id, chat_id, sender_id, content, timestamp)
        )

    def _project_message_state(self, conn: sqlite3.Connection, payload: dict) -> None:
        message_id = payload.get("id")
        new_state = payload.get("state")
        
        if not message_id or not new_state:
            return
            
        conn.execute(
            '''
            INSERT INTO message_states (message_id, state, updated_at) 
            VALUES (?, ?, ?)
            ON CONFLICT(message_id) DO UPDATE SET
                state=excluded.state,
                updated_at=excluded.updated_at
            ''',
            (message_id, new_state, time.time())
        )

    def _project_contact(self, conn: sqlite3.Connection, payload: dict) -> None:
        jid = payload.get("jid")
        name = payload.get("name")
        
        if not jid:
            return
            
        conn.execute(
            '''
            INSERT INTO contacts (jid, name, last_verified_at) 
            VALUES (?, ?, ?)
            ON CONFLICT(jid) DO UPDATE SET
                name=excluded.name,
                last_verified_at=excluded.last_verified_at
            ''',
            (jid, name, time.time())
        )
        
    def _project_receipt(self, conn: sqlite3.Connection, payload: dict) -> None:
        # Simplified receipt projection
        pass
        
    def _project_reaction(self, conn: sqlite3.Connection, payload: dict) -> None:
        # Simplified reaction projection
        pass
