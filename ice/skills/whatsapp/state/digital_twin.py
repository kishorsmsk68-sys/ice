import time
from typing import List, Dict, Any, Optional
from ice.skills.whatsapp.state.database import Database

class DigitalTwin:
    """
    High-level API for querying WhatsApp state from SQLite.
    
    Why: Provides a clean interface for reading state without knowing DB schema.
    Failure prevented: Assuming local state is absolute truth. Digital Twin is a
    LOCAL SYNCHRONIZED REPRESENTATION. Freshness checking ensures we don't trust stale data.
    """
    
    def __init__(self, db: Database, staleness_threshold: float = 3600.0):
        self.db = db
        self.staleness_threshold = staleness_threshold

    def get_contact(self, jid: str) -> Optional[Dict[str, Any]]:
        with self.db.transaction() as conn:
            # Setting row_factory to dict-like inside if not already set by Database
            conn.row_factory = self._dict_factory
            cursor = conn.cursor()
            cursor.execute("SELECT jid, name, last_verified_at FROM contacts WHERE jid = ?", (jid,))
            row = cursor.fetchone()
            if row:
                row['is_stale'] = self._is_stale(row.get('last_verified_at'))
                return row
        return None

    def get_chat(self, chat_id: str) -> Optional[Dict[str, Any]]:
        with self.db.transaction() as conn:
            conn.row_factory = self._dict_factory
            cursor = conn.cursor()
            cursor.execute("SELECT id, name, unread_count, last_verified_at FROM chats WHERE id = ?", (chat_id,))
            row = cursor.fetchone()
            if row:
                row['is_stale'] = self._is_stale(row.get('last_verified_at'))
                return row
        return None

    def get_message(self, message_id: str) -> Optional[Dict[str, Any]]:
        with self.db.transaction() as conn:
            conn.row_factory = self._dict_factory
            cursor = conn.cursor()
            cursor.execute("SELECT id, chat_id, sender_id, content, timestamp FROM messages WHERE id = ?", (message_id,))
            row = cursor.fetchone()
            if row:
                return row
        return None

    def get_recent_messages(self, chat_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self.db.transaction() as conn:
            conn.row_factory = self._dict_factory
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, chat_id, sender_id, content, timestamp FROM messages WHERE chat_id = ? ORDER BY timestamp DESC LIMIT ?", 
                (chat_id, limit)
            )
            return cursor.fetchall()

    def search_messages(self, query: str) -> List[Dict[str, Any]]:
        with self.db.transaction() as conn:
            conn.row_factory = self._dict_factory
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, chat_id, sender_id, content, timestamp FROM messages WHERE content LIKE ? ORDER BY timestamp DESC LIMIT 100", 
                (f"%{query}%",)
            )
            return cursor.fetchall()

    def get_unread_chats(self) -> List[Dict[str, Any]]:
        with self.db.transaction() as conn:
            conn.row_factory = self._dict_factory
            cursor = conn.cursor()
            cursor.execute("SELECT id, name, unread_count, last_verified_at FROM chats WHERE unread_count > 0")
            return cursor.fetchall()

    def is_contact_known(self, jid: str) -> bool:
        return self.get_contact(jid) is not None

    def get_message_state(self, message_id: str) -> Optional[Dict[str, Any]]:
        with self.db.transaction() as conn:
            conn.row_factory = self._dict_factory
            cursor = conn.cursor()
            cursor.execute("SELECT message_id, state, updated_at FROM message_states WHERE message_id = ?", (message_id,))
            row = cursor.fetchone()
            if row:
                return row
        return None

    def _is_stale(self, last_verified_at: Optional[float]) -> bool:
        """
        Check if data is older than the freshness threshold.
        """
        if not last_verified_at:
            return True
        try:
            return (time.time() - float(last_verified_at)) > self.staleness_threshold
        except ValueError:
            return True

    @staticmethod
    def _dict_factory(cursor, row):
        return {col[0]: row[idx] for idx, col in enumerate(cursor.description)}
