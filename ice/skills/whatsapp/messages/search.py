"""
ice/skills/whatsapp/messages/search.py
──────────────────────────────────────
Message search utilizing SQLite FTS5.

WHY DOES IT EXIST?
  Allows the LLM to request searches across message history locally,
  without sending the entire chat history out of the machine.

WHAT FAILURE DOES IT PREVENT?
  - Leaking all WhatsApp history to the LLM (only search hits are returned).
  - Slow linear scans (FTS5 is indexed).
"""

from typing import List, Dict

from ice.skills.whatsapp.state.repositories import MessageRepo


class MessageSearch:
    def __init__(self, repo: MessageRepo):
        self._repo = repo

    def search(self, query: str, limit: int = 20) -> List[Dict]:
        """
        Execute an FTS5 search against local message history.
        """
        if not query.strip():
            return []
        
        # Enclose query in quotes for FTS exact matching if needed, 
        # or leave raw for FTS parsing.
        return self._repo.search_fts(query, limit=limit)
