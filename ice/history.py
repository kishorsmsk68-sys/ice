"""
ice/history.py
──────────────
Multi-Tier Memory System (Phase 4).

1. Working Memory: Handled by WorldState.
2. Episodic Memory: ChromaDB (multimodal) + SQLite — past full task records.
3. Semantic Memory: ChromaDB — learned facts about apps/shortcuts.
4. Procedural Memory: Handled by SkillManager.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from PIL import Image
from loguru import logger

from ice.config import cfg

DEFAULT_MAX_SIZE = 500


class HistoryLog:
    """
    Maintains Episodic and Semantic memory tiers.
    """
    def __init__(self, max_size: int = DEFAULT_MAX_SIZE) -> None:
        self.max_size = max_size
        self._step = 0
        self._db_path = cfg.logs_dir / "ice_memory.db"
        
        cfg.logs_dir.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._init_sqlite()

        self._chroma = None
        self._collection_episodes = None
        self._collection_semantic = None
        self._embedding_fn = None
        self._init_chroma()

        # Load step count
        cursor = self._conn.cursor()
        cursor.execute("SELECT MAX(step) FROM history")
        row = cursor.fetchone()
        if row and row[0]:
            self._step = row[0]

    def _init_sqlite(self):
        cursor = self._conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS history (
                step INTEGER PRIMARY KEY,
                goal TEXT,
                command TEXT,
                thought TEXT,
                action TEXT,
                params TEXT,
                success BOOLEAN,
                timestamp TEXT,
                screenshot_path TEXT
            )
        ''')
        # Add column safely for old DBs
        try:
            cursor.execute("ALTER TABLE history ADD COLUMN screenshot_path TEXT")
        except sqlite3.OperationalError:
            pass
        self._conn.commit()

    def _init_chroma(self):
        try:
            import chromadb
            from chromadb.utils.embedding_functions import OpenCLIPEmbeddingFunction
            
            self._chroma = chromadb.PersistentClient(path=str(cfg.logs_dir / "chroma"))
            
            try:
                self._embedding_fn = OpenCLIPEmbeddingFunction()
                self._collection_episodes = self._chroma.get_or_create_collection(
                    name="episodes_multimodal",
                    embedding_function=self._embedding_fn
                )
                logger.info("[History] ChromaDB initialized with OpenCLIP embeddings.")
            except Exception as e:
                logger.warning(f"[History] Multi-Modal failed, using text: {e}")
                self._collection_episodes = self._chroma.get_or_create_collection(name="episodes_text")
                
            self._collection_semantic = self._chroma.get_or_create_collection(name="semantic_facts")
                
        except ImportError:
            logger.warning("[History] ChromaDB not installed. Vector recall disabled.")
        except Exception as exc:
            logger.warning(f"[History] Failed to initialize ChromaDB: {exc}")

    def record(
        self,
        goal: str,
        command: str,
        thought: str,
        action: str,
        params: dict[str, Any],
        success: bool,
        screenshot_path: Optional[str] = None,
    ) -> None:
        """Record an episodic memory step."""
        self._step += 1
        timestamp = datetime.now(timezone.utc).isoformat()
        
        # 1. SQLite Save
        cursor = self._conn.cursor()
        cursor.execute('''
            INSERT INTO history (step, goal, command, thought, action, params, success, timestamp, screenshot_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (self._step, goal, command, thought, action, json.dumps(params), success, timestamp, screenshot_path))
        
        cursor.execute('DELETE FROM history WHERE step <= ?', (self._step - self.max_size,))
        self._conn.commit()
        
        # 2. ChromaDB Save (Episodic)
        if self._collection_episodes:
            doc = f"Goal: {goal}. Thought: {thought}. Action: {action} {json.dumps(params)}"
            meta = {"step": self._step, "success": success}
            
            try:
                if screenshot_path and self._embedding_fn:
                    import numpy as np
                    img = Image.open(screenshot_path).convert("RGB")
                    
                    x = params.get("x")
                    y = params.get("y")
                    if x is not None and y is not None:
                        img = img.crop((max(0, x-50), max(0, y-50), min(img.width, x+50), min(img.height, y+50)))
                    
                    img_array = np.array(img)
                    
                    self._collection_episodes.add(
                        documents=[doc],
                        images=[img_array],
                        metadatas=[meta],
                        ids=[f"episode_step_{self._step}"]
                    )
                else:
                    self._collection_episodes.add(
                        documents=[doc],
                        metadatas=[meta],
                        ids=[f"episode_step_{self._step}"]
                    )
            except Exception as e:
                logger.error(f"[History] Failed to save to ChromaDB: {e}")

    def record_semantic_fact(self, app: str, fact: str) -> None:
        """Record a semantic memory (e.g. 'In Chrome, Ctrl+T opens a tab')."""
        import hashlib
        if self._collection_semantic:
            fact_hash = hashlib.md5(fact.encode('utf-8')).hexdigest()
            self._collection_semantic.add(
                documents=[fact],
                metadatas=[{"app": app, "timestamp": datetime.now().isoformat()}],
                ids=[f"fact_{app}_{fact_hash}"]
            )

    def search_episodes(self, query: str, limit: int = 3) -> list[str]:
        if not self._collection_episodes:
            return []
        try:
            results = self._collection_episodes.query(
                query_texts=[query],
                n_results=limit
            )
            return results["documents"][0] if results and "documents" in results else []
        except Exception:
            return []

    def get_recent(self, limit: int = 5) -> list[dict[str, Any]]:
        cursor = self._conn.cursor()
        cursor.execute('''
            SELECT goal, command, thought, action, params, success 
            FROM history 
            ORDER BY step DESC LIMIT ?
        ''', (limit,))
        
        rows = cursor.fetchall()
        return [
            {
                "goal": r[0],
                "command": r[1],
                "thought": r[2],
                "action": r[3],
                "params": json.loads(r[4]) if r[4] else {},
                "success": bool(r[5])
            }
            for r in reversed(rows)
        ]
