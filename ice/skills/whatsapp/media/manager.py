"""
ice/skills/whatsapp/media/manager.py
──────────────────────────────────────
Media Manager with SHA-256 deduplication.

WHY DOES IT EXIST?
  To prevent duplicate media uploads/downloads from consuming storage and
  bandwidth. Also generates the media hash for idempotency keys.

WHAT FAILURE DOES IT PREVENT?
  - Out of disk space due to repeated identical media.
  - Slower dispatch due to re-uploading identical bytes.
"""

import hashlib
import os
import uuid
from typing import Optional

from ice.skills.whatsapp.state.repositories import MediaRepo


class MediaManager:
    def __init__(self, repo: MediaRepo, storage_dir: str):
        self._repo = repo
        self._storage_dir = storage_dir
        os.makedirs(storage_dir, exist_ok=True)

    def compute_hash(self, file_path: str) -> str:
        """Compute SHA256 of a file."""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def process_outgoing_media(self, file_path: str, mime: str = "application/octet-stream") -> str:
        """
        Deduplicates outgoing media.
        Returns the SHA256 hash (used for idempotency).
        """
        sha256 = self.compute_hash(file_path)
        existing = self._repo.find_by_hash(sha256)
        
        if not existing:
            media_id = str(uuid.uuid4())
            size = os.path.getsize(file_path)
            self._repo.insert(media_id, sha256, mime, size, file_path)
            
        return sha256
