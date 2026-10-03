"""
ice/lab/data/lineage.py
========================
Lineage tracker — every dataset example and replay-buffer entry must retain
a traceable chain back to:
  - source trajectory ID
  - task ID
  - candidate / model version
  - creation timestamp
  - quality score
  - acceptance/rejection reason
  - dataset version / hash

The lineage manifest is an append-only JSONL file.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Any, List, Optional


@dataclass
class LineageEntry:
    entry_id: str                   # example_id or trajectory_id
    entry_type: str                 # "TRAJECTORY" | "DATASET_EXAMPLE" | "DATASET_FILE"
    source_trajectory_id: str
    task_id: str
    candidate_id: str
    model_version: str
    created_at: str
    quality_score: float
    acceptance_status: str          # ACCEPTED | REJECTED | PENDING
    acceptance_reason: str
    dataset_version: str = ""
    dataset_hash: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LineageTracker:
    """
    Append-only lineage manifest backed by JSONL.
    """

    def __init__(self, manifest_path: str) -> None:
        self._path = Path(manifest_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: Dict[str, LineageEntry] = {}
        self._load()

    def record(self, entry: LineageEntry) -> None:
        self._entries[entry.entry_id] = entry
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry.to_dict()) + "\n")
            fh.flush()

    def get(self, entry_id: str) -> Optional[LineageEntry]:
        return self._entries.get(entry_id)

    def all_entries(self) -> List[LineageEntry]:
        return list(self._entries.values())

    def verify_integrity(self) -> bool:
        """Re-read the manifest from disk and check all entry_ids are present."""
        on_disk: Dict[str, LineageEntry] = {}
        if not self._path.exists():
            return True
        with self._path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    e = LineageEntry(**d)
                    on_disk[e.entry_id] = e
                except Exception:
                    return False
        return set(on_disk.keys()) == set(self._entries.keys())

    def _load(self) -> None:
        if not self._path.exists():
            return
        with self._path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    e = LineageEntry(**d)
                    self._entries[e.entry_id] = e
                except Exception:
                    pass
