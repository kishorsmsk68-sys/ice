"""Brain manifest loader and registry for ICE Cloud 2.0."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field


class DataPolicy(BaseModel):
    read: List[str] = Field(default_factory=list)
    write: List[str] = Field(default_factory=list)
    deny: List[str] = Field(default_factory=list)


class BrainManifest(BaseModel):
    brain_id: str = Field(min_length=2, max_length=64)
    version: str
    status: Literal["enabled", "disabled"] = "enabled"
    description: str = ""
    knowledge_namespace: str
    experience_namespace: str
    model_profile: str = "none"
    capabilities: List[str] = Field(default_factory=list)
    data_policy: DataPolicy = Field(default_factory=DataPolicy)
    network_policy: str = "deny_by_default"
    approval_rules: Dict[str, str] = Field(default_factory=dict)


class BrainRegistry:
    """Loads and indexes declarative YAML brain manifests."""

    def __init__(self, brains_dir: Path | str | None = None) -> None:
        self.brains_dir = Path(brains_dir) if brains_dir else (Path(__file__).resolve().parent.parent / "brains")
        self._manifests: Dict[str, BrainManifest] = {}
        self.reload()

    def reload(self) -> None:
        self._manifests.clear()
        if not self.brains_dir.exists():
            return
        for path in sorted(self.brains_dir.glob("*.yaml")):
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            manifest = BrainManifest(**raw)
            self._manifests[manifest.brain_id] = manifest

    def get(self, brain_id: str) -> Optional[BrainManifest]:
        return self._manifests.get(brain_id)

    def list_enabled(self) -> List[BrainManifest]:
        return [m for m in self._manifests.values() if m.status == "enabled"]

    def list_all(self) -> List[BrainManifest]:
        return list(self._manifests.values())
