"""
ice/memory/replay_harvester.py
──────────────────────────────
Autonomous Reflexion & Memory Replay Harvester for ICE AI.

Scans the Obsidian experience vault (~/.ice/vault/experiences/) for task
outcomes, failure lessons, and user corrections. Synthesizes these real-world
interactions into ICE_WFC_SCHEMA_V2 training records for continuous learning.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Generator

from loguru import logger
from ice.memory.obsidian_vault import DEFAULT_VAULT_PATH


class ReplayHarvester:
    """Harvests real-world failure lessons and experiences into training data."""

    def __init__(self, vault_path: Path | None = None, export_path: Path | None = None) -> None:
        self.vault_dir = Path(vault_path) if vault_path else DEFAULT_VAULT_PATH
        self.exp_dir = self.vault_dir / "experiences"
        self.export_path = Path(export_path) if export_path else Path("D:/ice/data/harvested_replay.jsonl")

    def _parse_frontmatter(self, text: str) -> tuple[dict[str, Any], str]:
        """Extract YAML frontmatter and markdown body."""
        match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.DOTALL)
        if not match:
            return {}, text
        fm_raw, body = match.group(1), match.group(2)
        meta = {}
        for line in fm_raw.splitlines():
            line = line.strip()
            if ":" in line and not line.startswith("-"):
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip().strip('"').strip("'")
        return meta, body

    def harvest(self) -> list[dict[str, Any]]:
        """Harvest all valid experience notes into WFC V2 training records."""
        if not self.exp_dir.exists():
            logger.info(f"[Harvester] Experience directory not found: {self.exp_dir}")
            return []

        records = []
        for file in sorted(self.exp_dir.glob("*.md")):
            try:
                content = file.read_text(encoding="utf-8")
                meta, body = self._parse_frontmatter(content)
                task = meta.get("task", "")
                if not task:
                    continue

                outcome = meta.get("outcome", "").lower()
                app_name = meta.get("app", "Desktop") or "Desktop"

                # Extract corrective notes or hypothesis
                hyp_match = re.search(r"\*\*Initial Hypothesis\*\*:\s*([^\n]+)", body)
                hypothesis = hyp_match.group(1).strip() if hyp_match else "Execute task action"

                action_name = "open_app" if "open" in task.lower() else "click"
                if "chrome" in task.lower() or "youtube" in task.lower():
                    action_name = "open_app"
                    params = {"name": "chrome", "target_url": "https://www.youtube.com"}
                elif "url" in task.lower() or "http" in task.lower():
                    action_name = "open_url"
                    params = {"url": "https://www.google.com"}
                else:
                    params = {"name": app_name.lower()}

                record = {
                    "goal": task,
                    "world_model_snapshot": {
                        "entities": [
                            {"name": "host_01", "type": "Host"},
                            {"name": "win_active", "type": "Window", "attributes": {"app": app_name}}
                        ],
                        "facts": [
                            {"name": "active_app", "value": app_name, "source": "UIA", "confidence": 1.0}
                        ]
                    },
                    "decision_summary": f"Reflexion for '{task}' ({outcome}): {hypothesis}",
                    "action": {
                        "name": action_name,
                        "params": params
                    },
                    "goal_status": "in_progress" if outcome == "success" else "recovering"
                }
                records.append(record)
            except Exception as exc:
                logger.debug(f"[Harvester] Error parsing {file.name}: {exc}")

        return records

    def export_to_jsonl(self) -> int:
        """Harvest experiences and append new records to the JSONL dataset."""
        records = self.harvest()
        if not records:
            logger.info("[Harvester] No new experiences to harvest.")
            return 0

        self.export_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.export_path, "a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        logger.success(f"[Harvester] Exported {len(records)} replay records to {self.export_path}")
        return len(records)


if __name__ == "__main__":
    harvester = ReplayHarvester()
    count = harvester.export_to_jsonl()
    print(f"Harvested {count} experiences.")
