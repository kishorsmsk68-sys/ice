"""
ice/memory/obsidian_vault.py
=============================
Obsidian Knowledge Graph & Markdown Memory Bridge for ICE AI.

Turns an Obsidian vault into ICE's persistent visual long-term memory:
- Plain Markdown `.md` files with YAML frontmatter.
- Bi-directional `[[wikilinks]]` so Obsidian's Graph View lights up automatically.
- Human-inspectable and manually editable: you can open Obsidian, edit notes,
  and ICE reads them immediately!

Vault Structure
---------------
~/.ice/vault/
  ├── apps/          # Knowledge about specific apps (e.g. Chrome.md, WhatsApp.md)
  ├── contacts/      # Contact details, channels & preferences (e.g. Mom.md, John.md)
  ├── experiences/   # Verified task outcomes & hypothesis logs
  ├── rules/         # Learned user preferences and safety boundaries
  └── graph_index.md # Master Map of Content (MOC) linking all nodes
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from loguru import logger

# Default vault path in user profile
DEFAULT_VAULT_PATH = Path.home() / ".ice" / "vault"


class ObsidianVaultBridge:
    """Manages reading and writing structured markdown notes in an Obsidian vault."""

    def __init__(self, vault_path: Optional[Path | str] = None) -> None:
        self.vault_dir = Path(vault_path) if vault_path else DEFAULT_VAULT_PATH
        self._init_vault_structure()

    def _init_vault_structure(self) -> None:
        """Create folders and master graph index if missing."""
        for folder in ("apps", "contacts", "experiences", "rules"):
            (self.vault_dir / folder).mkdir(parents=True, exist_ok=True)

        index_file = self.vault_dir / "graph_index.md"
        if not index_file.exists():
            index_file.write_text(
                "# 🧠 ICE Cognitive Brain — Master Knowledge Graph\n\n"
                "Welcome to ICE's visual memory. Each folder links to active concepts:\n\n"
                "- [[apps/index|🖥️ Applications & Workflows]]\n"
                "- [[contacts/index|👥 Contacts & Channels]]\n"
                "- [[experiences/index|📜 Verified Experiences & Hypotheses]]\n"
                "- [[rules/index|🛡️ Learned Rules & Safety Guardrails]]\n",
                encoding="utf-8",
            )
        logger.debug(f"[ObsidianVault] Vault initialized at: {self.vault_dir}")

    # ── Experiences & Hypotheses ─────────────────────────────────────────────

    def record_experience(
        self,
        task: str,
        hypothesis: str,
        outcome: str,
        confidence: float,
        notes: str = "",
        app_name: str = "",
    ) -> Path:
        """
        Record a verified cognitive outcome with wikilinks to relevant apps.
        """
        now = datetime.now(timezone.utc)
        clean_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", task[:40]).strip("_").lower()
        filename = f"{now.strftime('%Y%m%d_%H%M%S')}_{clean_slug}.md"
        filepath = self.vault_dir / "experiences" / filename

        app_link = f"[[apps/{app_name}|{app_name}]]" if app_name else "[[apps/index|General]]"

        content = f"""---
type: experience
task: "{task}"
outcome: "{outcome}"
confidence: {confidence:.2f}
timestamp: "{now.isoformat()}"
app: "{app_name}"
tags:
  - ice-experience
  - {"success" if outcome.lower() == "success" else "failure"}
---

# 📜 Experience: {task}

- **Target App**: {app_link}
- **Initial Hypothesis**: {hypothesis}
- **Outcome**: `{outcome.upper()}`
- **System Confidence**: `{confidence:.0%}`
- **Timestamp**: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}

## Notes & Observations
{notes or 'No additional notes recorded.'}

---
*Linked to: [[graph_index|Master Graph]] Â· {app_link}*
"""
        filepath.write_text(content, encoding="utf-8")
        self._update_folder_index("experiences")
        logger.info(f"[ObsidianVault] Recorded experience -> {filepath.name}")
        return filepath

    # ── App Knowledge ────────────────────────────────────────────────────────

    def save_app_knowledge(
        self,
        app_name: str,
        rules: list[str],
        hotkeys: dict[str, str],
        notes: str = "",
    ) -> Path:
        """
        Create or update a knowledge note for a specific Windows app.
        """
        filepath = self.vault_dir / "apps" / f"{app_name}.md"
        now = datetime.now(timezone.utc)

        hotkey_lines = "\n".join(f"- **{action}**: `{key}`" for action, key in hotkeys.items()) or "- *(none registered)*"
        rule_lines = "\n".join(f"- {rule}" for rule in rules) or "- Standard safe execution."

        content = f"""---
type: app_profile
name: "{app_name}"
last_updated: "{now.isoformat()}"
tags:
  - ice-app
---

# 🖥️ Application: {app_name}

## ⚡ Validated Shortcuts & Fast-Paths
{hotkey_lines}

## 🛡️ Operational Rules & Learned Behaviors
{rule_lines}

## 📝 General Observations
{notes or 'No custom observations yet.'}

---
*Linked to: [[graph_index|Master Graph]]*
"""
        filepath.write_text(content, encoding="utf-8")
        self._update_folder_index("apps")
        logger.info(f"[ObsidianVault] Saved app profile -> {filepath.name}")
        return filepath

    # ── Contacts ─────────────────────────────────────────────────────────────

    def save_contact(
        self,
        name: str,
        phone: str = "",
        preferred_channel: str = "whatsapp",
        notes: str = "",
    ) -> Path:
        """
        Record contact details and preferences with bi-directional wikilinks.
        """
        filepath = self.vault_dir / "contacts" / f"{name}.md"
        now = datetime.now(timezone.utc)

        content = f"""---
type: contact
name: "{name}"
phone: "{phone}"
channel: "{preferred_channel}"
updated: "{now.isoformat()}"
tags:
  - ice-contact
---

# 👥 Contact: {name}

- **Phone / JID**: `{phone or 'Not set'}`
- **Preferred Channel**: `[[apps/{preferred_channel}|{preferred_channel.title()}]]`
- **Updated**: {now.strftime('%Y-%m-%d')}

## Preferences & Notes
{notes or 'Standard messaging preferences.'}

---
*Linked to: [[graph_index|Master Graph]] Â· [[apps/{preferred_channel}|{preferred_channel.title()}]]*
"""
        filepath.write_text(content, encoding="utf-8")
        self._update_folder_index("contacts")
        logger.info(f"[ObsidianVault] Saved contact -> {filepath.name}")
        return filepath

    # ── Folder Index (Map of Content) ────────────────────────────────────────

    def _update_folder_index(self, folder: str) -> None:
        """Maintain an index.md file in each folder that links all member files."""
        f_dir = self.vault_dir / folder
        files = [p for p in f_dir.glob("*.md") if p.name != "index.md"]
        index_file = f_dir / "index.md"

        links = [f"- [[{folder}/{p.stem}|{p.stem}]]" for p in sorted(files, key=lambda x: x.name, reverse=True)]
        content = (
            f"# Index: {folder.title()}\n\n"
            f"Total items: **{len(files)}**\n\n"
            + ("\n".join(links) if links else "*(No entries yet)*")
            + "\n\n---\n*[[graph_index|Back to Master Graph]]*\n"
        )
        index_file.write_text(content, encoding="utf-8")

    # ── Query & Stats ────────────────────────────────────────────────────────

    def get_stats(self) -> dict[str, int]:
        """Return the count of notes per category."""
        return {
            "apps": len(list((self.vault_dir / "apps").glob("*.md"))) - 1,
            "contacts": len(list((self.vault_dir / "contacts").glob("*.md"))) - 1,
            "experiences": len(list((self.vault_dir / "experiences").glob("*.md"))) - 1,
            "rules": len(list((self.vault_dir / "rules").glob("*.md"))) - 1,
        }

    def search_vault(self, query: str, limit: int = 5) -> list[dict[str, str]]:
        """Fast keyword search across all vault markdown files."""
        query_low = query.lower()
        results = []
        for p in self.vault_dir.rglob("*.md"):
            if p.name == "index.md" or p.name == "graph_index.md":
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
                if query_low in text.lower():
                    results.append({
                        "title": p.stem,
                        "path": str(p),
                        "snippet": text[:200].replace("\n", " "),
                    })
                    if len(results) >= limit:
                        break
            except Exception:
                continue
        return results


# Global singleton
_vault_bridge: Optional[ObsidianVaultBridge] = None


def get_vault_bridge(vault_path: Optional[str] = None) -> ObsidianVaultBridge:
    """Return process-wide ObsidianVaultBridge singleton."""
    global _vault_bridge
    if _vault_bridge is None or vault_path is not None:
        _vault_bridge = ObsidianVaultBridge(vault_path)
    return _vault_bridge
