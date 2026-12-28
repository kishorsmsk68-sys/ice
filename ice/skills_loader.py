"""Google AI Edge Gallery-style progressive-disclosure `SKILL.md` loader.

At startup, only skill `name` + short `description` (~15 tokens/skill) are kept in memory.
On demand, Rust `ice_core.match_skills` picks the top matching skills and loads only their
body instructions into the LLM prompt (keeps Gemma 4 E2B fast and context-light).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"

_FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n?(.*)$", re.DOTALL)


@dataclass(frozen=True)
class SkillSpec:
    name: str
    description: str
    body: str
    path: Path


def _parse_skill_md(path: Path) -> Optional[SkillSpec]:
    raw = path.read_text(encoding="utf-8")
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        return None
    meta_raw, body = m.group(1), m.group(2).strip()
    meta: Dict[str, str] = {}
    for line in meta_raw.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    name = meta.get("name", "").strip()
    desc = meta.get("description", "").strip()
    if not name or not desc:
        return None
    return SkillSpec(name=name, description=desc, body=body, path=path)


class SkillRegistry:
    """Loads SKILL.md manifests and performs progressive-disclosure matching."""

    def __init__(self, skills_dir: Path | str = DEFAULT_SKILLS_DIR) -> None:
        self.skills_dir = Path(skills_dir)
        self._skills: Dict[str, SkillSpec] = {}
        self.reload()

    def reload(self) -> int:
        self._skills.clear()
        if not self.skills_dir.exists():
            return 0
        for md in sorted(self.skills_dir.glob("*/SKILL.md")):
            spec = _parse_skill_md(md)
            if spec:
                self._skills[spec.name] = spec
        return len(self._skills)

    def compact_catalog(self) -> str:
        """Minimal startup index (~15 tokens per skill)."""
        return "\n".join(f"- {s.name}: {s.description}" for s in self._skills.values())

    def match(self, prompt: str, *, top_k: int = 2) -> List[SkillSpec]:
        if not self._skills or not prompt.strip():
            return []
        pairs = [(s.name, s.description) for s in self._skills.values()]
        try:
            import ice_core
            names = ice_core.match_skills(prompt, pairs, top_k)
        except ImportError:
            p_words = set(re.findall(r"[a-z0-9]{2,}", prompt.lower()))
            scored = []
            for name, desc in pairs:
                s_words = set(re.findall(r"[a-z0-9]{2,}", f"{name} {desc}".lower()))
                hits = len(p_words & s_words)
                if hits:
                    scored.append((name, hits))
            scored.sort(key=lambda x: (-x[1], x[0]))
            names = [n for n, _ in scored[:top_k]]
        return [self._skills[n] for n in names if n in self._skills]

    def build_active_prompt(self, prompt: str, *, top_k: int = 2) -> str:
        """Return only the matching SKILL.md bodies for progressive disclosure."""
        matched = self.match(prompt, top_k=top_k)
        if not matched:
            return ""
        return "\n\n".join(f"[ACTIVE SKILL: {s.name}]\n{s.body}" for s in matched)
