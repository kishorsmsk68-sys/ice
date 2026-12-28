"""
ice/kernel/council.py
======================
The 4-Role Cognitive Agent Council for ICE AI.

Roles
-----
1. Predictor:          Forecasts the expected next screen state and user impact.
2. Domain Analyst:     Validates platform, window, app constraints and API limits.
3. Critic:             Challenges assumptions, audits safety, and spots destructive traps.
4. Alternative Thinker: Suggests faster, safer shortcuts (APIs, hotkeys, CLI over UI clicks).

Operation
---------
Runs dual-mode:
- Fast Heuristic Council (<5ms): Instant rule-based analysis for common desktop workflows.
- Deliberative LLM Council: Fires through Tier-1 fast brain (Groq / Gemini) when tasks are
  ambiguous, high-risk, or complex.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from loguru import logger


# ── Critical keywords ─────────────────────────────────────────────────────────

RISK_KEYWORDS = {
    "delete", "remove", "overwrite", "format", "shutdown", "reboot",
    "kill", "terminate", "uninstall", "password", "payment", "buy",
    "credit card", "transfer", "send money", "drop table", "erase",
}

UNCERTAINTY_KEYWORDS = {
    "maybe", "might", "could", "perhaps", "assume", "guess",
    "what if", "unknown", "unsure",
}

SHORTCUT_HINTS = {
    "new tab": "ctrl+t",
    "close tab": "ctrl+w",
    "close window": "alt+f4",
    "refresh": "f5",
    "search": "ctrl+f",
    "save": "ctrl+s",
    "open file": "ctrl+o",
    "copy": "ctrl+c",
    "paste": "ctrl+v",
}


@dataclass
class CouncilVerdict:
    """The unified decision from all four council members."""
    predictor: str
    domain_analyst: str
    critic: str
    alternative: str
    risk_level: str               # "low", "medium", "high"
    confidence: float             # 0.0 to 1.0
    suggested_action: Optional[dict] = None
    summary: str = ""
    requires_confirmation: bool = False

    def to_llm_prompt_snippet(self) -> str:
        """Compact format for injecting into the main reasoning LLM prompt."""
        lines = [
            "=== 4-Role Cognitive Council Deliberation ===",
            f"• Predictor:          {self.predictor}",
            f"• Domain Analyst:     {self.domain_analyst}",
            f"• Critic:             {self.critic}",
            f"• Alternative Thinker: {self.alternative}",
            f"• Council Risk:       {self.risk_level.upper()} (Confidence: {self.confidence:.0%})",
        ]
        if self.requires_confirmation:
            lines.append("⚠ CRITIC ALERT: High-risk action detected — explicit user verification advised.")
        if self.suggested_action:
            lines.append(f"★ Recommended Route:  {self.suggested_action.get('action')}")
        return "\n".join(lines)


class CognitiveCouncil:
    """Coordinates the 4-role cognitive deliberation cycle."""

    def __init__(self) -> None:
        pass

    def deliberate(
        self,
        task_text: str,
        active_app: str = "",
        window_title: str = "",
        scene_summary: str = "",
        temporal_summary: str = "",
        use_llm: bool = False,
        memory_lessons: str = "",
        conversation_context: str = "",
    ) -> CouncilVerdict:
        """
        Evaluate an intended action or task before it executes.
        """
        if use_llm:
            try:
                return self._deliberate_llm(
                    task_text, active_app, window_title, scene_summary, temporal_summary
                )
            except Exception as exc:
                logger.warning(f"[Council] LLM deliberation failed ({exc}); falling back to heuristic.")

        return self._deliberate_heuristic(
            task_text, active_app, window_title, scene_summary, temporal_summary,
            memory_lessons=memory_lessons, conversation_context=conversation_context,
        )

    def _deliberate_heuristic(
        self,
        task_text: str,
        active_app: str,
        window_title: str,
        scene_summary: str,
        temporal_summary: str,
        memory_lessons: str = "",
        conversation_context: str = "",
    ) -> CouncilVerdict:
        """Fast, sub-5ms deterministic council evaluation."""
        text_low = f"{task_text} {active_app} {window_title}".lower()

        # ── 1. Critic evaluation ─────────────────────────────────────────────
        has_risk = any(w in text_low for w in RISK_KEYWORDS)
        has_uncertainty = any(w in text_low for w in UNCERTAINTY_KEYWORDS)
        is_loading = "loading" in scene_summary.lower() or "loading" in temporal_summary.lower()

        if has_risk:
            critic = f"High-impact operation detected ({[w for w in RISK_KEYWORDS if w in text_low][:2]}). Ensure user intent is verified."
            risk_level = "high"
            req_confirm = True
            base_conf = 0.55
        elif is_loading:
            critic = "Screen or UI is currently animating or loading. Avoid clicking immediately."
            risk_level = "medium"
            req_confirm = False
            base_conf = 0.65
        else:
            critic = "No destructive patterns identified. Standard safe execution."
            risk_level = "low"
            req_confirm = False
            base_conf = 0.90

        # ── 2. Domain Analyst evaluation ─────────────────────────────────────
        if any(w in text_low for w in ("whatsapp", "message", "chat")):
            domain = "WhatsApp domain: prefer direct Baileys background transport over manual mouse typing if available."
        elif any(w in text_low for w in ("chrome", "browser", "edge", "firefox", "url", "web")):
            domain = "Browser domain: prefer open_url/new_tab or Playwright DOM role targeting."
        elif any(w in text_low for w in ("file", "folder", "directory", "save", "explorer")):
            domain = "Filesystem domain: verify path existence and write permissions."
        else:
            domain = f"Active context: '{active_app or 'Desktop'}'. Verify window focus before keystrokes."

        # ── 3. Alternative Thinker evaluation ────────────────────────────────
        suggested_action = None
        alt = "Direct execution via UI element interaction."
        for phrase, key in SHORTCUT_HINTS.items():
            if phrase in text_low:
                alt = f"Shortcut available: Use hotkey ['{key}'] instead of multiple UI clicks."
                suggested_action = {"action": "hotkey", "params": {"keys": key.split("+")}}
                break

        # Check for WhatsApp background alternative
        if "whatsapp" in text_low and any(k in text_low for k in ("send", "message", "tell", "text")):
            alt = "Background API: Direct Baileys transport can dispatch message silently in 200ms."
        elif any(w in text_low for w in ("animate", "animation", "keyframe", "turntable", "render video")):
            alt = "3D Animation Pipeline: Use Blender animation builder with viewport preview or render."
        elif any(w in text_low for w in ("small game", "mini game", "2d game", "3d game", "make a game")):
            alt = "Game Builder: Generate self-contained playable HTML5/Python game and launch immediately."

        if memory_lessons:
            critic = f"{critic} [Memory advisory: {memory_lessons.splitlines()[0][:80]}]"

        # ── 4. Predictor evaluation ──────────────────────────────────────────
        if suggested_action:
            predictor = f"Action will trigger '{suggested_action['action']}', immediately changing window state."
        elif is_loading:
            predictor = "UI will settle within ~500ms once asynchronous requests complete."
        elif has_risk:
            predictor = "Execution could modify or erase data permanently. Expected outcome requires confirmation."
        else:
            predictor = f"Target element will receive input; screen should transition to completed state."

        confidence = round(max(0.1, min(0.99, base_conf - (0.15 if has_uncertainty else 0.0))), 2)

        summary = f"Council consensus: {risk_level.upper()} risk. {critic}"

        return CouncilVerdict(
            predictor=predictor,
            domain_analyst=domain,
            critic=critic,
            alternative=alt,
            risk_level=risk_level,
            confidence=confidence,
            suggested_action=suggested_action,
            summary=summary,
            requires_confirmation=req_confirm,
        )

    def _deliberate_llm(
        self,
        task_text: str,
        active_app: str,
        window_title: str,
        scene_summary: str,
        temporal_summary: str,
    ) -> CouncilVerdict:
        """Tier-1 LLM powered 4-role council deliberation for complex goals."""
        from ice.reason import brain_complete

        COUNCIL_SYSTEM = """You are the 4-Role Cognitive Council for ICE AI.
Given a user command and UI context, analyze the action from four independent perspectives:
1. Predictor: Forecast the expected screen state and consequence.
2. Domain Analyst: Check platform, app, and API rules.
3. Critic: Point out risks, edge cases, traps, or destructive side effects.
4. Alternative Thinker: Suggest a faster or safer route (hotkeys, background APIs).

Output ONLY JSON in this format:
{
  "predictor": "...",
  "domain_analyst": "...",
  "critic": "...",
  "alternative": "...",
  "risk_level": "low"|"medium"|"high",
  "confidence": 0.85,
  "requires_confirmation": false,
  "summary": "..."
}"""

        prompt = (
            f"TASK TO EVALUATE: {task_text}\n"
            f"ACTIVE APP: {active_app} (Title: {window_title})\n"
            f"UI SCENE: {scene_summary}\n"
            f"DYNAMICS: {temporal_summary}\n\n"
            f"Deliberate and return JSON now:"
        )

        raw = brain_complete(prompt, max_tokens=350, system_override=COUNCIL_SYSTEM)
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE).strip()
        data = json.loads(cleaned)

        return CouncilVerdict(
            predictor=data.get("predictor", ""),
            domain_analyst=data.get("domain_analyst", ""),
            critic=data.get("critic", ""),
            alternative=data.get("alternative", ""),
            risk_level=data.get("risk_level", "low"),
            confidence=float(data.get("confidence", 0.8)),
            summary=data.get("summary", ""),
            requires_confirmation=bool(data.get("requires_confirmation", False)),
        )


_council: Optional[CognitiveCouncil] = None


def get_council() -> CognitiveCouncil:
    """Process-wide Cognitive Council singleton."""
    global _council
    if _council is None:
        _council = CognitiveCouncil()
    return _council
