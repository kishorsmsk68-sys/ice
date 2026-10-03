"""Deterministic, no-network actions for a small safe subset of requests."""

from __future__ import annotations

import json
import re
from typing import Any


def _instruction(prompt: str) -> str:
    """Extract the user/step instruction from the assembled reasoning prompt."""
    text = str(prompt or "").strip()
    match = re.search(r"USER INSTRUCTION:\s*(.*?)(?:\n\nSCREEN INFO:|\Z)", text, re.DOTALL)
    value = match.group(1).strip() if match else text
    if value.startswith("{"):
        try:
            data = json.loads(value)
            for key in ("instruction", "command", "goal", "action"):
                if data.get(key):
                    return str(data[key]).strip()
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
    return value


def offline_action(prompt: str) -> dict[str, Any] | None:
    """Return an action only for deterministic, low-risk offline cases.

    Unknown requests return ``None`` so the caller can fail closed instead of
    claiming that a task completed without model or verification evidence.
    """
    instruction = _instruction(prompt)
    value = instruction.lower().strip().rstrip(".!?")

    url = re.search(r"https?://[^\s]+", instruction, re.IGNORECASE)
    if url:
        return {
            "thought": "Offline fallback: opening the explicitly supplied URL.",
            "action": "open_url",
            "params": {"url": url.group(0).rstrip(".,")},
        }

    app_match = re.match(r"(?:please\s+)?(?:open|launch|start)\s+(?:the\s+)?(.+)$", value)
    if app_match:
        name = app_match.group(1).strip()
        name = re.sub(r"\s+(?:application|app)$", "", name).strip()
        known_apps = {
            "calculator": "calc.exe",
            "notepad": "notepad.exe",
            "file explorer": "explorer.exe",
            "explorer": "explorer.exe",
            "paint": "mspaint.exe",
        }
        if name in known_apps:
            return {
                "thought": f"Offline fallback: opening the known local application {name}.",
                "action": "open_app",
                "params": {"name": known_apps[name]},
            }

    button_match = re.match(r"(?:please\s+)?click\s+(?:the\s+)?(.+?)(?:\s+button)?$", value)
    if button_match:
        label = button_match.group(1).strip()
        if label and len(label) <= 80:
            return {
                "thought": "Offline fallback: using the named UIA button role.",
                "action": "click_by_role",
                "params": {"role": "button", "name": label},
            }

    if value.startswith("scroll "):
        direction = "up" if "up" in value else "down" if "down" in value else "down"
        return {
            "thought": "Offline fallback: scrolling in the explicitly requested direction.",
            "action": "scroll",
            "params": {"direction": direction, "amount": 3},
        }

    return None
