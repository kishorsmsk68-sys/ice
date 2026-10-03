"""WhatsApp specialist: intent parsing and a bounded native workflow."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SpecialistAction:
    action: str
    params: dict[str, Any]
    thought: str


def _clean_contact(raw: str) -> str:
    """Clean contact name from brackets, quotes, trailing sentences, or commas."""
    if not raw:
        return ""
    c = str(raw).strip()
    # Strip brackets/quotes: [Brother] -> Brother, "Brother" -> Brother
    c = re.sub(r"^[\[\(\{\<'\"]+|[\]\)\}\>'\"]+$", "", c).strip()
    # Strip everything starting from 'on whatsapp', quotes, commas, semicolons, or sentence continuation
    c = re.split(r"[\",;\n]|(?:\s+on\s+whats?app)|\s+(?:and\s+)?(?:ice\s+|places?\s+|sends?\s+)", c, flags=re.IGNORECASE)[0].strip()
    # Strip trailing punctuation
    c = re.sub(r"^[\[\(\{\<'\"]+|[\]\)\}\>'\"]+$", "", c).strip()
    return c


def _extract_contact(command: str) -> str | None:
    normalized = re.sub(r"\bcontatct\b", "contact", command, flags=re.IGNORECASE)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    quoted = re.findall(r"['\"]([^'\"]{2,60})['\"]", normalized)
    for value in quoted:
        if value.lower() not in {"whatsapp", "message", "send", "contact"}:
            return _clean_contact(value)
    patterns = (
        r"(?:to|for)\s+(?:the\s+)?([a-z][a-z0-9 .'-]{1,60}?)\s+contact\b",
        r"(?:search|find|open)\s+(?:the\s+)?([a-z][a-z0-9 .'-]{1,60}?)\s+(?:contact|chat|conversation)\b",
        r"open\s+(?:chat\s+with|whatsapp\s+with)\s+([a-z0-9 .'-]+)",
        r"(?:to|for)\s+([a-z0-9 .'-]{1,60}?)(?:\s+on\s+whats?app|\s+via\s+whats?app|\s*$)",
        r"(?:message|text|send)\s+[\"']?.+?[\"']?\s+(?:to|for)\s+([a-z0-9 .'-]{1,60}?)(?:\s+on\s+whats?app|\s*$)",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if match:
            cand = _clean_contact(match.group(1))
            if cand and cand.lower() not in {"whatsapp", "contact", "chat", "message"}:
                return cand
    return None


def _extract_message(command: str) -> str | None:
    normalized = re.sub(r"\s+", " ", command).strip()
    quoted = re.findall(r"['\"]([^'\"]{1,500})['\"]", normalized)
    if quoted:
        for value in quoted:
            if value.lower() not in {"whatsapp", "message", "contact"}:
                return value.strip()
    patterns = (
        r"send\s+(.+?)\s+message\s+(?:to|for)\b",
        r"send\s+(.+?)\s+(?:to|for)\s+(?:the\s+)?[a-z].*?\bcontact\b",
        r"(?:message|text|send)\s+(.+?)\s+(?:to|for)\s+[a-z][a-z0-9 .'-]{1,60}?(?:\s+on\s+whats?app|\s*$)",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if match:
            value = match.group(1).strip(" .,'\"")
            if value and value.lower() not in {"a", "the"}:
                return value
    return None


def _strip_context_suffix(text: str) -> str:
    """Remove appended 'Additional user context: ...' metadata that pollutes
    contact / message extraction."""
    return re.sub(
        r"\.?\s*[Aa]dditional\s+user\s+context\s*:\s*.*$",
        "",
        text,
    ).strip()


def get_plan(command: str) -> list[dict[str, Any]] | None:
    """Parse WhatsApp commands into a single Playwright execution step."""
    lower = _strip_context_suffix(command).lower()
    import re
    if not re.search(r"w[ha]t[a-z]{0,2}app|whats?\s?app", lower):
        return None

    if "screenshot" in lower or "screen shot" in lower:
        contact = _extract_contact(command)
        if not contact:
            match = re.search(r"to\s+(.*?)(?:\s+on\s+(?:w[ha]t[a-z]{0,2}app|whats?\s?app))?$", lower)
            if match:
                contact = _clean_contact(match.group(1))
        if contact:
            from pathlib import Path
            temp_cache = Path.home() / ".ice" / "cache"
            temp_cache.mkdir(parents=True, exist_ok=True)
            screenshot_file = str((temp_cache / "current_screen.png").resolve())
            return [
                {
                    "id": "take_screenshot",
                    "step": 1,
                    "depends_on": [],
                    "action": f"Take screenshot to {screenshot_file}",
                    "is_background": False,
                    "skill": "system",
                    "skill_operation": "screenshot",
                    "skill_params": {"path": screenshot_file, "name": "current_screen"},
                    "expect_ocr": "",
                    "expect_visual": "",
                },
                {
                    "id": "whatsapp_send_media",
                    "step": 2,
                    "depends_on": ["take_screenshot"],
                    "action": f"Send screenshot to {contact} via WhatsApp",
                    "is_background": True,
                    "skill": "whatsapp",
                    "skill_operation": "whatsapp_send_media",
                    "skill_params": {"contact": contact, "media_path": screenshot_file},
                    "expect_ocr": "",
                    "expect_visual": "",
                }
            ]

    # ── Voice Note Intent ──
    if any(k in lower for k in ["voice note", "voice message", "audio message", "audio note", "record voice"]):
        contact = _extract_contact(command)
        if not contact:
            match = re.search(r"to\s+(.*?)(?:\s+on\s+(?:w[ha]t[a-z]{0,2}app|whats?\s?app))?$", lower)
            if match:
                contact = match.group(1).strip()
        if contact:
            contact = re.sub(r"\s+on\s+(?:w[ha]t[a-z]{0,2}app|whats?\s?app)\s*$", "", contact).strip()
            return [
                {
                    "id": "whatsapp_send_voice_note",
                    "step": 1,
                    "depends_on": [],
                    "action": f"Record and send voice note to {contact} via WhatsApp",
                    "is_background": True,
                    "skill": "whatsapp",
                    "skill_operation": "whatsapp_send_voice_note",
                    "skill_params": {"contact": contact, "duration_s": 5.0},
                    "expect_ocr": "",
                    "expect_visual": "",
                }
            ]

    # ── Open Chat Intent ──
    if "open" in lower and not any(k in lower for k in ["send", "tell", "voice", "screenshot", "search"]):
        contact = _extract_contact(command)
        if not contact:
            m = re.search(r"open\s+(?:the\s+)?(.*?)\s+chat\b", lower) or re.search(r"open\s+(?:whats?app\s+(?:with|to|for)\s+)?(.*?)(?:\s+on\s+whats?app)?$", lower)
            if m:
                cand = m.group(1).strip()
                if cand and cand not in {"whatsapp", "chat", "app"}:
                    contact = cand
        if contact:
            contact = re.sub(r"\s+on\s+(?:w[ha]t[a-z]{0,2}app|whats?\s?app)\s*$", "", contact).strip()
            return [
                {
                    "id": "whatsapp_open_chat",
                    "step": 1,
                    "depends_on": [],
                    "action": f"Open WhatsApp chat with {contact}",
                    "is_background": True,
                    "skill": "whatsapp",
                    "skill_operation": "whatsapp_open_chat",
                    "skill_params": {"contact": contact},
                    "expect_ocr": "",
                    "expect_visual": "",
                }
            ]

    # ── Search Messages Intent ──
    search_match = re.search(r"search\s+(?:for\s+)?['\"]?(.*?)['\"]?\s+(?:on|in)\s+whats?app", lower)
    if search_match:
        query = search_match.group(1).strip()
        return [
            {
                "id": "whatsapp_search_messages",
                "step": 1,
                "depends_on": [],
                "action": f"Search for '{query}' on WhatsApp",
                "is_background": True,
                "skill": "whatsapp",
                "skill_operation": "whatsapp_search_messages",
                "skill_params": {"query": query},
                "expect_ocr": "",
                "expect_visual": "",
            }
        ]

    # Handle "send [message] to [contact] on whatsapp"
    match = re.search(r"send\s+(.*?)\s+to\s+(.*?)(?:\s+on\s+(?:w[ha]t[a-z]{0,2}app|whats?\s?app))?$", lower)
    if not match:
        match = re.search(r"tell\s+(.*?)\s+(.*?)$", lower)

    if match:
        message = match.group(1).strip()
        contact = match.group(2).strip()
        if lower.startswith("tell"):
            contact = match.group(1).strip()
            message = match.group(2).strip()
            if re.search(r"w[ha]t[a-z]{0,2}app|whats?\s?app", contact):
                return None

        # Clean contact: strip trailing "on whatsapp" if regex didn't catch it
        contact = re.sub(r"\s+on\s+(?:w[ha]t[a-z]{0,2}app|whats?\s?app)\s*$", "", contact).strip()
                
        # Return a 1-step DAG using whatsapp_web
        return [
            {
                "id": "whatsapp_send_message",
                "step": 1,
                "depends_on": [],
                "action": f"Send message '{message}' to {contact} via WhatsApp Web",
                "is_background": True,  # Run in background via playwright
                "skill": "whatsapp",
                "skill_operation": "whatsapp_send_message",
                "skill_params": {"contact": contact, "message": message},
                "expect_ocr": "",
                "expect_visual": "",  # V10 architecture uses its own deterministic verification engine
            }
        ]
        
    return None



def action_for_step(step: dict[str, Any]) -> SpecialistAction | None:
    """Map to the native whatsapp executor action."""
    if step.get("skill") != "whatsapp":
        return None
    operation = step.get("skill_operation")
    if operation == "whatsapp_send_message":
        return SpecialistAction("whatsapp_send_message", step.get("skill_params", {}), "Send message via WhatsApp V10 Kernel")
    if operation == "whatsapp_send_media":
        return SpecialistAction("whatsapp_send_media", step.get("skill_params", {}), "Send media via WhatsApp V10 Kernel")
    if operation == "whatsapp_send_voice_note":
        return SpecialistAction("whatsapp_send_voice_note", step.get("skill_params", {}), "Send voice note via WhatsApp V10 Kernel")
    if operation == "whatsapp_open_chat":
        return SpecialistAction("whatsapp_open_chat", step.get("skill_params", {}), "Open chat via WhatsApp V10 Kernel")
    if operation == "whatsapp_search_messages":
        return SpecialistAction("whatsapp_search_messages", step.get("skill_params", {}), "Search messages via WhatsApp V10 Kernel")
    return None
