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


NON_CONTACT_WORDS = {
    "whatsapp", "whats app", "chat", "message", "contact",
    "app", "application", "the app", "to", "a", "the", "send"
}


def _clean_contact(raw: str) -> str:
    """Clean contact name from brackets, quotes, trailing sentences, or prepositions."""
    if not raw:
        return ""
    c = str(raw).strip()
    c = re.sub(r"\bcontatct\b", "contact", c, flags=re.IGNORECASE)
    # Strip enclosing brackets/quotes if matched
    if (c.startswith("[") and c.endswith("]")) or (c.startswith("<") and c.endswith(">")) or (c.startswith("{") and c.endswith("}")):
        c = c[1:-1].strip()
    elif c.startswith("(") and c.endswith(")"):
        c = c[1:-1].strip()
    elif (c.startswith('"') and c.endswith('"')) or (c.startswith("'") and c.endswith("'")):
        c = c[1:-1].strip()
    # Strip leading verb/preposition clauses: "send to John" -> "John", "to the brother" -> "brother"
    while re.search(r"^(?:send\s+to|message\s+to|text\s+to|to|for|the|my)\s+", c, flags=re.IGNORECASE):
        c = re.sub(r"^(?:send\s+to|message\s+to|text\s+to|to|for|the|my)\s+", "", c, flags=re.IGNORECASE).strip()
        if (c.startswith('"') and c.endswith('"')) or (c.startswith("'") and c.endswith("'")):
            c = c[1:-1].strip()
    # Strip trailing "contact", "chat", "conversation"
    c = re.sub(r"\s+(?:contact|chat|conversation)$", "", c, flags=re.IGNORECASE).strip()
    if (c.startswith('"') and c.endswith('"')) or (c.startswith("'") and c.endswith("'")):
        c = c[1:-1].strip()
    # Strip everything starting from 'on/in/via whatsapp', quotes, commas, semicolons, or sentence continuation
    c = re.split(
        r"[\",;\n]|(?:\s+(?:in|on|via)\s+whats?app)|\s+(?:and\s+)?(?:ice\s+|places?\s+|sends?\s+|saying\s*[:,-]?\s*|that\s+says\s*[:,-]?\s*|that\s*[:,-]?\s*|telling\s+|with\s+(?:the\s+)?(?:text|message|caption)\s+)",
        c,
        flags=re.IGNORECASE
    )[0].strip()
    # If preposition bleed occurs (e.g. "report to Dr. Smith"): extract contact following "to"
    if re.search(r"\bto\s+", c, flags=re.IGNORECASE):
        c = re.sub(r"^.*?\bto\s+", "", c, flags=re.IGNORECASE).strip()
    # Strip trailing dangling prepositions
    c = re.sub(r"\s+(?:on|in|via|at)$", "", c, flags=re.IGNORECASE).strip()
    # Strip outer quotation/bracket marks if matched
    if (c.startswith("[") and c.endswith("]")) or (c.startswith("<") and c.endswith(">")) or (c.startswith("{") and c.endswith("}")):
        c = c[1:-1].strip()
    elif c.startswith("(") and c.endswith(")"):
        c = c[1:-1].strip()
    elif (c.startswith('"') and c.endswith('"')) or (c.startswith("'") and c.endswith("'")):
        c = c[1:-1].strip()
    return c


def _clean_message(raw: str) -> str:
    """Clean extracted message text, stripping leading delimiters and trailing whatsapp clauses."""
    if not raw:
        return ""
    m = str(raw).strip(" .,'\"")
    # Strip leading introducers like "with text ", "that says ", "says ", "saying "
    m = re.sub(
        r"^(?:with\s+(?:the\s+)?(?:text|message|caption)\s*(?:of|that|saying)?\s*[:,-]?\s*|that\s+says\s*[:,-]?\s*|says\s*[:,-]?\s*|saying\s*[:,-]?\s*|that\s*[:,-]?\s*|telling\s+(?:him\s+|her\s+|them\s+)?\s*(?:that\s+|to\s+)?|to\s+|:\s*)",
        "",
        m,
        flags=re.IGNORECASE
    ).strip(" .,'\"")
    m = re.sub(r"(?:\s+|^)(?:on|in|via)\s+(?:w[ha]t[a-z]{0,2}app|whats?\s?app)\s*$", "", m, flags=re.IGNORECASE).strip(" .,'\"")
    if m.lower() in {"on whatsapp", "in whatsapp", "via whatsapp", "whatsapp", "whats app", "a message", "message", "the message"}:
        return ""
    return m


def _extract_contact(command: str) -> str | None:
    normalized = re.sub(r"\bcontatct\b", "contact", command, flags=re.IGNORECASE)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    # Look for quoted contacts (preserve contractions like don't)
    quoted = re.findall(r"(?<!\w)['\"]([^'\"]{2,60})['\"](?!\w)", normalized)
    for value in quoted:
        if value.lower() not in {"whatsapp", "message", "send", "contact"}:
            cand = _clean_contact(value)
            if cand and cand.lower() not in NON_CONTACT_WORDS:
                return cand
    patterns = (
        r"(?:to|for)\s+(?:the\s+)?([a-z0-9+][a-z0-9 .'+()-]{1,60}?)\s+contact\b",
        r"(?:search|find|open)\s+(?:the\s+)?([a-z0-9+][a-z0-9 .'+()-]{1,60}?)\s+(?:contact|chat|conversation)\b",
        r"open\s+(?:chat\s+with|whatsapp\s+with)\s+([a-z0-9 .'+()-]+)",
        r"(?:to|for)\s+([a-z0-9 .'+()-]{1,60}?)(?:\s+(?:on|in|via)\s+whats?app|\s*$)",
        r"(?:message|text|send)\s+[\"']?.+?[\"']?\s+(?:to|for)\s+([a-z0-9 .'+()-]{1,60}?)(?:\s+(?:on|in|via)\s+whats?app|\s*$)",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if match:
            cand = _clean_contact(match.group(1))
            if cand and cand.lower() not in NON_CONTACT_WORDS:
                return cand
    return None


def _extract_message(command: str) -> str | None:
    normalized = re.sub(r"\s+", " ", command).strip()
    quoted = re.findall(r"(?<!\w)['\"]([^'\"]{1,500})['\"](?!\w)", normalized)
    if quoted:
        for value in quoted:
            if value.lower() not in {"whatsapp", "message", "contact", "whatsapp message"}:
                return _clean_message(value)
    patterns = (
        r"(?:saying|that\s+says|that|with\s+(?:the\s+)?(?:text|message)|telling(?:\s+him|\s+her|\s+them)?)\s*[:,-]?\s*(.+)$",
        r"send\s+(.+?)\s+message\s+(?:to|for)\b",
        r"send\s+(.+?)\s+(?:to|for)\s+(?:the\s+)?[a-z].*?\bcontact\b",
        r"(?:message|text|send)\s+(.+?)\s+(?:to|for)\s+[a-z][a-z0-9 .'-]{1,60}?(?:\s+on\s+whats?app|\s*$)",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if match:
            value = _clean_message(match.group(1))
            if value and value.lower() not in {"a", "the", "whatsapp", "message"}:
                return value
    return None


def _strip_context_suffix(text: str) -> str:
    """Remove appended 'Additional user context: ...' metadata."""
    return re.sub(
        r"\.?\s*[Aa]dditional\s+user\s+context\s*:\s*.*$",
        "",
        text,
    ).strip()


def get_plan(command: str) -> list[dict[str, Any]] | None:
    """Parse WhatsApp commands into a specialist execution workflow."""
    clean_cmd = _strip_context_suffix(command)
    lower = clean_cmd.lower()
    if not re.search(r"w[ha]t[a-z]{0,2}app|whats?\s?app", lower):
        return None

    # ── 1. Negation Rejection ──
    # Check if the command prefix (before message payload introducers) contains an action negation
    command_prefix = re.split(
        r"(?<!\w)['\"](?!\w)|\s+(?:saying|that\s+says|that|telling|with\s+(?:the\s+)?(?:text|message|caption)|:\s*)",
        clean_cmd,
        maxsplit=1,
        flags=re.IGNORECASE
    )[0]
    if re.search(
        r"\b(?:do\s+not|don'?t|never|stop|avoid|shouldn'?t|should\s+not|mustn'?t|must\s+not|can'?t|cannot)\b.*?\b(?:send\w*|messag\w*|text\w*|open\w*|check\w*|read\w*|writ\w*|tell\w*|attach\w*|post\w*)\b",
        command_prefix,
        flags=re.IGNORECASE
    ):
        return None

    # ── 2. Attachment / Document / Media Intent (checked before live screenshot capture) ──
    MEDIA_EXT = r"[a-zA-Z0-9_\-./\\]+\.(?:xlsx?|docx?|pptx?|pdf|csv|txt|png|jpe?g|gif|mp4|zip|rar|tar|gz|json|xml)"
    # Pattern A: attach/send [file/document] <media_file> to <contact> [on whatsapp] [with caption/saying/that says <caption/msg>]
    m_att = re.search(
        r"(?:send|attach)\s+(?:the\s+)?(?:file|document|attachment|image|photo|picture|doc|sheet|archive)?\s*['\"]?(" + MEDIA_EXT + r")['\"]?\s+(?:and\s+send\s+)?(?:to|for)\s+([a-z0-9+.' ()-]+?)(?:\s+(?:in|on)\s+whats?app)?(?:\s+(?:with\s+(?:the\s+)?(?:caption|text|message)|saying|that\s+says)\s+(.+))?$",
        clean_cmd,
        flags=re.IGNORECASE
    )
    if not m_att:
        # Pattern B: send <contact> [file/document] <media_file> [with caption/saying <caption/msg>]
        m_att = re.search(
            r"send\s+([a-z0-9+.' ()-]+?)\s+(?:the\s+)?(?:file|document|attachment|image|photo|doc|sheet|archive)?\s*['\"]?(" + MEDIA_EXT + r")['\"]?(?:\s+(?:in|on)\s+whats?app)?(?:\s+(?:with\s+(?:the\s+)?(?:caption|text|message)|saying|that\s+says)\s+(.+))?$",
            clean_cmd,
            flags=re.IGNORECASE
        )
        if m_att:
            cand_c = _clean_contact(m_att.group(1))
            media_path = m_att.group(2)
            caption = _clean_message(m_att.group(3)) if m_att.group(3) else ""
            if cand_c and cand_c.lower() not in NON_CONTACT_WORDS:
                return [{
                    "id": "whatsapp_send_media",
                    "step": 1,
                    "depends_on": [],
                    "action": f"Send file '{media_path}' to {cand_c} via WhatsApp" + (f" with caption '{caption}'" if caption else ""),
                    "is_background": True,
                    "skill": "whatsapp",
                    "skill_operation": "whatsapp_send_media",
                    "skill_params": {"contact": cand_c, "media_path": media_path, "caption": caption},
                    "expect_ocr": "",
                    "expect_visual": "",
                }]
    else:
        media_path = m_att.group(1)
        cand_c = _clean_contact(m_att.group(2))
        caption = _clean_message(m_att.group(3)) if m_att.group(3) else ""
        if cand_c and cand_c.lower() not in NON_CONTACT_WORDS:
            return [{
                "id": "whatsapp_send_media",
                "step": 1,
                "depends_on": [],
                "action": f"Send file '{media_path}' to {cand_c} via WhatsApp" + (f" with caption '{caption}'" if caption else ""),
                "is_background": True,
                "skill": "whatsapp",
                "skill_operation": "whatsapp_send_media",
                "skill_params": {"contact": cand_c, "media_path": media_path, "caption": caption},
                "expect_ocr": "",
                "expect_visual": "",
            }]

    # ── 3. Screenshot Intent (live desktop capture) ──
    if ("screenshot" in lower or "screen shot" in lower) and not re.search(r"\.(?:png|jpe?g|gif|bmp)\b", lower):
        contact = _extract_contact(clean_cmd)
        if not contact:
            match = re.search(r"to\s+(.*?)(?:\s+on\s+(?:w[ha]t[a-z]{0,2}app|whats?\s?app))?$", lower)
            if match:
                contact = _clean_contact(clean_cmd[match.start(1):match.end(1)])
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

    # ── 4. Voice Note Intent ──
    if any(k in lower for k in ["voice note", "voice message", "audio message", "audio note", "record voice"]):
        contact = _extract_contact(clean_cmd)
        if not contact:
            match = re.search(r"to\s+(.*?)(?:\s+on\s+(?:w[ha]t[a-z]{0,2}app|whats?\s?app))?$", lower)
            if match:
                contact = _clean_contact(clean_cmd[match.start(1):match.end(1)])
        if contact:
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

    # ── 5. Read / Check Messages Intent ──
    if any(k in lower for k in ["check", "read", "view", "get"]) and any(w in lower for w in ["message", "messages"]):
        # Check messages from specific contact
        m_read_contact = re.search(
            r"(?:check|read|view|get|see)\s+(?:whats?app\s+)?(?:new\s+|unread\s+|latest\s+)?messages?\s+(?:on\s+whats?app\s+)?from\s+([a-z0-9+.' ()-]+?)(?:\s+(?:on|in)\s+whats?app|\s*$)",
            lower
        ) or re.search(
            r"(?:check|read|view|get|see)\s+(?:whats?app\s+)?from\s+([a-z0-9+.' ()-]+?)\s+(?:for\s+)?(?:new\s+|unread\s+|latest\s+)?messages?",
            lower
        )
        if m_read_contact:
            cand_c = _clean_contact(clean_cmd[m_read_contact.start(1):m_read_contact.end(1)])
            if cand_c and cand_c.lower() not in NON_CONTACT_WORDS:
                unread_only = "unread" in lower or "new" in lower
                return [{
                    "id": "whatsapp_read_messages",
                    "step": 1,
                    "depends_on": [],
                    "action": f"Read WhatsApp messages from {cand_c}" + (" (unread only)" if unread_only else ""),
                    "is_background": True,
                    "skill": "whatsapp",
                    "skill_operation": "whatsapp_read_messages",
                    "skill_params": {"contact": cand_c, "unread_only": unread_only},
                    "expect_ocr": "",
                    "expect_visual": "",
                }]

        # Read unread / new messages globally
        if any(k in lower for k in ["unread", "new messages", "latest messages", "messages on whatsapp", "unread messages"]):
            unread_only = "unread" in lower or "new" in lower
            return [{
                "id": "whatsapp_read_messages",
                "step": 1,
                "depends_on": [],
                "action": "Read unread WhatsApp messages",
                "is_background": True,
                "skill": "whatsapp",
                "skill_operation": "whatsapp_read_messages",
                "skill_params": {"unread_only": unread_only},
                "expect_ocr": "",
                "expect_visual": "",
            }]

    # ── 6. Search Messages Intent ──
    search_patterns = (
        r"search\s+(?:messages\s+)?(?:for\s+)?['\"]?(.*?)['\"]?\s+(?:on|in)\s+whats?app",
        r"search\s+(?:on|in)\s+whats?app\s+(?:for\s+)?['\"]?(.*?)['\"]?$",
        r"search\s+whats?app\s+(?:for\s+)?['\"]?(.*?)['\"]?$",
        r"search\s+(?:for\s+)?['\"]?(.*?)['\"]?\s+(?:on|in)\s+whats?app$",
    )
    for sp in search_patterns:
        sm = re.search(sp, lower)
        if sm:
            query = sm.group(1).strip(" '\"")
            if query and query not in NON_CONTACT_WORDS:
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

    # ── 7. Explicit Open Chat Intent ──
    if "open" in lower and not any(k in lower for k in ["send", "tell", "voice", "screenshot", "search", "read"]):
        open_chat_patterns = (
            r"open\s+(?:whats?app\s+)?chat\s+(?:with\s+|for\s+|to\s+)?(.+?)(?:\s+on\s+whats?app)?$",
            r"open\s+(?:whats?app\s+(?:with|to|for))\s+(.+?)(?:\s+on\s+whats?app)?$",
            r"open\s+chat\s+(?:with\s+|for\s+|to\s+)?(.+?)(?:\s+on\s+whats?app)?$",
            r"open\s+(?:the\s+)?([a-z0-9+.' ()-]+?)\s+(?:chat\s+on\s+whats?app|conversation\s+on\s+whats?app)$",
        )
        for ocp in open_chat_patterns:
            m = re.search(ocp, lower)
            if m:
                cand = _clean_contact(clean_cmd[m.start(1):m.end(1)])
                if cand and cand.lower() not in NON_CONTACT_WORDS:
                    return [
                        {
                            "id": "whatsapp_open_chat",
                            "step": 1,
                            "depends_on": [],
                            "action": f"Open WhatsApp chat with {cand}",
                            "is_background": True,
                            "skill": "whatsapp",
                            "skill_operation": "whatsapp_open_chat",
                            "skill_params": {"contact": cand},
                            "expect_ocr": "",
                            "expect_visual": "",
                        }
                    ]
        return None

    # ── 8. Text Message Intent Extraction (Multi-Pattern Matcher) ──
    contact = None
    message = None

    # Pattern 1 (Explicit saying/that/with text with send to):
    # e.g. "send message to John on whatsapp saying hello"
    # e.g. "send report to Dr. Smith on WhatsApp saying here is the file"
    # e.g. "send message to Dr. Smith on WhatsApp with text please review"
    m_send_to_saying = re.search(
        r"send\s+(?:.+?\s+)?to\s+([a-z0-9+.' ()-]+?)(?:\s+(?:in|on)\s+whats?app)?\s+(?:saying\s+|that\s+says\s+|that\s+|telling\s+(?:him\s+|her\s+|them\s+)?|with\s+(?:the\s+)?(?:text|message)\s+|to\s+)(.+)$",
        lower
    )
    if m_send_to_saying:
        cand_c = _clean_contact(clean_cmd[m_send_to_saying.start(1):m_send_to_saying.end(1)])
        cand_m = _clean_message(clean_cmd[m_send_to_saying.start(2):m_send_to_saying.end(2)])
        if cand_c and cand_c.lower() not in NON_CONTACT_WORDS and cand_m:
            contact, message = cand_c, cand_m

    # Pattern 2: "send [a] [whatsapp] to <contact> on whatsapp [<msg>]"
    if not contact:
        m_send_to_wa_msg = re.search(
            r"send\s+(?:(?:a\s+)?whats?app\s+)?to\s+([a-z0-9+.' ()-]+?)\s+(?:in|on)\s+whats?app(?:\s+(.+))?$",
            lower
        )
        if m_send_to_wa_msg:
            cand_c = _clean_contact(clean_cmd[m_send_to_wa_msg.start(1):m_send_to_wa_msg.end(1)])
            cand_m = _clean_message(clean_cmd[m_send_to_wa_msg.start(2):m_send_to_wa_msg.end(2)]) if m_send_to_wa_msg.group(2) else ""
            if cand_c and cand_c.lower() not in NON_CONTACT_WORDS:
                contact, message = cand_c, cand_m

    # Pattern 3: "send <msg> message to [the] <contact> [contact] in/on whatsapp"
    if not contact:
        mA = re.search(
            r"send\s+(.+?)\s+message\s+(?:to|for)\s+(?:the\s+)?([a-z0-9+.' ()-]+?)(?:\s+contat?ct)?(?:\s+(?:in|on)\s+whats?app|\s*$)",
            lower
        )
        if mA:
            cand_m = _clean_message(clean_cmd[mA.start(1):mA.end(1)])
            cand_c = _clean_contact(clean_cmd[mA.start(2):mA.end(2)])
            if cand_c and cand_c.lower() not in NON_CONTACT_WORDS and cand_m:
                contact, message = cand_c, cand_m

    # Pattern 4: "tell <contact> [on whatsapp] [that/to] <msg>"
    if not contact:
        mB = re.search(
            r"tell\s+([a-z0-9+.' ()-]+?)(?:\s+on\s+whats?app)?\s*[:,-]?\s+(?:that\s+|to\s+)(.+)$",
            lower
        )
        if mB:
            cand_c = _clean_contact(clean_cmd[mB.start(1):mB.end(1)])
            cand_m = _clean_message(clean_cmd[mB.start(2):mB.end(2)])
            if cand_c and cand_c.lower() not in NON_CONTACT_WORDS and cand_m:
                contact, message = cand_c, cand_m

    # Pattern 5: "message/text <contact> [on whatsapp] saying/that/with text <msg>" or ": <msg>"
    if not contact:
        mC = re.search(
            r"^(?:please\s+)?(?:message|text)\s+([a-z0-9+.' ()-]+?)(?:\s+on\s+whats?app)?\s*[:,-]\s*(.+)$",
            lower
        ) or re.search(
            r"^(?:please\s+)?(?:message|text)\s+([a-z0-9+.' ()-]+?)(?:\s+on\s+whats?app)?\s+(?:saying\s+|that\s+says\s+|that\s+|telling\s+(?:him\s+|her\s+|them\s+)?|with\s+(?:the\s+)?(?:text|message)\s+|to\s+)(.+)$",
            lower
        )
        if mC:
            cand_c = _clean_contact(clean_cmd[mC.start(1):mC.end(1)])
            cand_m = _clean_message(clean_cmd[mC.start(2):mC.end(2)])
            if cand_c and cand_c.lower() not in NON_CONTACT_WORDS:
                contact, message = cand_c, cand_m

    # Pattern 6: "message/text <contact> on whatsapp [<msg>]"
    if not contact:
        mC2 = re.search(
            r"^(?:please\s+)?(?:message|text)\s+([a-z0-9+.' ()-]+?)\s+on\s+whats?app(?:\s+(.+))?$",
            lower
        )
        if mC2:
            cand_c = _clean_contact(clean_cmd[mC2.start(1):mC2.end(1)])
            cand_m = _clean_message(clean_cmd[mC2.start(2):mC2.end(2)]) if mC2.group(2) else ""
            if cand_c and cand_c.lower() not in NON_CONTACT_WORDS:
                contact, message = cand_c, cand_m

    # Pattern 7: "send <contact> [a] [whatsapp] message/text [saying/that/with text] <msg>"
    if not contact:
        mD = re.search(
            r"send\s+([a-z0-9+.' ()-]+?)\s+(?:a\s+)?(?:whats?app\s+)?(?:message|text)\s*(?:on\s+whats?app\s*)?[:,-]?\s*(?:saying\s+|that\s+says\s+|that\s+|with\s+(?:the\s+)?(?:text|message)\s+)?(.+)$",
            lower
        )
        if mD:
            cand_c = _clean_contact(clean_cmd[mD.start(1):mD.end(1)])
            cand_m = _clean_message(clean_cmd[mD.start(2):mD.end(2)])
            if cand_c and cand_c.lower() not in NON_CONTACT_WORDS and cand_m and not re.search(r"\b(?:to|on|in)\b", cand_c, flags=re.IGNORECASE):
                contact, message = cand_c, cand_m

    # Pattern 8: "send <contact> a whatsapp [saying/that/with text] <msg>"
    if not contact:
        mD2 = re.search(
            r"send\s+([a-z0-9+.' ()-]+?)\s+(?:a\s+)?whats?app\s*[:,-]?\s*(?:saying\s+|that\s+says\s+|that\s+|with\s+(?:the\s+)?(?:text|message)\s+)?(.+)$",
            lower
        )
        if mD2:
            cand_c = _clean_contact(clean_cmd[mD2.start(1):mD2.end(1)])
            cand_m = _clean_message(clean_cmd[mD2.start(2):mD2.end(2)])
            if cand_c and cand_c.lower() not in NON_CONTACT_WORDS and cand_m and not re.search(r"\b(?:to|on|in)\b", cand_c, flags=re.IGNORECASE):
                contact, message = cand_c, cand_m

    # Pattern 9: "send [a] [whatsapp] [message/text] to <contact> [on whatsapp] [:] [saying/that/with text] <msg>"
    if not contact:
        mE = re.search(
            r"send\s+(?:a\s+)?(?:whats?app\s+)?(?:message\s+|text\s+)?(?:on\s+whats?app\s+)?to\s+([a-z0-9+.' ()-]+?)(?:\s+on\s+whats?app)?\s*[:,-]\s*(?:saying\s+|that\s+says\s+|that\s+|with\s+(?:the\s+)?(?:text|message)\s+)?(.*)$",
            lower
        ) or re.search(
            r"send\s+(?:a\s+)?(?:whats?app\s+)?(?:message\s+|text\s+)?(?:on\s+whats?app\s+)?to\s+([a-z0-9+.' ()-]+?)(?:\s+on\s+whats?app)?\s+(?:saying\s+|that\s+says\s+|that\s+|with\s+(?:the\s+)?(?:text|message)\s+)(.*)$",
            lower
        )
        if mE:
            cand_c = _clean_contact(clean_cmd[mE.start(1):mE.end(1)])
            cand_m = _clean_message(clean_cmd[mE.start(2):mE.end(2)])
            if cand_c and cand_c.lower() not in NON_CONTACT_WORDS:
                contact, message = cand_c, cand_m

    # Pattern 10: "send [a] whatsapp to <contact> [<msg>]"
    if not contact:
        mE2 = re.search(
            r"send\s+(?:a\s+)?whats?app\s+(?:message\s+|text\s+)?to\s+([a-z0-9+.' ()-]+?)(?:\s+on\s+whats?app)?(?:\s+(.+))?$",
            lower
        )
        if mE2:
            cand_c = _clean_contact(clean_cmd[mE2.start(1):mE2.end(1)])
            cand_m = _clean_message(clean_cmd[mE2.start(2):mE2.end(2)]) if mE2.group(2) else ""
            if cand_c and cand_c.lower() not in NON_CONTACT_WORDS:
                words = cand_c.split()
                if not cand_m and len(words) > 1:
                    contact = words[0]
                    message = " ".join(words[1:])
                else:
                    contact, message = cand_c, cand_m

    # Pattern 11: "whatsapp [message] [to] <contact> [:] [saying/that/with text] <msg>"
    if not contact:
        mF = re.search(
            r"^(?:please\s+)?whats?app\s+(?:message\s+)?(?:to\s+)?([a-z0-9+.' ()-]+?)\s*[:,-]\s*(?:saying\s+|that\s+says\s+|that\s+|with\s+(?:the\s+)?(?:text|message)\s+)?(.*)$",
            lower
        ) or re.search(
            r"^(?:please\s+)?whats?app\s+(?:message\s+)?(?:to\s+)?([a-z0-9+.' ()-]+?)\s+(?:saying\s+|that\s+says\s+|that\s+|with\s+(?:the\s+)?(?:text|message)\s+)(.*)$",
            lower
        )
        if mF:
            cand_c = _clean_contact(clean_cmd[mF.start(1):mF.end(1)])
            cand_m = _clean_message(clean_cmd[mF.start(2):mF.end(2)])
            if cand_c and cand_c.lower() not in NON_CONTACT_WORDS:
                contact, message = cand_c, cand_m

    # Pattern 12: "whatsapp [to] <contact> [<msg>]"
    if not contact:
        mF2 = re.search(
            r"^(?:please\s+)?whats?app\s+(?:message\s+)?(?:to\s+)?([a-z0-9+.' ()-]+?)(?:\s+(.+))?$",
            lower
        )
        if mF2:
            cand_c = _clean_contact(clean_cmd[mF2.start(1):mF2.end(1)])
            cand_m = _clean_message(clean_cmd[mF2.start(2):mF2.end(2)]) if mF2.group(2) else ""
            if cand_c and cand_c.lower() not in NON_CONTACT_WORDS:
                contact, message = cand_c, cand_m

    # Fallback to _extract_contact & _extract_message
    if not contact:
        cand_c = _extract_contact(clean_cmd)
        if cand_c and cand_c.lower() not in NON_CONTACT_WORDS:
            contact = cand_c
            cand_m = _extract_message(clean_cmd)
            if cand_m:
                message = cand_m

    if contact and message:
        return [
            {
                "id": "whatsapp_send_message",
                "step": 1,
                "depends_on": [],
                "action": f"Send message '{message}' to {contact} via WhatsApp",
                "is_background": True,
                "skill": "whatsapp",
                "skill_operation": "whatsapp_send_message",
                "skill_params": {"contact": contact, "message": message},
                "expect_ocr": "",
                "expect_visual": "",
            }
        ]

    if contact and not message:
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
    if operation == "whatsapp_read_messages":
        return SpecialistAction("whatsapp_read_messages", step.get("skill_params", {}), "Read messages via WhatsApp V10 Kernel")
    return None
