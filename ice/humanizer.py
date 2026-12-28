"""
ice/humanizer.py
────────────────
AI Response Humanizer — makes ICE's speech sound natural and warm,
not robotic or corporate.

Removes filler phrases, adds natural contractions, injects butler warmth,
and adjusts sentence rhythm for pleasant TTS delivery.

Usage:
    from ice.humanizer import humanize_response
    text = humanize_response(raw_ai_text)
    say(text)
"""

from __future__ import annotations

import re

# ── Filler phrases to strip ───────────────────────────────────────────────────

_FILLER_PATTERNS = [
    r"^certainly[!,.]?\s*",
    r"^of course[!,.]?\s*",
    r"^absolutely[!,.]?\s*",
    r"^sure[!,.]?\s*",
    r"^great[!,.]?\s*",
    r"^sure thing[!,.]?\s*",
    r"^no problem[!,.]?\s*",
    r"^as an ai(?: language model)?[,.]?\s*",
    r"^i('m| am) an ai[,.]?\s*",
    r"^i('m| am) just an ai[,.]?\s*",
    r"^i('m| am) a language model[,.]?\s*",
    r"^i(?:'m| am) sorry to hear that[,.]?\s*",
    r"^i(?:'m| am) happy to help[,.]?\s*",
    r"^i(?:'m| am) here to help[,.]?\s*",
    r"^i understand(?: your request)?[,.]?\s*",
    r"^understood[!,.]?\s*",
    r"^noted[!,.]?\s*",
    r"^okay[!,.]?\s*",
    r"^ok[!,.]?\s*",
    r"^roger that[!,.]?\s*",
    r"^affirmative[!,.]?\s*",
]

_FILLER_RE = re.compile(
    "|".join(_FILLER_PATTERNS),
    flags=re.IGNORECASE,
)

# ── Robotic contractions → natural contractions ───────────────────────────────

_CONTRACTIONS = [
    (r"\bI have\b", "I've"),
    (r"\bI will\b", "I'll"),
    (r"\bI am\b", "I'm"),
    (r"\bI would\b", "I'd"),
    (r"\bI had\b", "I'd"),
    (r"\bIt is\b", "It's"),
    (r"\bIt has\b", "It's"),
    (r"\bThat is\b", "That's"),
    (r"\bThat has\b", "That's"),
    (r"\bthat is\b", "that's"),
    (r"\bthat has\b", "that's"),
    (r"\bThere is\b", "There's"),
    (r"\bthere is\b", "there's"),
    (r"\bDo not\b", "Don't"),
    (r"\bdo not\b", "don't"),
    (r"\bCan not\b", "Can't"),
    (r"\bcan not\b", "can't"),
    (r"\bCannot\b", "Can't"),
    (r"\bcannot\b", "can't"),
    (r"\bWill not\b", "Won't"),
    (r"\bwill not\b", "won't"),
    (r"\bWould not\b", "Wouldn't"),
    (r"\bwould not\b", "wouldn't"),
    (r"\bHave not\b", "Haven't"),
    (r"\bhave not\b", "haven't"),
    (r"\bHas not\b", "Hasn't"),
    (r"\bhas not\b", "hasn't"),
    (r"\bDid not\b", "Didn't"),
    (r"\bdid not\b", "didn't"),
    (r"\bIs not\b", "Isn't"),
    (r"\bis not\b", "isn't"),
    (r"\bAre not\b", "Aren't"),
    (r"\bare not\b", "aren't"),
    (r"\bWas not\b", "Wasn't"),
    (r"\bwas not\b", "wasn't"),
    (r"\bWere not\b", "Weren't"),
    (r"\bwere not\b", "weren't"),
    (r"\bLet us\b", "Let's"),
    (r"\blet us\b", "let's"),
    (r"\bYou are\b", "You're"),
    (r"\byou are\b", "you're"),
    (r"\bYou will\b", "You'll"),
    (r"\byou will\b", "you'll"),
    (r"\bYou have\b", "You've"),
    (r"\byou have\b", "you've"),
    (r"\bThey are\b", "They're"),
    (r"\bthey are\b", "they're"),
    (r"\bWe are\b", "We're"),
    (r"\bwe are\b", "we're"),
    (r"\bWe have\b", "We've"),
    (r"\bwe have\b", "we've"),
    (r"\bWe will\b", "We'll"),
    (r"\bwe will\b", "we'll"),
]

_CONTRACTION_RE = [(re.compile(p), r) for p, r in _CONTRACTIONS]

# ── TTS-unfriendly patterns ───────────────────────────────────────────────────

_MARKDOWN_RE = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*|__(.+?)__|`(.+?)`|#+\s+")
_URL_RE = re.compile(r"https?://\S+")
_BULLET_RE = re.compile(r"^\s*[-•*]\s+", re.MULTILINE)
_NUMBERED_LIST_RE = re.compile(r"^\s*\d+\.\s+", re.MULTILINE)

# ── Butler success phrases ────────────────────────────────────────────────────

# These are injected when text starts with "done", "completed", etc.
_DONE_PHRASES = [
    "All taken care of.",
    "Consider it done.",
    "Done and dusted.",
    "Right away, handled.",
    "All set.",
]

_DONE_RE = re.compile(
    r"^(done|completed|finished|task complete|task completed|success)[.!]?\s*",
    re.IGNORECASE,
)


def _clean_markdown(text: str) -> str:
    """Strip markdown so TTS doesn't read asterisks and backticks."""
    text = _MARKDOWN_RE.sub(lambda m: next(g for g in m.groups() if g is not None), text)
    text = _BULLET_RE.sub("", text)
    text = _NUMBERED_LIST_RE.sub("", text)
    # Strip bare URLs — they sound awful read aloud
    text = _URL_RE.sub("the link", text)
    return text


def _apply_contractions(text: str) -> str:
    """Replace stiff formal constructions with natural contractions."""
    for pattern, replacement in _CONTRACTION_RE:
        text = pattern.sub(replacement, text)
    return text


def _strip_fillers(text: str) -> str:
    """Remove robotic opener phrases."""
    return _FILLER_RE.sub("", text).strip()


def _fix_rhythm(text: str) -> str:
    """
    Break up very long sentences and clean up double spaces.
    Also converts newlines → natural pauses (comma or period).
    """
    # Multiple newlines → period
    text = re.sub(r"\n{2,}", ". ", text)
    # Single newlines → space (they were list items, already stripped bullets)
    text = re.sub(r"\n", " ", text)
    # Clean up extra spaces
    text = re.sub(r"  +", " ", text)
    # Trim
    return text.strip()


def _capitalise_first(text: str) -> str:
    """Ensure the response starts with a capital letter."""
    if not text:
        return text
    return text[0].upper() + text[1:]


def humanize_response(text: str) -> str:
    """
    Full humanization pipeline:
      1. Strip robotic filler openers
      2. Remove markdown formatting (TTS-hostile)
      3. Apply natural contractions
      4. Fix sentence rhythm and spacing
      5. Capitalise first letter
    """
    if not text or not text.strip():
        return text

    text = _strip_fillers(text)
    text = _clean_markdown(text)
    text = _apply_contractions(text)
    text = _fix_rhythm(text)
    text = _capitalise_first(text)

    return text
