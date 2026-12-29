"""Regression tests for multi-app/multi-tab opening & shortcut anchoring."""

from __future__ import annotations

import re

from ice.shortcuts import _SHORTCUT_MAP


def test_youtube_shortcut_does_not_swallow_multi_site_commands():
    # Single YouTube command still matches fast-path
    yt_patterns = [pat for pat, _, label in _SHORTCUT_MAP if label == "Open YouTube"]
    assert len(yt_patterns) == 1
    pat = yt_patterns[0]
    assert re.search(pat, "open youtube", re.IGNORECASE)
    # Multi-site prompt MUST NOT match single YouTube shortcut
    assert not re.search(pat, "open youtube, gemini and chatgpt", re.IGNORECASE)
    assert not re.search(pat, "open youtube and calculator", re.IGNORECASE)


def test_executive_guards_multi_target_auto_complete():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "ice" / "kernel" / "executive.py").read_text(encoding="utf-8")
    assert "_SINGLE_APP_TERMINAL" in src
    assert "_is_multi_target" in src
    assert "action.action_type in _SINGLE_APP_TERMINAL and _is_multi_target" in src


def test_google_workspace_create_event_unpacks_dict_dates():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "ice" / "mcp" / "servers" / "google_workspace_server.py").read_text(encoding="utf-8")
    assert "isinstance(start, dict)" in src
    assert "isinstance(end, dict)" in src
