"""Tests for Skydive-style Rust engine: multi-command split, SKILL.md loader, and safe FS ops."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import ice_core

from ice.skills_loader import SkillRegistry
from ice.skydive_engine import (
    ask_gemma4_edge,
    execute_multi_open,
    format_file_result,
    handle_file_command,
    try_edge_gemma_query,
)
from ice.task_router import try_skydive_fast_path
from ice_cloud.jobs import redact_dict


def test_rust_split_multi_command_and_execute_all_targets():
    cmd = "open youtube, gemini, chatgpt and calculator and notepad"
    parts = ice_core.split_multi_command(cmd)
    assert parts == [
        "open youtube",
        "open gemini",
        "open chatgpt",
        "open calculator",
        "open notepad",
    ]

    urls, apps = [], []
    res = execute_multi_open(
        cmd,
        open_url_fn=lambda u: urls.append(u),
        open_app_fn=lambda a: apps.append(a),
    )
    assert len(res["opened"]) == 5
    assert res["skipped"] == []
    assert "https://www.youtube.com" in urls
    assert "https://gemini.google.com" in urls
    assert "https://chatgpt.com" in urls
    assert "calc.exe" in apps
    assert "notepad.exe" in apps


def test_rust_skill_md_progressive_disclosure():
    reg = SkillRegistry(Path(__file__).resolve().parents[1] / "skills")
    assert "file-explorer-ops" in reg.compact_catalog()
    matched = reg.match("delete a file and create a folder in explorer", top_k=1)
    assert len(matched) == 1
    assert matched[0].name == "file-explorer-ops"

    wa = reg.match("send a whatsapp message to John", top_k=1)
    assert wa[0].name == "whatsapp-assistant"

    active_prompt = reg.build_active_prompt("open youtube, gemini and notepad", top_k=1)
    assert "multi-app-windows" in active_prompt
    assert "whatsapp-assistant" not in active_prompt


def test_rust_native_file_explorer_crud_and_safety_guardrails(tmp_path):
    sub = tmp_path / "ice_test_dir"
    f = sub / "hello.txt"

    # Create folder & file
    assert handle_file_command(f"create folder {sub}")["ok"] is True
    assert handle_file_command(f"create file {f}")["ok"] is True
    assert f.exists()

    # List dir
    listed = handle_file_command(f"list files in {sub}")
    assert listed["count"] == 1
    assert listed["entries"][0][0] == "hello.txt"

    # Find file
    found = handle_file_command(f"find files named hello in {tmp_path}")
    assert any("hello.txt" in p for p in found["hits"])

    # Rename (bare filename resolved against parent dir) & move (full path)
    renamed = handle_file_command(f"rename file {f} to renamed.txt")
    assert renamed["ok"] is True
    f_renamed = sub / "renamed.txt"
    assert f_renamed.exists() and not f.exists()
    assert "Moved " in format_file_result(renamed)

    f_moved = tmp_path / "moved.txt"
    moved = handle_file_command(f"move {f_renamed} to {f_moved}")
    assert moved["ok"] is True
    assert f_moved.exists() and not f_renamed.exists()
    f = f_moved

    # Human-readable list formatting (no raw Python dict dumps)
    assert "Found 1 items" in format_file_result(listed)

    # Safe delete WITHOUT confirmation MUST block (Freefall guardrail)
    blocked = handle_file_command(f"delete file {f}", confirm_delete=False)
    assert blocked["ok"] is False
    assert "CONFIRM_REQUIRED" in blocked["message"]
    assert f.exists()

    # Safe delete WITH confirmation uses send2trash (mocked here)
    trashed = []
    with patch("send2trash.send2trash", side_effect=lambda p: trashed.append(str(p))):
        deleted = handle_file_command(f"delete file {f}", confirm_delete=True)
    assert deleted["ok"] is True
    assert trashed == [str(f.resolve())]
    assert "Recycle Bin" in deleted["message"]

    # Protected Windows, multi-user sensitive dirs, .git, and traversal paths MUST ALWAYS block
    for protected in (
        r"C:\Windows\System32",
        r"C:\ProgramData\secret",
        r"C:\Recovery",
        r"C:\Users\bob\.ssh\id_rsa",
        r"C:\Users\alice\.aws\credentials",
        r"C:\Users\carol\.config\gcloud\creds.json",
        r"C:\Users\bob\Downloads\..\.ssh\id_rsa",
        r"D:\ice\.git\config",
        r"C:\\",
        r"\\?\C:\Windows\System32",
    ):
        sys_ok, sys_msg = ice_core.fs_safe_delete(protected, True)
        assert sys_ok is False, f"Expected block for {protected}, got {sys_ok}: {sys_msg}"
        assert "BLOCKED" in sys_msg, f"Expected BLOCKED msg for {protected}, got: {sys_msg}"


def test_task_router_delete_confirmation_hook(tmp_path):
    target = tmp_path / "confirm_me.txt"
    target.write_text("hi", encoding="utf-8")

    class _FakeUI:
        def __init__(self):
            self.events = []

        def emit(self, kind, payload):
            self.events.append((kind, payload))

    class _FakeAgent:
        def __init__(self, approve: bool):
            self._ui = _FakeUI()
            self._approve = approve
            self.prompts = []

        def _confirm_action(self, action_key: str, question: str) -> bool:
            self.prompts.append((action_key, question))
            return self._approve

    with patch("ice.speak.say"):
        denied_agent = _FakeAgent(approve=False)
        assert try_skydive_fast_path(denied_agent, f"delete file {target}") is True
        assert target.exists()
        assert denied_agent.prompts[0][0] == "delete_file"
        assert any("cancelled" in str(p).lower() for k, p in denied_agent._ui.events if k == "chat")

        trashed = []
        approved_agent = _FakeAgent(approve=True)
        with patch("send2trash.send2trash", side_effect=lambda p: trashed.append(str(p))):
            assert try_skydive_fast_path(approved_agent, f"delete file {target}") is True
        assert trashed == [str(target.resolve())]
        assert any("Recycle Bin" in str(p) for k, p in approved_agent._ui.events if k == "chat")


def test_edge_gemma_keep_alive_and_routing_guard(monkeypatch):
    monkeypatch.delenv("OLLAMA_KEEP_ALIVE", raising=False)
    monkeypatch.setenv("ICE_EDGE_GEMMA_ENABLED", "1")
    fake_resp = MagicMock()
    fake_resp.json.return_value = {"message": {"content": "Edge OK"}}
    fake_resp.raise_for_status.return_value = None

    with patch("ice.skydive_engine.httpx.post", return_value=fake_resp) as mock_post:
        out = ask_gemma4_edge("Reply OK")
        assert out == "Edge OK"
        payload = mock_post.call_args.kwargs["json"]
        assert payload["think"] is False
        assert payload["keep_alive"] == "30m"

        # Normal desktop commands MUST NOT be hijacked by Edge Gemma
        assert try_edge_gemma_query("open notepad") is None
        assert try_edge_gemma_query("send whatsapp to mom") is None

        # Explicit trigger DOES route
        assert try_edge_gemma_query("ask gemma what is 2+2?") == "Edge OK"

    # Connection error falls through cleanly
    with patch("ice.skydive_engine.httpx.post", side_effect=RuntimeError("offline")):
        assert try_edge_gemma_query("ask gemma ping") is None


def test_cloud_redact_dict_uses_rust_secret_redaction():
    sample = {
        "note": "leaked sk-1234567890abcdef and hf_ABCDEFGHIJKLMNOP",
        "nested": ["Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"],
        "api_key": "raw-value",
    }
    redacted = redact_dict(sample)
    assert "sk-1234567890abcdef" not in redacted["note"]
    assert "hf_ABCDEFGHIJKLMNOP" not in redacted["note"]
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["nested"][0] == "[REDACTED]"


def test_open_renamed_file_memory_and_tts_speak(tmp_path):
    from ice.agent import Agent
    from ice.world_model import WorldState

    f = tmp_path / "note.txt"
    f2 = tmp_path / "note_renamed.txt"
    handle_file_command(f"create file {f}")
    handle_file_command(f"rename file {f} to note_renamed.txt")

    opened = []
    res = handle_file_command("open that file i renamed before", open_file_fn=lambda p: opened.append(p))
    assert res is not None and res["ok"] is True
    assert opened == [str(f2)]
    assert format_file_result(res) == "Opened note_renamed.txt."

    # Skydive multi-open emits AND speaks aloud via TTS
    spoken = []

    class _UI:
        def __init__(self):
            self.events = []

        def emit(self, k, v):
            self.events.append((k, v))

    class _A:
        _ui = _UI()

    with patch("ice.skydive_engine.webbrowser.open_new_tab"), \
         patch("ice.skydive_engine.os.startfile", create=True), \
         patch("ice.speak.say", side_effect=lambda m: spoken.append(m)):
        assert try_skydive_fast_path(_A(), "open youtube and calculator") is True
    assert spoken and "youtube" in spoken[0].lower() and "calculator" in spoken[0].lower()

    # Gmail summary strips email address, URLs, and unsubscribe boilerplate
    ws = WorldState()
    ws.last_service_result = {
        "headers": {
            "From": "Pinterest <recommendations@discover.pinterest.com>",
            "Subject": "New design ideas for you",
        },
        "body": "We picked 10 fresh design ideas based on your boards. https://pinterest.com/track/123 Unsubscribe anytime.",
    }
    with patch("ice.skydive_engine.ask_gemma4_edge", side_effect=RuntimeError("offline")):
        summary = Agent._format_latest_email(ws)
    assert summary is not None
    assert "recommendations@discover.pinterest.com" not in summary
    assert "https://" not in summary
    assert "unsubscribe" not in summary.lower()
    assert "Pinterest" in summary and "New design ideas" in summary
