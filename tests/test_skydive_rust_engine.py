"""Tests for Skydive-style Rust engine: multi-command split, SKILL.md loader, and safe FS ops."""

from __future__ import annotations

from pathlib import Path

import ice_core

from ice.skills_loader import SkillRegistry
from ice.skydive_engine import execute_multi_open, handle_file_command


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
    reg = SkillRegistry(Path(r"D:\ice\skills"))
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

    # Safe delete WITHOUT confirmation MUST block (Freefall guardrail)
    blocked = handle_file_command(f"delete file {f}", confirm_delete=False)
    assert blocked["ok"] is False
    assert "CONFIRM_REQUIRED" in blocked["message"]
    assert f.exists()

    # Safe delete WITH confirmation succeeds
    deleted = handle_file_command(f"delete file {f}", confirm_delete=True)
    assert deleted["ok"] is True
    assert not f.exists()

    # Protected Windows system path MUST ALWAYS block even with confirm_delete=True
    sys_ok, sys_msg = ice_core.fs_safe_delete(r"C:\Windows\System32", True)
    assert sys_ok is False
    assert "BLOCKED" in sys_msg
