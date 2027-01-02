"""Tests for gating task_router.try_skydive_fast_path using only tmp_path and fake network."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from ice.agent import Agent
from ice.kernel import safety as safety_mod
from ice.kernel.safety import SafetyGate
from ice.skydive_engine import execute_multi_open
from ice.task_router import try_skydive_fast_path


def _make_agent(monkeypatch, *, confirm_return: bool):
    monkeypatch.setattr(safety_mod, "get_safety_gate", lambda: SafetyGate())
    import ice.speak as speak_mod
    monkeypatch.setattr(speak_mod, "say", lambda *a, **kw: None)
    agent = Agent.__new__(Agent)
    agent._ui = MagicMock()
    asked: list[tuple[str, str]] = []

    def fake_confirm(action_type: str, question: str) -> bool:
        asked.append((action_type, question))
        return confirm_return

    agent._confirm_action = fake_confirm
    return agent, asked


def test_delete_file_resolves_path_before_prompt_approve_deny_error(monkeypatch, tmp_path: Path):
    import send2trash
    trashed: list[str] = []
    monkeypatch.setattr(send2trash, "send2trash", lambda p: trashed.append(str(p)))

    sub = tmp_path / "sub"
    sub.mkdir()
    target = (tmp_path / "victim.txt").resolve()
    target.write_text("KEEP ME", encoding="utf-8")
    raw_cmd = f'delete file "{sub}\\..\\victim.txt"'

    # Deny
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    assert try_skydive_fast_path(agent, raw_cmd) is True
    assert len(asked) == 1
    assert asked[0][0] == "delete_file"
    assert "recycle bin" in asked[0][1].lower()
    assert str(target) in asked[0][1]
    assert trashed == []
    assert target.exists() and target.read_text(encoding="utf-8") == "KEEP ME"

    # Gate error
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    monkeypatch.setattr(safety_mod, "authorize_action", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    assert try_skydive_fast_path(agent, raw_cmd) is True
    assert asked == []
    assert trashed == []
    assert target.exists()

    # Approve -> calls fake send2trash with exact resolved path
    monkeypatch.undo()
    monkeypatch.setattr(send2trash, "send2trash", lambda p: trashed.append(str(p)))
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    assert try_skydive_fast_path(agent, raw_cmd) is True
    assert len(asked) == 1
    assert asked[0][0] == "delete_file"
    assert str(target) in asked[0][1]
    assert trashed == [str(target)]


def test_delete_recycle_failure_never_falls_back_to_permanent_delete(monkeypatch, tmp_path: Path):
    import send2trash

    def fail_trash(p):
        raise OSError("recycle bin unavailable")

    monkeypatch.setattr(send2trash, "send2trash", fail_trash)
    target = (tmp_path / "precious.txt").resolve()
    target.write_text("DO NOT PERMANENTLY DELETE", encoding="utf-8")

    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    assert try_skydive_fast_path(agent, f'delete file "{target}"') is True
    assert len(asked) == 1
    assert target.exists() and target.read_text(encoding="utf-8") == "DO NOT PERMANENTLY DELETE"
    chat_msgs = [str(call.args[1]) for call in agent._ui.emit.call_args_list if call.args and call.args[0] == "chat"]
    assert any("nothing was permanently deleted" in m.lower() for m in chat_msgs)


def test_delete_folder_says_folder_file_count_and_recycle_bin(monkeypatch, tmp_path: Path):
    import send2trash
    trashed: list[str] = []
    monkeypatch.setattr(send2trash, "send2trash", lambda p: trashed.append(str(p)))

    folder = (tmp_path / "old_project").resolve()
    nested = folder / "nested"
    nested.mkdir(parents=True)
    (folder / "a.txt").write_text("1", encoding="utf-8")
    (folder / "b.txt").write_text("2", encoding="utf-8")
    (nested / "c.txt").write_text("3", encoding="utf-8")
    raw_cmd = f'delete folder "{folder}"'

    # Deny -> warns folder, 3 files, Recycle Bin; keeps folder
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    assert try_skydive_fast_path(agent, raw_cmd) is True
    assert len(asked) == 1
    assert asked[0][0] == "delete_file"
    msg = asked[0][1].lower()
    assert "folder" in msg
    assert "3 files" in msg
    assert "recycle bin" in msg
    assert str(folder) in asked[0][1]
    assert trashed == []
    assert folder.exists() and (nested / "c.txt").exists()

    # Approve -> calls fake send2trash with exact resolved folder path
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    assert try_skydive_fast_path(agent, raw_cmd) is True
    assert len(asked) == 1
    assert trashed == [str(folder)]


def test_rename_file_prompts_exact_resolved_paths_and_acts_on_them(monkeypatch, tmp_path: Path):
    sub = tmp_path / "sub"
    sub.mkdir()
    src = (tmp_path / "old.txt").resolve()
    dst = (tmp_path / "new.txt").resolve()
    src.write_text("hello", encoding="utf-8")
    raw_cmd = f'rename "{sub}\\..\\old.txt" to new.txt'

    # Deny
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    assert try_skydive_fast_path(agent, raw_cmd) is True
    assert len(asked) == 1
    assert asked[0][0] == "rename_file"
    assert str(src) in asked[0][1] and str(dst) in asked[0][1]
    assert src.exists() and not dst.exists()

    # Approve
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    assert try_skydive_fast_path(agent, raw_cmd) is True
    assert len(asked) == 1
    assert asked[0][0] == "rename_file"
    assert str(src) in asked[0][1] and str(dst) in asked[0][1]
    assert not src.exists() and dst.exists() and dst.read_text(encoding="utf-8") == "hello"


def test_move_file_warns_on_overwrite_and_handles_gate_error(monkeypatch, tmp_path: Path):
    dest_dir = tmp_path / "dest"
    dest_dir.mkdir()
    src = (tmp_path / "a.txt").resolve()
    dst = (dest_dir / "a.txt").resolve()
    src.write_text("NEW", encoding="utf-8")
    dst.write_text("EXISTING", encoding="utf-8")
    raw_cmd = f'move "{src}" to "{dst}"'

    # Deny warns about overwrite
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    assert try_skydive_fast_path(agent, raw_cmd) is True
    assert len(asked) == 1
    assert asked[0][0] == "move_file"
    assert "overwrite" in asked[0][1].lower()
    assert str(src) in asked[0][1] and str(dst) in asked[0][1]
    assert src.read_text(encoding="utf-8") == "NEW"
    assert dst.read_text(encoding="utf-8") == "EXISTING"

    # Gate error fails closed
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    monkeypatch.setattr(safety_mod, "authorize_action", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    assert try_skydive_fast_path(agent, raw_cmd) is True
    assert asked == []
    assert dst.read_text(encoding="utf-8") == "EXISTING"


def test_create_file_new_is_unprompted_overwrite_prompts(monkeypatch, tmp_path: Path):
    new_file = (tmp_path / "fresh.txt").resolve()
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    assert try_skydive_fast_path(agent, f'create file "{new_file}"') is True
    assert asked == []
    assert new_file.exists()

    # Overwrite existing content -> deny preserves file
    new_file.write_text("IMPORTANT DATA", encoding="utf-8")
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    assert try_skydive_fast_path(agent, f'create file "{new_file}"') is True
    assert len(asked) == 1
    assert asked[0][0] == "overwrite_file"
    assert str(new_file) in asked[0][1]
    assert new_file.read_text(encoding="utf-8") == "IMPORTANT DATA"

    # Overwrite -> approve proceeds
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    assert try_skydive_fast_path(agent, f'create file "{new_file}"') is True
    assert len(asked) == 1
    assert asked[0][0] == "overwrite_file"
    assert str(new_file) in asked[0][1]
    assert new_file.read_text(encoding="utf-8") == ""


def test_list_dir_stays_unprompted(monkeypatch, tmp_path: Path):
    (tmp_path / "alpha.txt").write_text("x", encoding="utf-8")
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    assert try_skydive_fast_path(agent, f'list files in "{tmp_path}"') is True
    assert asked == []


def test_execute_multi_open_skips_unallowlisted_targets():
    urls: list[str] = []
    apps: list[str] = []
    res = execute_multi_open(
        "open youtube and powershell and C:\\Windows\\System32\\evil.exe and notepad",
        open_url_fn=urls.append,
        open_app_fn=apps.append,
    )
    assert urls == ["https://www.youtube.com"]
    assert apps == ["notepad.exe"]
    assert "powershell" in res["skipped"]
    assert any("evil.exe" in s for s in res["skipped"])


def test_edge_gemma_loopback_unprompted_remote_host_gated(monkeypatch, tmp_path: Path):
    img = (tmp_path / "sample.png").resolve()
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    posts: list[tuple[str, dict]] = []

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "looks good"}}

    def fake_post(url, json=None, timeout=None):
        posts.append((url, json or {}))
        return FakeResp()

    monkeypatch.setattr("httpx.post", fake_post)
    monkeypatch.setenv("ICE_EDGE_GEMMA_ENABLED", "1")

    # Loopback -> unprompted
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    assert try_skydive_fast_path(agent, f'describe image "{img}": what is this') is True
    assert asked == []
    assert len(posts) == 1 and posts[0][0].startswith("http://127.0.0.1:11434/")

    # Remote host -> deny blocks upload and shows host + prompt + resolved image path
    posts.clear()
    monkeypatch.setenv("OLLAMA_HOST", "https://remote-ollama.example.com")
    agent, asked = _make_agent(monkeypatch, confirm_return=False)
    assert try_skydive_fast_path(agent, f'describe image "{img}": what is this') is True
    assert len(asked) == 1
    assert asked[0][0] == "cloud_upload"
    assert "remote-ollama.example.com" in asked[0][1]
    assert "what is this" in asked[0][1]
    assert str(img) in asked[0][1]
    assert posts == []

    # Remote host -> approve sends
    agent, asked = _make_agent(monkeypatch, confirm_return=True)
    assert try_skydive_fast_path(agent, f'describe image "{img}": what is this') is True
    assert len(asked) == 1
    assert len(posts) == 1 and posts[0][0].startswith("https://remote-ollama.example.com/")
