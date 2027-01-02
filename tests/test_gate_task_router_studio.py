"""Tests for gating task_router.try_studio_pipeline using only tmp_path and the real SafetyGate."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from ice.agent import Agent
from ice.kernel import safety as safety_mod
from ice.kernel.safety import SafetyGate
from ice.task_router import try_studio_pipeline


def _make_agent(monkeypatch, tmp_path: Path, *, confirm_return: bool, primary_tool: str = "threejs", theme: str = "cyberpunk"):
    monkeypatch.setenv("ICE_STUDIO_PIPELINE_ENABLED", "1")
    monkeypatch.setenv("ICE_STUDIO_OUT_DIR", str(tmp_path))
    monkeypatch.setattr(safety_mod, "get_safety_gate", lambda: SafetyGate())
    import ice.speak as speak_mod
    monkeypatch.setattr(speak_mod, "say", lambda *a, **kw: None)
    import ice.studio_router as sr
    monkeypatch.setattr(
        sr,
        "route_3d_request",
        lambda cmd, memory_context="": SimpleNamespace(
            primary_tool=primary_tool,
            reason="test route",
            blueprint=sr.SceneBlueprint(theme=theme),
        ),
    )

    agent = Agent.__new__(Agent)
    agent._ui = MagicMock()
    asked: list[tuple[str, str]] = []

    def fake_confirm(action_type: str, question: str) -> bool:
        asked.append((action_type, question))
        return confirm_return

    agent._confirm_action = fake_confirm
    return agent, asked


def test_studio_pipeline_new_bundle_creates_without_prompt(monkeypatch, tmp_path):
    agent, asked = _make_agent(monkeypatch, tmp_path, confirm_return=False, primary_tool="threejs", theme="cyber_city")

    assert try_studio_pipeline(agent, "create a 3d cyberpunk city") is True
    assert asked == []
    assert (tmp_path / "cyber_city" / "index.html").is_file()
    assert (tmp_path / "cyber_city" / "manifest.json").is_file()


def test_studio_pipeline_overwrite_prompts_exact_paths_deny_keeps_file(monkeypatch, tmp_path):
    scene_dir = (tmp_path / "cyber_city").resolve()
    scene_dir.mkdir(parents=True)
    html_file = scene_dir / "index.html"
    html_file.write_text("ORIGINAL HTML", encoding="utf-8")

    agent, asked = _make_agent(monkeypatch, tmp_path, confirm_return=False, primary_tool="threejs", theme="cyber_city")

    assert try_studio_pipeline(agent, "create a 3d cyberpunk city") is True
    assert len(asked) == 1
    assert asked[0][0] == "overwrite_file"
    assert str(html_file) in asked[0][1]
    assert html_file.read_text(encoding="utf-8") == "ORIGINAL HTML"


def test_studio_pipeline_overwrite_approve_writes_exact_paths(monkeypatch, tmp_path):
    scene_dir = (tmp_path / "cyber_city").resolve()
    scene_dir.mkdir(parents=True)
    html_file = scene_dir / "index.html"
    html_file.write_text("ORIGINAL HTML", encoding="utf-8")

    agent, asked = _make_agent(monkeypatch, tmp_path, confirm_return=True, primary_tool="threejs", theme="cyber_city")

    assert try_studio_pipeline(agent, "create a 3d cyberpunk city") is True
    assert len(asked) == 1
    assert asked[0][0] == "overwrite_file"
    assert str(html_file) in asked[0][1]
    assert html_file.read_text(encoding="utf-8") != "ORIGINAL HTML"


def test_studio_pipeline_godot_overwrite_shows_exact_project_path(monkeypatch, tmp_path):
    godot_dir = (tmp_path / "hero_realm" / "godot").resolve()
    godot_dir.mkdir(parents=True)
    proj_file = godot_dir / "project.godot"
    proj_file.write_text("ORIGINAL GODOT", encoding="utf-8")

    agent, asked = _make_agent(monkeypatch, tmp_path, confirm_return=False, primary_tool="godot", theme="hero_realm")

    assert try_studio_pipeline(agent, "build a playable game in godot") is True
    assert len(asked) == 1
    assert asked[0][0] == "overwrite_file"
    assert str(proj_file) in asked[0][1]
    assert proj_file.read_text(encoding="utf-8") == "ORIGINAL GODOT"


def test_studio_pipeline_gate_error_fails_closed(monkeypatch, tmp_path):
    agent, asked = _make_agent(monkeypatch, tmp_path, confirm_return=True, primary_tool="threejs", theme="cyber_city")

    def boom(*args, **kwargs):
        raise RuntimeError("gate boom")

    monkeypatch.setattr(safety_mod, "authorize_action", boom)

    assert try_studio_pipeline(agent, "create a 3d cyberpunk city") is True
    assert asked == []
    assert not (tmp_path / "cyber_city" / "index.html").exists()
