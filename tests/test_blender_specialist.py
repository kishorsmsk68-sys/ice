"""Tests for dedicated Blender AI specialist routing, ice-blender Ollama support, and dataset."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from ice import blender_ai_codegen, blender_generator


def test_complex_kingdom_prompt_bypasses_static_template():
    prompt = "make 3d kingdom with mutiple gadren and a lake and fountain and moree 50 houses"
    assert blender_generator.detect_model_type(prompt) == "ai_custom"
    # Simple generic prompts still use fast template
    assert blender_generator.detect_model_type("create a coffee cup") == "coffee_cup"


def test_build_pro_blender_script_invokes_ai_for_custom_kingdom(monkeypatch):
    called = {}

    def _fake_ai(desc: str) -> str:
        called["desc"] = desc
        return (
            "import bpy\n"
            "for i in range(5):\n"
            "    bpy.ops.mesh.primitive_cube_add(size=2, location=(i * 4, 0, 1))\n"
            "    bpy.context.active_object.name = f'KingdomHouse_{i}'\n"
        )

    monkeypatch.setattr(blender_ai_codegen, "generate_blender_code_ai", _fake_ai)
    script = blender_generator.build_pro_blender_script(
        "make 3d kingdom with mutiple gadren and a lake and fountain and moree 50 houses"
    )
    assert "kingdom" in called["desc"]
    assert "100% AI-Generated Scene" in script
    assert "KingdomHouse_" in script
    assert "KeyLight" not in script


def test_fetch_code_from_ai_prefers_local_ice_blender_then_falls_back(monkeypatch):
    # 1. When ICE_BLENDER_PREFER_LOCAL=1, tries local ice-blender first
    monkeypatch.setenv("ICE_BLENDER_PREFER_LOCAL", "1")
    monkeypatch.setattr(
        blender_ai_codegen,
        "_call_ollama_blender",
        lambda s, u: "```python\n" + ("import bpy\nbpy.ops.mesh.primitive_cube_add()\n" * 4) + "```",
    )
    code = blender_ai_codegen._fetch_code_from_ai("sys", "user")
    assert code is not None
    assert "bpy.ops.mesh.primitive_cube_add()" in code

    # 2. Default mode falls back to local ice-blender when cloud providers fail
    monkeypatch.delenv("ICE_BLENDER_PREFER_LOCAL", raising=False)
    def _boom(s, u):
        raise ConnectionError("cloud down")

    monkeypatch.setattr(blender_ai_codegen, "_GROQ_MODELS", [])
    monkeypatch.setattr(blender_ai_codegen, "_call_gemini", _boom)
    monkeypatch.setattr(blender_ai_codegen, "_call_openrouter", _boom)
    fallback_code = blender_ai_codegen._fetch_code_from_ai("sys", "user")
    assert fallback_code is not None
    assert "bpy.ops.mesh.primitive_cube_add()" in fallback_code


def test_blender_dataset_is_valid_jsonl_and_python():
    path = Path(__file__).resolve().parents[1] / "data" / "blender" / "blender_train.jsonl"
    assert path.exists()
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 5
    for line in lines:
        obj = json.loads(line)
        msgs = obj["messages"]
        assert len(msgs) == 3
        ast.parse(msgs[2]["content"])


def test_sculta_bridge_and_blender_glb_handoff(monkeypatch, tmp_path):
    from ice_cloud import sculta_bridge
    from ice_cloud.jobs import JobStore
    from ice_cloud.registry import BrainRegistry
    from ice_cloud.worker import CloudWorker

    monkeypatch.setattr(sculta_bridge, "find_sculta_runner", lambda: ["sculta"])

    class _FakeProc:
        returncode = 0
        stdout = "ok"
        stderr = ""

    def _fake_run(cmd, **kwargs):
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_bytes(b"glTF-binary-mock")
        return _FakeProc()

    monkeypatch.setattr(sculta_bridge.subprocess, "run", _fake_run)

    worker = CloudWorker(JobStore(db_path=tmp_path / "sculta.db"), BrainRegistry())
    out = worker._handle_blender_execute(
        {
            "sculta_pipe": "box(10, 10, 4) | bevel(0.5)",
            "out_dir": str(tmp_path / "out"),
            "asset_name": "gear_housing",
        }
    )
    assert out["mode"] == "sculta_glb"
    assert out["glb_path"].endswith("gear_housing.glb")
    assert "bpy.ops.wm.gltf_import" in out["blender_import_code"]
    ast.parse(out["blender_import_code"])


def test_complex_animation_bypasses_turntable_template():
    from ice.blender_animation import detect_animation_type

    prompt = "Create a 3D Blender turntable camera animation orbiting a glowing sci-fi energy core with metallic rings and pulsing cyan lights over 120 frames"
    assert detect_animation_type(prompt) == "generic"
    assert detect_animation_type("turntable") == "turntable"
