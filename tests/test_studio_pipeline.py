"""End-to-end tests for ICE 3D VFX Studio pipeline (Phases 1-5)."""

from __future__ import annotations

import json
from pathlib import Path

from ice.godot_export import export_godot_project
from ice.studio_router import (
    AssetManifest,
    AssetRef,
    compute_cache_key,
    resolve_cached_asset,
    route_3d_request,
)
from ice.threejs_studio import write_studio_bundle
from ice_cloud import sculta_bridge


def test_studio_router_separates_tools_with_zero_tokens():
    r_mond = route_3d_request(
        "Create a Mondstadt city with a giant winged statue and 52 houses at sunset"
    )
    assert r_mond.primary_tool == "threejs"
    assert "mesh3d_colab" in r_mond.helper_tools
    assert r_mond.blueprint.houses == 52
    assert r_mond.blueprint.central_statue is True
    assert r_mond.blueprint.lighting == "sunset"

    r_cad = route_3d_request("Make a watertight CAD gear bracket for STL export")
    assert r_cad.primary_tool == "sculta"

    r_game = route_3d_request("Build a playable Godot game level with hero character anime rig")
    assert r_game.primary_tool == "godot"
    assert "vroid_mixamo" in r_game.helper_tools

    r_bl = route_3d_request("Render this scene in Blender with Cycles")
    assert r_bl.primary_tool == "blender"


def test_asset_bus_sha256_cache_and_sculta_reuse(monkeypatch, tmp_path):
    calls = {"n": 0}
    monkeypatch.setattr(sculta_bridge, "find_sculta_runner", lambda: ["sculta"])

    class _FakeProc:
        returncode = 0
        stdout = "ok"
        stderr = ""

    def _fake_run(cmd, **kwargs):
        calls["n"] += 1
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_bytes(b"glTF-cached")
        return _FakeProc()

    monkeypatch.setattr(sculta_bridge.subprocess, "run", _fake_run)

    pipe = "box(10, 10, 4) | bevel(0.5)"
    r1 = sculta_bridge.run_sculta_pipe_cached(pipe, tmp_path)
    assert r1["ok"] is True
    assert r1["cached"] is False
    assert calls["n"] == 1

    # Second identical call hits SHA-256 cache (0 subprocess calls)
    r2 = sculta_bridge.run_sculta_pipe_cached(pipe, tmp_path)
    assert r2["ok"] is True
    assert r2["cached"] is True
    assert calls["n"] == 1

    # Generic Asset Bus resolver finds it too
    assert resolve_cached_asset("sculta", pipe, asset_dir=tmp_path) is not None
    assert compute_cache_key("sculta", pipe) == r1["cache_key"]


def test_threejs_studio_and_godot_export_share_manifest(tmp_path):
    route = route_3d_request("Create a Mondstadt kingdom with 52 houses and giant statue")
    manifest = AssetManifest(
        scene_id="mondstadt_plaza_v1",
        blueprint=route.blueprint,
        assets=[
            AssetRef(
                id="central_statue",
                source="mesh3d_colab",
                path="assets/winged_statue.glb",
                pos=[0.0, 1.2, 0.0],
                scale=12.0,
            ),
            AssetRef(
                id="plaza_arch",
                source="sculta",
                path="assets/plaza_arch.glb",
                pos=[0.0, 0.0, 22.0],
                scale=1.5,
            ),
        ],
    )

    # Three.js WebGL studio bundle
    web_out = write_studio_bundle(manifest, tmp_path / "web")
    html = web_out["html"].read_text(encoding="utf-8")
    assert "GLTFLoader" in html
    assert "winged_statue.glb" in html
    assert "plaza_arch.glb" in html
    assert json.loads(web_out["manifest"].read_text(encoding="utf-8"))["scene_id"] == "mondstadt_plaza_v1"

    # Godot 4 playable project scaffold
    gd_out = export_godot_project(manifest, tmp_path / "godot")
    assert gd_out["project"].exists()
    tscn = gd_out["scene"].read_text(encoding="utf-8")
    assert 'res://assets/winged_statue.glb' in tscn
    assert 'res://assets/plaza_arch.glb' in tscn
    assert 'use_collision = true' in tscn


def test_image_to_3d_colab_notebook_is_valid_json():
    for fname in ("ICE_ImageTo3D_Colab.ipynb", "ICE_Hunyuan3D_Colab.ipynb"):
        nb_path = Path(__file__).resolve().parents[1] / fname
        assert nb_path.exists(), fname
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 4


def test_agent_try_studio_pipeline_routing_and_toggle(monkeypatch, tmp_path):
    from ice.agent import Agent

    fake_agent = Agent.__new__(Agent)
    events = []

    class _FakeUI:
        def emit(self, kind, payload):
            events.append((kind, payload))

    fake_agent._ui = _FakeUI()
    monkeypatch.setenv("ICE_STUDIO_OUT_DIR", str(tmp_path))

    # Toggle off -> bypasses Studio pipeline
    monkeypatch.setenv("ICE_STUDIO_PIPELINE_ENABLED", "0")
    assert fake_agent._try_studio_pipeline("Create a 3D Mondstadt kingdom with 52 houses") is False

    # Toggle on -> Three.js bundle created, explicit Blender prompt passes through
    monkeypatch.setenv("ICE_STUDIO_PIPELINE_ENABLED", "1")
    assert fake_agent._try_studio_pipeline("Create a 3D scene in Blender with Cycles") is False
    assert fake_agent._try_studio_pipeline("Create a 3D Mondstadt kingdom with 52 houses") is True
    assert (tmp_path / "mondstadt_kingdom" / "index.html").exists()
    assert fake_agent._try_studio_pipeline("Build a playable Godot game level") is True
    assert (tmp_path / "mondstadt_kingdom" / "godot" / "project.godot").exists()
    assert any("Three.js" in str(v) for k, v in events if k == "chat")


def test_human_anatomy_canon_proportions_and_instanced_threejs(tmp_path):
    from ice.anatomy_canon import compute_human_proportions

    for style in ("realistic", "heroic", "anime"):
        p = compute_human_proportions(height_m=1.75, style=style)
        assert abs(p.joints["head_top"][1] - 1.75) < 0.005
        assert p.joints["shoulder_l"][0] == -p.joints["shoulder_r"][0]
        assert p.joints["hip_l"][0] == -p.joints["hip_r"][0]
        assert p.shoulder_width > p.hip_width

    route = route_3d_request("Create a Mondstadt kingdom with 52 houses")
    web = write_studio_bundle(AssetManifest(scene_id="inst_test", blueprint=route.blueprint), tmp_path)
    html = web["html"].read_text(encoding="utf-8")
    assert "THREE.InstancedMesh" in html
    assert "shadow.mapSize.set(1024, 1024)" in html
    assert "CurvedWingedStatue" in html
    assert "LatheGeometry" in html
    assert "ExtrudeGeometry" in html
    assert "UnrealBloomPass" in html
    assert "AnimationMixer" in html


def test_meta_prompt_embeds_exact_anatomy_and_pbr_specs():
    from ice.meta_prompts import build_meta_prompt

    mp = build_meta_prompt("Winged Mondstadt guardian statue holding cyan orb", style="heroic", height_m=12.0)
    assert "HEROIC — 8.0 HEADS" in mp
    assert "TOTAL HEIGHT 12.00m" in mp
    assert "shoulder_width=" in mp
    assert "Gilded bronze/gold statue" in mp
    assert "ACES Filmic" in mp
