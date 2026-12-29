"""
tests/test_blender_animation_and_game.py
────────────────────────────────────────
Comprehensive tests for:
1. Blender 3D Animation generation, version compatibility (3.x/4.x/5.x),
   AST + deprecation safety sanitizer, AI codegen, and real Blender smoke render.
2. Small Game Builder (`ice.experts.game_builder`): HTML5 Canvas, 3D Runner,
   Python/Pygame+Tkinter, Blender 3D game, custom AI codegen, and JS/AST validation.
"""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import patch

import pytest

from ice.blender_ai_codegen import (
    _find_blender,
    generate_blender_animation_ai,
    sanitize_blender_code,
    validate_blender_ast,
)
from ice.blender_animation import (
    build_blender_animation_script,
    detect_animation_type,
    generate_blender_animation,
    open_blender_viewport,
    sanitize_animation_code,
)
from ice.blender_generator import (
    build_blender_script,
    build_pro_blender_script,
    detect_animation_intent,
)
from ice.experts.blender import BLENDER_EXPERT_PROMPT
from ice.experts.game_builder import (
    _HTML_TEMPLATES,
    build_game,
    detect_game_intent,
    detect_game_type,
    generate_game_code_ai,
    validate_html_game,
    validate_python_game,
)


# ---------------------------------------------------------------------------
# 1. Blender Animation Templates & Intent Detection
# ---------------------------------------------------------------------------


def test_detect_animation_type_and_intent():
    assert detect_animation_intent("animate a bouncing ball in blender") is True
    assert detect_animation_intent("create a camera orbit animation") is True
    assert detect_animation_intent("make a product turntable in blender") is True
    assert detect_animation_intent("create a 3D coffee cup in blender") is False
    assert detect_animation_intent("make a full gaming world") is False

    assert detect_animation_type("bouncing rubber ball") == "bouncing_ball"
    assert detect_animation_type("orbit camera around crystal") == "camera_orbit"
    assert detect_animation_type("turntable product render") == "turntable"
    # Digits trigger complex custom AI routing -> "generic"
    assert detect_animation_type("360 turntable product render") == "generic"
    assert detect_animation_type("spaceship flying through space") == "spaceship_flight"
    assert detect_animation_type("brand logo reveal animation") == "logo_reveal"
    assert detect_animation_type("character walk cycle animation") == "walk_cycle"
    assert detect_animation_type("rigid body falling cubes physics") == "physics_stack"
    assert detect_animation_type("cloth simulation silk drape") == "cloth_sim"
    assert detect_animation_type("particle fountain sparks") == "particle_burst"
    assert detect_animation_type("floating abstract orb motion") == "generic"


@pytest.mark.parametrize(
    "prompt,expected_symbol",
    [
        ("bouncing ball animation", "BouncingBall"),
        ("camera orbit shot", "CamOrbit"),
        ("turntable render", "TurntableObject"),
        ("spaceship flight animation", "SpaceshipHull"),
        ("logo reveal animation", "LogoObject"),
        ("character walk cycle", "CharacterPelvis"),
        ("rigid body physics stack", "PhysicsCube_"),
        ("cloth drape simulation", "SilkCloth"),
        ("particle fountain sparks", "FountainParticles"),
        ("abstract orb keyframe animation", "AnimatedObject"),
    ],
)
def test_animation_templates_valid_python_and_key_symbols(prompt, expected_symbol):
    repo_root = Path(__file__).resolve().parents[1]
    script = build_blender_animation_script(
        prompt,
        output_blend=(repo_root / "outputs" / "blender" / "test.blend").as_posix(),
        render=False,
        use_ai=False,
    )
    assert expected_symbol in script
    assert "_select_render_engine" in script
    assert "_get_action_fcurves" in script
    assert "create_pbr_material" in script
    ast.parse(script)


def test_animation_options_dynamics_viewport_and_render_formats():
    repo_root = Path(__file__).resolve().parents[1]
    script_mp4 = build_blender_animation_script(
        "turntable",
        output_blend=(repo_root / "outputs" / "blender" / "t.blend").as_posix(),
        render=True,
        render_dir=(repo_root / "outputs" / "blender" / "renders").as_posix(),
        render_format="MP4",
        fps=30,
        end_frame=60,
        open_viewport=True,
        enable_rigidbody=True,
        enable_particles=True,
        enable_cloth=True,
        use_ai=False,
    )
    ast.parse(script_mp4)
    assert "scene.render.fps  = 30" in script_mp4
    assert "scene.frame_end   = 60" in script_mp4
    assert "DynPropCube_" in script_mp4
    assert "ParticleEmitter" in script_mp4
    assert "ClothAccent" in script_mp4
    assert "_ice_start_viewport_playback" in script_mp4
    assert "file_format = 'FFMPEG'" in script_mp4
    assert "media_type = 'VIDEO'" in script_mp4

    script_seq = build_blender_animation_script(
        "bouncing ball",
        render=True,
        render_format="PNG_SEQUENCE",
        use_ai=False,
    )
    ast.parse(script_seq)
    assert "animation=True" in script_seq
    assert "file_format = 'PNG'" in script_seq


def test_unified_blender_generator_routing_preserves_static_and_routes_animation():
    # Explicit offline template mode (`use_ai=False`) still works deterministically
    anim_script = build_pro_blender_script("bouncing ball animation", use_ai=False)
    assert "BouncingBall" in anim_script
    assert "keyframe_insert" in anim_script

    anim_unified = build_blender_animation_script("create a character walk cycle animation", use_ai=False)
    assert "CharacterPelvis" in anim_unified

    static_script = build_pro_blender_script("create a coffee cup in blender", use_ai=False)
    assert "CeramicMug" in static_script

    # Default full-AI mode (`use_ai=True`) MUST raise instead of silently returning fake spheres/sculptures
    with patch("ice.blender_animation.generate_blender_animation_ai", side_effect=RuntimeError("offline")):
        with pytest.raises(RuntimeError, match="offline"):
            build_pro_blender_script("bouncing ball animation", use_ai=True)
    with patch("ice.blender_ai_codegen.generate_blender_code_ai", side_effect=RuntimeError("offline")):
        with pytest.raises(RuntimeError, match="offline"):
            build_pro_blender_script("create a coffee cup in blender", use_ai=True)


def test_act_run_blender_script_never_uses_fallback_sculpture():
    act_src = (Path(__file__).resolve().parents[1] / "ice" / "act.py").read_text(encoding="utf-8")
    assert "_generate_fallback_sculpture" not in act_src
    assert "--python-exit-code" in act_src


def test_blender_expert_prompt_has_animation_shortcuts():
    assert "ANIMATION" in BLENDER_EXPERT_PROMPT.upper()
    assert "keyframe" in BLENDER_EXPERT_PROMPT.lower()
    assert "f12" in BLENDER_EXPERT_PROMPT.lower()


# ---------------------------------------------------------------------------
# 2. Strict Python AST + Blender 4.x/5.x Safety Sanitizer & AI Codegen
# ---------------------------------------------------------------------------


def test_sanitizer_patches_deprecated_blender_apis():
    legacy_code = """
import bpy
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE_NEXT'
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cone_add(diameter1=1.0, diameter2=0.2, depth=2.0, location=(0, 0, 1))
obj = bpy.context.view_level.objects.active
mat = bpy.data.materials.new("M")
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF")
bsdf.inputs["Specular"].default_value = 0.7
bsdf.inputs["Subsurface"].default_value = 0.2
bsdf.inputs["Transmission"].default_value = 0.5
bsdf.inputs["Clearcoat"].default_value = 0.4
bsdf.inputs["Emission"].default_value = (1, 0, 0, 1)
links = mat.node_tree.links
links.link(bsdf.outputs[0], mat.node_tree.nodes["Material Output"].inputs[0])
light = bpy.data.lights.new("L", 'POINT')
light.distance = 10
for fc in obj.animation_data.action.fcurves:
    pass
"""
    sanitized = sanitize_animation_code(legacy_code, allow_save=False, strict=True)
    ast.parse(sanitized)
    assert "radius1=" in sanitized and "diameter1=" not in sanitized
    assert "radius2=" in sanitized and "diameter2=" not in sanitized
    assert "view_layer" in sanitized and "view_level" not in sanitized
    assert "links.new(" in sanitized and "links.link(" not in sanitized
    assert "shadow_soft_size = 0.25" in sanitized
    assert "Specular IOR Level" in sanitized
    assert "Subsurface Weight" in sanitized
    assert "Transmission Weight" in sanitized
    assert "Coat Weight" in sanitized
    assert "Emission Color" in sanitized
    assert "_get_action_fcurves" in sanitized
    assert "read_factory_settings(" not in sanitized or "skipped read_factory_settings" in sanitized


def test_ast_safety_rejects_dangerous_imports_and_calls():
    bad_codes = [
        "import os\nos.system('calc.exe')",
        "import subprocess\nsubprocess.run(['cmd'])",
        "eval('1+1')",
        "open('C:/evil.txt', 'w').write('x')",
    ]
    for bad in bad_codes:
        safe, violations = validate_blender_ast(bad)
        assert safe is False
        assert len(violations) >= 1
        with pytest.raises(ValueError):
            sanitize_blender_code(bad, strict=True)


def test_generate_blender_animation_ai_sanitizes_and_validates():
    fake_ai_code = """```python
import bpy
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(0, 0, 1))
s = bpy.context.active_object
mat = create_pbr_material("BallMat", (0.9, 0.2, 0.2, 1.0))
assign_material(s, mat)
for fr in (1, 24, 48):
    scene.frame_set(fr)
    s.location.z = 1.0 + (fr % 24) * 0.1
    s.keyframe_insert(data_path="location", frame=fr)
set_interpolation(s, "location", "BEZIER")
```"""
    with patch("ice.blender_ai_codegen._fetch_code_from_ai", return_value=fake_ai_code), \
         patch("ice.blender_ai_codegen._validate_blender_code", return_value=(True, "")):
        code = generate_blender_animation_ai("floating red sphere", fps=24, end_frame=48)
        assert "primitive_uv_sphere_add" in code
        assert "```" not in code
        ast.parse(code)


def test_open_blender_viewport_non_blocking(tmp_path):
    blend_file = tmp_path / "scene.blend"
    blend_file.write_bytes(b"BLENDER")
    with patch("ice.blender_animation._find_blender", return_value="C:/Blender/blender.exe"), \
         patch("ice.blender_animation.subprocess.Popen") as mock_popen:
        mock_popen.return_value.pid = 4242
        res = open_blender_viewport(str(blend_file), play_animation=True)
        assert res["success"] is True
        assert res["pid"] == 4242
        assert mock_popen.called


# ---------------------------------------------------------------------------
# 3. Real Headless Blender Smoke Render Verification (runs if Blender is installed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(_find_blender() is None, reason="Blender CLI not installed on host")
def test_real_blender_headless_smoke_animation_and_png_render(tmp_path):
    res = generate_blender_animation(
        "bouncing ball animation",
        output_dir=str(tmp_path),
        open_viewport=False,
        render=True,
        render_format="PNG",
        fps=24,
        end_frame=24,
        use_ai=False,
    )
    assert res["success"] is True, res["message"]
    assert Path(res["blend_path"]).exists()
    assert Path(res["blend_path"]).stat().st_size > 10_000
    assert Path(res["render_path"]).exists()
    assert Path(res["render_path"]).stat().st_size > 1_000


# ---------------------------------------------------------------------------
# 4. Small Game Builder (`ice.experts.game_builder`)
# ---------------------------------------------------------------------------


def test_game_intent_and_type_detection():
    assert detect_game_intent("make a small space shooter game") is True
    assert detect_game_intent("build a snake game") is True
    assert detect_game_intent("create a 3d runner coin collector game") is True
    assert detect_game_intent("make a full gaming world in blender") is False
    assert detect_game_intent("make a gaming world") is False

    assert detect_game_type("make a space shooter game") == "space_shooter"
    assert detect_game_type("create a snake game") == "snake"
    assert detect_game_type("build a brick breaker breakout game") == "breakout"
    assert detect_game_type("make a pong game") == "pong"
    assert detect_game_type("create a coin platformer game") == "platformer"
    assert detect_game_type("make a car racing game") == "racing"
    assert detect_game_type("build a 15 sliding puzzle game") == "puzzle"
    assert detect_game_type("make a memory match card game") == "memory_match"
    assert detect_game_type("create a 3d runner coin collector") == "runner_3d"
    assert detect_game_type("write a python pygame snake game") == "pygame_snake"
    assert detect_game_type("make a 3d game in blender") == "blender_3d_game"
    assert detect_game_type("make a small game") == "space_shooter"
    assert detect_game_type("make a flappy dragon obstacle game") == "custom"


@pytest.mark.parametrize("genre", list(_HTML_TEMPLATES.keys()))
def test_all_html_game_templates_are_valid_offline_and_playable(genre, tmp_path):
    html = _HTML_TEMPLATES[genre](genre)
    ok, err = validate_html_game(html)
    assert ok is True, f"{genre} failed validation: {err}"
    assert "AudioContext" in html
    assert "<canvas" in html
    assert "http://" not in html.lower() and "https://" not in html.lower()

    res = build_game(f"make a {genre.replace('_', ' ')} game", output_dir=str(tmp_path), open_browser=False, prefer_ai=False)
    assert res["success"] is True
    assert Path(res["game_path"]).exists()
    assert Path(res["game_path"]).suffix == ".html"


def test_python_game_generation_validates_with_tkinter_fallback(tmp_path):
    res = build_game("make a python pygame snake game", output_dir=str(tmp_path), open_browser=False)
    assert res["success"] is True
    assert res["game_type"] == "pygame_snake"
    py_path = Path(res["game_path"])
    assert py_path.exists() and py_path.suffix == ".py"
    code = py_path.read_text(encoding="utf-8")
    ok, err = validate_python_game(code)
    assert ok is True, err
    assert "run_pygame" in code and "run_tkinter" in code


def test_blender_3d_game_generation(tmp_path):
    with patch("ice.blender_ai_codegen.generate_blender_code_ai", side_effect=RuntimeError("offline")):
        res = build_game("create an interactive 3d game in blender", output_dir=str(tmp_path), open_browser=False, prefer_ai=False)
    assert res["success"] is True
    assert res["game_type"] == "blender_3d_game"
    assert Path(res["game_path"]).exists()
    assert "import bpy" in res["script_code"]
    assert "create_pbr_material" in res["script_code"]
    ast.parse(res["script_code"])


def test_custom_ai_game_generation_and_safe_fallback(tmp_path):
    valid_html = """<!DOCTYPE html>
<html><body><canvas id="g" width="400" height="400"></canvas>
<script>
const c = document.getElementById('g');
document.addEventListener('keydown', () => {});
</script></body></html>"""

    with patch("ice.blender_ai_codegen._fetch_code_from_ai", return_value=valid_html):
        out = generate_game_code_ai("make a flappy bird clone")
        assert "<canvas" in out
        res = build_game("make a flappy bird clone", output_dir=str(tmp_path), open_browser=False, prefer_ai=True)
        assert res["success"] is True
        assert res["game_type"] == "custom"

    # Bad JS / CDN script from AI falls back cleanly to validated space_shooter template
    bad_html = "<html><body><script src='https://cdn.example.com/lib.js'></script><script>let x = ;</script></body></html>"
    with patch("ice.blender_ai_codegen._fetch_code_from_ai", return_value=bad_html):
        res_fb = build_game("make a flappy dragon game", output_dir=str(tmp_path), open_browser=False, prefer_ai=True)
        assert res_fb["success"] is True
        assert res_fb["game_type"] == "space_shooter"
        assert Path(res_fb["game_path"]).exists()


def test_validate_html_game_rejects_broken_js_and_cdn():
    ok_cdn, _ = validate_html_game(
        "<!DOCTYPE html><html><body><canvas></canvas><script src='https://cdn.jsdelivr.net/a.js'></script><script>console.log(1)</script></body></html>"
    )
    assert ok_cdn is False

    # Broken JS caught when Node is available
    import shutil
    if shutil.which("node"):
        ok_js, err = validate_html_game(
            "<!DOCTYPE html><html><body><canvas></canvas><script>let x = {a=1};</script></body></html>"
        )
        assert ok_js is False
        assert "JS syntax error" in err


def test_build_game_auto_opens_browser(tmp_path):
    with patch("ice.experts.game_builder.os.path.exists", return_value=False), \
         patch("ice.experts.game_builder.webbrowser.open") as mock_open:
        res = build_game("make a pong game", output_dir=str(tmp_path), open_browser=True, prefer_ai=False)
        assert res["success"] is True
        assert mock_open.called


def test_ai_first_game_and_blender_inject_github_skills(tmp_path):
    from ice.skills_loader import SkillRegistry

    reg = SkillRegistry()
    catalog = reg.compact_catalog()
    assert "ai-game-builder" in catalog
    assert "blender-3d-studio" in catalog
    assert "threejs-3d-modeling" in catalog

    valid_html = """<!DOCTYPE html>
<html><body><canvas id="g" width="640" height="480"></canvas>
<script>
const c = document.getElementById('g');
const ctx = c.getContext('2d');
function loop() { requestAnimationFrame(loop); }
</script></body></html>"""

    # Known genre "space_shooter" MUST invoke AI first with ai-game-builder SKILL.md injected
    with patch("ice.blender_ai_codegen._fetch_code_from_ai", return_value=valid_html) as mock_ai:
        res = build_game("make a small space shooter game", output_dir=str(tmp_path), open_browser=False, prefer_ai=True)
    assert res["success"] is True
    assert res["generated_by"] == "ai"
    assert "ai-game-builder" in mock_ai.call_args[0][0]

    # Known 3D model "coffee cup" MUST invoke AI first with blender-3d-studio SKILL.md injected
    fake_bpy = "import bpy\nimport bmesh\n" + ("# procedural detail\n" * 10)
    with patch("ice.blender_ai_codegen._fetch_code_from_ai", return_value=fake_bpy) as mock_b, \
         patch("ice.blender_ai_codegen._validate_blender_code", return_value=(True, "")):
        script = build_pro_blender_script("create a coffee cup in blender", use_ai=True)
    assert "procedural detail" in script
    assert "blender-3d-studio" in mock_b.call_args[0][0]

    # Complex look-dev prompt MUST inject BOTH blender-3d-studio AND blender-lookdev-fx
    fx_prompt = "realistic ocean with water refraction, volumetric fog, emissive bloom, subsurface scattering and color grading"
    with patch("ice.blender_ai_codegen._fetch_code_from_ai", return_value=fake_bpy) as mock_fx, \
         patch("ice.blender_ai_codegen._validate_blender_code", return_value=(True, "")):
        build_pro_blender_script(fx_prompt, use_ai=True)
    injected_fx = mock_fx.call_args[0][0]
    assert "blender-3d-studio" in injected_fx
    assert "blender-lookdev-fx" in injected_fx
    assert "CompositorNodeGlare" in injected_fx
    assert "AgX" in injected_fx

    # Ensure unrelated skill queries route strictly to the right skill
    assert reg.match("make a small space shooter game", top_k=1)[0].name == "ai-game-builder"
    assert reg.match("build a threejs instanced forest scene", top_k=1)[0].name == "threejs-3d-modeling"
