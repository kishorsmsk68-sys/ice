"""
tests/test_pro_blender_and_whatsapp.py
──────────────────────────────────────
Tests for pro-quality Blender 3D generation and hardened WhatsApp Desktop automation.
"""

from unittest.mock import patch

import pytest
from ice.blender_generator import detect_model_type, build_pro_blender_script
from ice.reason import decide
from ice.whatsapp_desktop import _normalize_contact_name, _name_variants


def test_blender_model_type_detection():
    assert detect_model_type("create a coffee cup in blender") == "coffee_cup"
    assert detect_model_type("make a 3d mug with tea") == "coffee_cup"
    assert detect_model_type("model a wine glass") == "wine_glass"
    assert detect_model_type("create a strawberry donut with sprinkles") == "donut"
    assert detect_model_type("make a wooden dining table and chairs") == "ai_custom"
    assert detect_model_type("generate a knight sword and shield") == "weapon"
    assert detect_model_type("build a low-poly tree and island diorama") == "ai_custom"
    assert detect_model_type("create an elegant jade vase") == "vase"
    assert detect_model_type("render luminous purple crystal clusters") == "crystal"
    assert detect_model_type("create a realistic skyscraper building") == "building"
    assert detect_model_type("make a full gaming world in blender") == "ai_custom"
    assert detect_model_type("create a fantasy RPG game world") == "gaming_world"
    assert detect_model_type("create a futuristic concept") == "fallback"


def test_blender_building_and_gaming_world_scripts():
    bld_script = build_pro_blender_script("build a realistic skyscraper building", use_ai=False)
    assert "BuildingLobby" in bld_script
    assert "TowerCore" in bld_script
    assert "RoofParapet" in bld_script
    assert "RoofAntennaSpire" in bld_script
    assert "ArchitecturalCamera" in bld_script
    assert "ShaderNodeBump" in bld_script

    gw_script = build_pro_blender_script("make a full gaming world", use_ai=False)
    assert "WorldTerrain" in gw_script
    assert "RiverSurface" in gw_script
    assert "StoneArchBridge" in gw_script
    assert "FortressKeep" in gw_script
    assert "CampfireFlame" in gw_script
    assert "GoldenHourSun" in gw_script


def test_reason_routes_gaming_world():
    from PIL import Image
    blank = Image.new("RGB", (640, 480), color=(0, 0, 0))
    fake_ai = "import bpy\n# AI gaming world\nbpy.ops.mesh.primitive_plane_add(size=50)"
    with patch("ice.blender_ai_codegen.generate_blender_code_ai", return_value=fake_ai):
        action = decide(blank, "make a full gaming world")
    assert action["action"] == "run_blender_script"
    assert "AI gaming world" in action["params"]["script_code"]


def test_blender_script_generation_contains_pro_features():
    script = build_pro_blender_script("create a coffee cup in blender", use_ai=False)
    # Must contain studio lighting, portrait camera, and PBR materials
    assert "KeyLight" in script
    assert "FillLight" in script
    assert "RimLight" in script
    assert "StudioCamera" in script
    assert "create_pbr_material" in script
    assert "bmesh" in script
    assert "CeramicMug" in script


def test_reason_routes_blender_command():
    from PIL import Image
    blank = Image.new("RGB", (640, 480), color=(0, 0, 0))
    fake_ai = "import bpy\n# AI coffee cup\nbpy.ops.mesh.primitive_cylinder_add(radius=0.3, depth=0.6)"
    with patch("ice.blender_ai_codegen.generate_blender_code_ai", return_value=fake_ai):
        action = decide(blank, "create a coffee cup in blender")
    assert action["action"] == "run_blender_script"
    assert "script_code" in action["params"]
    assert "AI coffee cup" in action["params"]["script_code"]


def test_whatsapp_contact_normalization():
    assert _normalize_contact_name("send a message to John Doe in whatsapp") == "John Doe"
    assert _normalize_contact_name("whatsapp to Alice via whatsapp") == "Alice"
    assert _normalize_contact_name("Mom") == "Mom"
    assert _normalize_contact_name("+1 234 567 8900") == "+12345678900"


def test_whatsapp_name_variants():
    variants = _name_variants("John Doe")
    assert "John Doe" in variants
    assert "Doe John" in variants
    assert "John" in variants


def test_ai_brain_novel_object_fallback():
    """Offline fallback returns valid Blender script when use_ai=False."""
    script = build_pro_blender_script("create a futuristic spaceship with engine pods", use_ai=False)
    assert "bpy" in script
    assert len(script) > 500
    assert "create_pbr_material" in script or "PBR" in script or "materials" in script.lower()


def test_ai_brain_robot_arm():
    """Offline fallback: robotic arm when use_ai=False."""
    script = build_pro_blender_script("model a prosthetic robotic arm with joints", use_ai=False)
    assert "bpy" in script
    assert len(script) > 500


def test_ai_brain_submarine():
    """Offline fallback: submarine when use_ai=False."""
    script = build_pro_blender_script("build an underwater submarine vessel", use_ai=False)
    assert "bpy" in script
    assert len(script) > 500
