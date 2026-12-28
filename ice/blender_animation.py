"""
ice/blender_animation.py
─────────────────────────
Full 3D Animation Generation for ICE's Blender integration.

Supports Blender 3.x, 4.x, and 5.x (verified against Blender 5.3.0):
- Keyframed object motion / rotation / scale animations
- Version-safe FCurve interpolation (Blender 3.x/4.x action.fcurves AND
  Blender 5.x Slotted Actions strip.channelbag().fcurves)
- Smooth BEZIER / LINEAR interpolation
- Camera orbit / turntable / tracking animations
- Rigid-body, cloth, and particle dynamics templates + optional dynamics flags
- Studio 3-point lighting & backdrop
- Saves .blend, optionally renders preview frame (PNG), PNG sequence, or MP4 video
- Interactive viewport mode (`open_viewport=True` / `open_blender_viewport()`)
  which opens Blender GUI with MATERIAL viewport shading and auto-plays animation
- Smart templates + LLM AI codegen (`generate_blender_animation_ai`) with strict
  Python AST + Blender 4.x/5.x safety sanitizer (`sanitize_animation_code`)

Public API
──────────
detect_animation_type(instruction: str) -> str
sanitize_animation_code(code: str, *, allow_save: bool = True, strict: bool = False) -> str
build_blender_animation_script(instruction: str, **kwargs) -> str
generate_blender_animation(instruction: str, ...) -> dict
generate_blender_animation_ai(description: str, fps: int = 24, end_frame: int = 96, context_code: str = "") -> str
open_blender_viewport(target_path: str, play_animation: bool = True) -> dict
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from loguru import logger

from ice.blender_ai_codegen import (
    _find_blender,
    generate_blender_animation_ai,
    sanitize_blender_code,
    validate_blender_ast,
)


def sanitize_animation_code(
    code: str,
    *,
    allow_save: bool = True,
    strict: bool = False,
) -> str:
    """
    Apply strict Python AST safety check + Blender 3.x/4.x/5.x deprecation sanitizer.
    """
    return sanitize_blender_code(code, allow_save=allow_save, strict=strict)


# ---------------------------------------------------------------------------
# Animation script building blocks (Blender 3.x / 4.x / 5.x compatible)
# ---------------------------------------------------------------------------

def _animation_preamble(
    fps: int = 24,
    end_frame: int = 120,
    engine: str = "AUTO",
    samples: int = 16,
    resolution: tuple[int, int] = (1280, 720),
) -> str:
    """Scene setup, FPS, frame range, version-safe render engine, and helpers."""
    res_x, res_y = resolution
    return f"""
import bpy
import bmesh
import math
import random

# ── Scene Reset ────────────────────────────────────────────────────────────
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
for mesh in list(bpy.data.meshes): bpy.data.meshes.remove(mesh)
for mat  in list(bpy.data.materials): bpy.data.materials.remove(mat)

scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end   = {end_frame}
scene.render.fps  = {fps}
scene.render.resolution_x = {res_x}
scene.render.resolution_y = {res_y}

def _select_render_engine(target_scene, preferred={engine!r}):
    avail = {{e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items}}
    if preferred and preferred != 'AUTO' and preferred in avail:
        target_scene.render.engine = preferred
        return preferred
    for cand in ('BLENDER_EEVEE_NEXT', 'BLENDER_EEVEE', 'CYCLES', 'BLENDER_WORKBENCH'):
        if cand in avail:
            target_scene.render.engine = cand
            return cand
    return target_scene.render.engine

_active_engine = _select_render_engine(scene)
if hasattr(scene, 'eevee'):
    if hasattr(scene.eevee, 'taa_render_samples'):
        scene.eevee.taa_render_samples = {samples}
    if hasattr(scene.eevee, 'taa_samples'):
        scene.eevee.taa_samples = {samples}

# ── PBR Material Helper ────────────────────────────────────────────────────
def create_pbr_material(name, base_color, roughness=0.3, metallic=0.0,
                        specular=0.5, coat=0.0, coat_roughness=0.05,
                        subsurface=0.0, transmission=0.0, ior=1.45,
                        emission=None, emission_strength=1.0,
                        bump_scale=0.0, bump_strength=0.1,
                        emission_color=None, alpha=1.0, **_extra):
    if emission is None and emission_color is not None:
        emission = emission_color
    if isinstance(emission, (int, float)):
        emission_strength = float(emission)
        emission = None
    if "coat_weight" in _extra: coat = _extra["coat_weight"]
    elif "clearcoat" in _extra: coat = _extra["clearcoat"]
    if "subsurface_weight" in _extra: subsurface = _extra["subsurface_weight"]
    if "transmission_weight" in _extra: transmission = _extra["transmission_weight"]
    if "specular_ior_level" in _extra: specular = _extra["specular_ior_level"]
    mat = bpy.data.materials.new(name=name)
    if getattr(bpy.app, "version", (4, 0, 0)) < (5, 0, 0) and hasattr(mat, "use_nodes") and not mat.use_nodes:
        mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    if not bsdf: return mat
    def _set(aliases, val):
        if isinstance(aliases, str): aliases = [aliases]
        for a in aliases:
            if a in bsdf.inputs:
                cur = bsdf.inputs[a].default_value
                if isinstance(val, (tuple, list)) and hasattr(cur, "__len__"):
                    if len(cur) == 4 and len(val) == 3:
                        val = (val[0], val[1], val[2], 1.0)
                    elif len(cur) == 3 and len(val) == 4:
                        val = (val[0], val[1], val[2])
                bsdf.inputs[a].default_value = val
                return True
        return False
    _set("Base Color", base_color)
    _set("Roughness", roughness)
    _set("Metallic", metallic)
    _set("Alpha", alpha)
    _set(["Specular IOR Level", "Specular"], specular)
    _set(["Subsurface Weight", "Subsurface"], subsurface)
    _set("Coat Weight", coat)
    _set("Coat Roughness", coat_roughness)
    _set(["Transmission Weight", "Transmission"], transmission)
    _set("IOR", ior)
    if emission:
        _set(["Emission Color", "Emission"], emission)
        _set("Emission Strength", emission_strength)
    if bump_scale > 0.0:
        tex = nodes.new(type='ShaderNodeTexNoise')
        tex.inputs['Scale'].default_value = bump_scale
        bmp = nodes.new(type='ShaderNodeBump')
        bmp.inputs['Strength'].default_value = bump_strength
        links.new(tex.outputs['Fac'], bmp.inputs['Height'])
        links.new(bmp.outputs['Normal'], bsdf.inputs['Normal'])
    return mat

def assign_material(obj, mat):
    if obj.data.materials: obj.data.materials[0] = mat
    else: obj.data.materials.append(mat)

def _get_action_fcurves(anim_data):
    \"\"\"Return FCurves across Blender 3.x/4.x (action.fcurves) and 5.x (Slotted Actions).\"\"\"
    if not anim_data or not getattr(anim_data, "action", None):
        return []
    act = anim_data.action
    if hasattr(act, "fcurves"):
        return list(act.fcurves)
    curves = []
    slot = getattr(anim_data, "action_slot", None)
    for layer in getattr(act, "layers", []):
        for strip in getattr(layer, "strips", []):
            if slot is not None and hasattr(strip, "channelbag"):
                cb = strip.channelbag(slot)
                if cb and hasattr(cb, "fcurves"):
                    curves.extend(cb.fcurves)
            for cb in getattr(strip, "channelbags", []):
                if hasattr(cb, "fcurves"):
                    curves.extend(cb.fcurves)
    return curves

def insert_kf(obj, frame, data_path="location"):
    scene.frame_set(frame)
    obj.keyframe_insert(data_path=data_path, frame=frame)

def set_interpolation(obj, data_path="location", interp='BEZIER'):
    for fc in _get_action_fcurves(getattr(obj, "animation_data", None)):
        if not data_path or data_path in fc.data_path:
            for kp in fc.keyframe_points:
                kp.interpolation = interp
"""


def _studio_lights_and_camera(
    cam_target_z: float = 1.0,
    cam_dist: float = 5.0,
    cam_lens: float = 50.0,
    track: bool = True,
) -> str:
    return f"""
# ── Studio Lighting ────────────────────────────────────────────────────────
target_empty = bpy.data.objects.new("AnimTarget", None)
target_empty.location = (0.0, 0.0, {cam_target_z})
bpy.context.scene.collection.objects.link(target_empty)

key_data = bpy.data.lights.new("KeyLight", 'AREA')
key_data.energy = 600.0; key_data.size = 2.5; key_data.color = (1.0, 0.97, 0.92)
key_obj = bpy.data.objects.new("KeyLight", key_data)
key_obj.location = (3.5, -3.5, 4.0)
bpy.context.scene.collection.objects.link(key_obj)
{'tc=key_obj.constraints.new("TRACK_TO"); tc.target=target_empty; tc.track_axis="TRACK_NEGATIVE_Z"; tc.up_axis="UP_Y"' if track else ''}

fill_data = bpy.data.lights.new("FillLight", 'AREA')
fill_data.energy = 230.0; fill_data.size = 3.5; fill_data.color = (0.88, 0.94, 1.0)
fill_obj = bpy.data.objects.new("FillLight", fill_data)
fill_obj.location = (-3.8, -2.5, 2.5)
bpy.context.scene.collection.objects.link(fill_obj)
{'tc2=fill_obj.constraints.new("TRACK_TO"); tc2.target=target_empty; tc2.track_axis="TRACK_NEGATIVE_Z"; tc2.up_axis="UP_Y"' if track else ''}

rim_data = bpy.data.lights.new("RimLight", 'AREA')
rim_data.energy = 450.0; rim_data.size = 1.8; rim_data.color = (1.0, 1.0, 1.0)
rim_obj = bpy.data.objects.new("RimLight", rim_data)
rim_obj.location = (0.0, 4.0, 3.5)
bpy.context.scene.collection.objects.link(rim_obj)
{'tc3=rim_obj.constraints.new("TRACK_TO"); tc3.target=target_empty; tc3.track_axis="TRACK_NEGATIVE_Z"; tc3.up_axis="UP_Y"' if track else ''}

# ── Camera ─────────────────────────────────────────────────────────────────
cam_data = bpy.data.cameras.new("AnimCamera")
cam_data.lens = {cam_lens}
cam_obj = bpy.data.objects.new("AnimCamera", cam_data)
cam_obj.location = ({cam_dist * 0.8}, {-cam_dist * 0.85}, {cam_dist * 0.65})
bpy.context.scene.collection.objects.link(cam_obj)
bpy.context.scene.camera = cam_obj
{'tc4=cam_obj.constraints.new("TRACK_TO"); tc4.target=target_empty; tc4.track_axis="TRACK_NEGATIVE_Z"; tc4.up_axis="UP_Y"' if track else ''}

# Ground plane
bpy.ops.mesh.primitive_plane_add(size=30.0, location=(0, 0, 0))
gnd = bpy.context.active_object; gnd.name = "Ground"
mat_gnd = create_pbr_material("GroundMat", (0.08, 0.08, 0.10, 1.0), roughness=0.75)
assign_material(gnd, mat_gnd)
"""


def _viewport_setup_code(auto_play: bool = False) -> str:
    code = """
# ── Viewport Material Preview Setup ───────────────────────────────────────
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == 'VIEW_3D':
            for space in area.spaces:
                if space.type == 'VIEW_3D':
                    space.shading.type = 'MATERIAL'
"""
    if auto_play:
        code += """
def _ice_start_viewport_playback():
    try:
        if not bpy.context.screen.is_animation_playing:
            bpy.ops.screen.animation_play()
    except Exception:
        pass
    return None

if not bpy.app.background and hasattr(bpy.app, "timers"):
    bpy.app.timers.register(_ice_start_viewport_playback, first_interval=0.5)
"""
    return code


def _optional_dynamics_code(
    enable_rigidbody: bool = False,
    enable_particles: bool = False,
    enable_cloth: bool = False,
) -> str:
    """Optional extra dynamics layers added to any animated scene on demand."""
    blocks: list[str] = []
    if enable_rigidbody:
        blocks.append("""
# ── Optional Rigid-Body Floor + Dynamic Props ─────────────────────────────
if gnd and not gnd.rigid_body:
    bpy.context.view_layer.objects.active = gnd
    bpy.ops.rigidbody.object_add()
    gnd.rigid_body.type = 'PASSIVE'
for _idx in range(3):
    bpy.ops.mesh.primitive_cube_add(size=0.35, location=(-1.4 + _idx * 0.4, 1.4, 2.5 + _idx * 0.6))
    _rc = bpy.context.active_object
    _rc.name = f"DynPropCube_{_idx}"
    bpy.ops.rigidbody.object_add()
    _rc.rigid_body.type = 'ACTIVE'
    _rc.rigid_body.restitution = 0.4
    assign_material(_rc, create_pbr_material(f"DynPropMat_{_idx}", (0.9, 0.5, 0.15, 1.0), roughness=0.3))
""")
    if enable_particles:
        blocks.append("""
# ── Optional Particle Spark Emitter ───────────────────────────────────────
bpy.ops.mesh.primitive_ico_sphere_add(radius=0.06, subdivisions=1, location=(0, 0, -20.0))
_p_inst = bpy.context.active_object; _p_inst.name = "ParticleSparkMesh"
assign_material(_p_inst, create_pbr_material("SparkGlowMat", (1.0, 0.7, 0.2, 1.0), emission=(1.0, 0.6, 0.15, 1.0), emission_strength=6.0))
bpy.ops.mesh.primitive_plane_add(size=1.8, location=(0, 0, 0.02))
_p_em = bpy.context.active_object; _p_em.name = "ParticleEmitter"
_ps_mod = _p_em.modifiers.new("SparkParticles", 'PARTICLE_SYSTEM')
_ps = _ps_mod.particle_system.settings
_ps.count = 80
_ps.frame_start = 1
_ps.frame_end = scene.frame_end
_ps.lifetime = 36
_ps.normal_factor = 3.0
_ps.factor_random = 1.2
_ps.render_type = 'OBJECT'
_ps.instance_object = _p_inst
""")
    if enable_cloth:
        blocks.append("""
# ── Optional Cloth Banner Accent ──────────────────────────────────────────
bpy.ops.mesh.primitive_plane_add(size=2.2, location=(2.2, 0.8, 2.2))
_cl = bpy.context.active_object; _cl.name = "ClothAccent"
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.subdivide(number_cuts=8)
bpy.ops.object.mode_set(mode='OBJECT')
_cl.modifiers.new("ClothSim", 'CLOTH')
bpy.ops.object.shade_smooth()
assign_material(_cl, create_pbr_material("ClothAccentMat", (0.75, 0.15, 0.25, 1.0), roughness=0.6))
""")
    return "\n".join(blocks)


def _save_and_render_code(
    output_blend: str,
    render: bool,
    render_dir: str,
    render_format: str = "PNG",
    preview_frame: int = 1,
    bake_physics: bool = False,
) -> str:
    output_blend_escaped = output_blend.replace("\\", "/") if output_blend else ""
    render_dir_escaped = render_dir.replace("\\", "/")
    fmt = (render_format or "PNG").upper()

    parts: list[str] = []
    if bake_physics:
        parts.append("""
# ── Bake Physics Cache ─────────────────────────────────────────────────────
try:
    bpy.ops.ptcache.bake_all(bake=True)
except Exception as _bake_err:
    print("WARN physics bake:", _bake_err)
""")

    if output_blend_escaped:
        parts.append(f"""
# ── Save .blend ────────────────────────────────────────────────────────────
bpy.ops.wm.save_as_mainfile(filepath=r"{output_blend_escaped}")
print(f"SAVED: {output_blend_escaped}")
""")

    if render:
        if fmt == "MP4":
            parts.append(f"""
# ── Render Full Animation to MP4 ──────────────────────────────────────────
if hasattr(scene.render.image_settings, "media_type"):
    scene.render.image_settings.media_type = 'VIDEO'
scene.render.image_settings.file_format = 'FFMPEG'
scene.render.ffmpeg.format = 'MPEG4'
scene.render.ffmpeg.codec = 'H264'
scene.render.ffmpeg.constant_rate_factor = 'MEDIUM'
scene.render.filepath = r"{render_dir_escaped}/animation.mp4"
bpy.ops.render.render(animation=True)
print("RENDERED: MP4 animation complete")
""")
        elif fmt == "PNG_SEQUENCE":
            parts.append(f"""
# ── Render Full Animation as PNG Sequence ─────────────────────────────────
if hasattr(scene.render.image_settings, "media_type"):
    scene.render.image_settings.media_type = 'IMAGE'
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = r"{render_dir_escaped}/frame_"
bpy.ops.render.render(animation=True)
print("RENDERED: PNG sequence complete")
""")
        else:
            parts.append(f"""
# ── Render Key Preview Frame (PNG) ────────────────────────────────────────
scene.frame_set({preview_frame})
if hasattr(scene.render.image_settings, "media_type"):
    scene.render.image_settings.media_type = 'IMAGE'
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = r"{render_dir_escaped}/preview_frame.png"
bpy.ops.render.render(write_still=True)
print("RENDERED: preview frame")
""")
    else:
        parts.append(f"\nscene.frame_set({preview_frame})\n")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Built-in animation templates
# ---------------------------------------------------------------------------

def _anim_bouncing_ball(
    output_blend: str, render: bool, render_dir: str, render_format: str = "PNG", fps: int = 24, end_frame: int = 96
) -> tuple[str, int, bool]:
    preamble = _animation_preamble(fps=fps, end_frame=end_frame)
    lights = _studio_lights_and_camera(cam_target_z=1.0, cam_dist=6.0)
    anim = """
# ── Bouncing Ball Animation ────────────────────────────────────────────────
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(0, 0, 0.5), segments=32, ring_count=16)
ball = bpy.context.active_object
ball.name = "BouncingBall"
sub = ball.modifiers.new('Subsurf', 'SUBSURF'); sub.levels = 2
bpy.ops.object.shade_smooth()
mat_ball = create_pbr_material("RubberBall", (0.9, 0.2, 0.1, 1.0), roughness=0.35, specular=0.6)
assign_material(ball, mat_ball)

bounce_frames = [1, 12, 25, 36, 47, 56, 65, 72, 79, 84, 89, 92, 95]
bounce_heights = [3.0, 0.5, 2.1, 0.5, 1.4, 0.5, 0.9, 0.5, 0.55, 0.5, 0.52, 0.5, 0.5]

for fr, h in zip(bounce_frames, bounce_heights):
    scene.frame_set(fr)
    ball.location.z = h
    ball.keyframe_insert(data_path="location", index=2, frame=fr)

squash_frames_and_scales = [
    (1,  (1.0, 1.0, 1.0)),
    (10, (1.0, 1.0, 1.0)),
    (12, (1.3, 1.3, 0.6)),
    (14, (0.8, 0.8, 1.4)),
    (22, (1.0, 1.0, 1.0)),
    (35, (1.3, 1.3, 0.6)),
    (37, (0.8, 0.8, 1.4)),
    (46, (1.0, 1.0, 1.0)),
]
for fr, sc in squash_frames_and_scales:
    scene.frame_set(fr)
    ball.scale = sc
    ball.keyframe_insert(data_path="scale", frame=fr)

set_interpolation(ball, "location", 'BEZIER')
set_interpolation(ball, "scale", 'BEZIER')
print("Bouncing ball animation keyframes set.")
"""
    return preamble + lights + anim, 12, False


def _anim_camera_orbit(
    output_blend: str, render: bool, render_dir: str, render_format: str = "PNG", fps: int = 24, end_frame: int = 120
) -> tuple[str, int, bool]:
    preamble = _animation_preamble(fps=fps, end_frame=end_frame)
    lights = _studio_lights_and_camera(cam_target_z=1.2, cam_dist=5.5, track=False)
    anim = f"""
# ── Orbiting Camera Animation ──────────────────────────────────────────────
bpy.ops.mesh.primitive_ico_sphere_add(radius=0.9, subdivisions=2, location=(0, 0, 1.2))
subj = bpy.context.active_object; subj.name = "CrystalSubject"
sub = subj.modifiers.new('Subsurf', 'SUBSURF'); sub.levels = 1
bpy.ops.object.shade_smooth()
mat_s = create_pbr_material("Crystal", (0.5, 0.15, 0.85, 1.0), roughness=0.05,
                             specular=0.95, transmission=0.88, ior=1.58,
                             emission=(0.3, 0.05, 0.6, 1.0), emission_strength=0.5)
assign_material(subj, mat_s)

orbit_empty = bpy.data.objects.new("CamOrbit", None)
orbit_empty.location = (0, 0, 1.2)
bpy.context.scene.collection.objects.link(orbit_empty)
cam_obj.parent = orbit_empty
cam_obj.location = (5.0, 0, 2.0)

tc = cam_obj.constraints.new('TRACK_TO')
tc.target = orbit_empty
tc.track_axis = 'TRACK_NEGATIVE_Z'
tc.up_axis = 'UP_Y'

scene.frame_set(1)
orbit_empty.rotation_euler.z = 0
orbit_empty.keyframe_insert(data_path="rotation_euler", index=2, frame=1)
scene.frame_set({end_frame + 1})
orbit_empty.rotation_euler.z = math.pi * 2
orbit_empty.keyframe_insert(data_path="rotation_euler", index=2, frame={end_frame + 1})

set_interpolation(orbit_empty, "rotation_euler", 'LINEAR')
print("Camera orbit animation keyframes set.")
"""
    return preamble + lights + anim, max(1, end_frame // 2), False


def _anim_turntable(
    output_blend: str, render: bool, render_dir: str, render_format: str = "PNG", fps: int = 24, end_frame: int = 120
) -> tuple[str, int, bool]:
    preamble = _animation_preamble(fps=fps, end_frame=end_frame)
    lights = _studio_lights_and_camera(cam_target_z=0.9, cam_dist=5.0)
    anim = f"""
# ── Turntable: Object Rotates, Camera Stays Still ─────────────────────────
bpy.ops.mesh.primitive_cylinder_add(radius=0.6, depth=1.8, vertices=24, location=(0, 0, 0.9))
obj = bpy.context.active_object; obj.name = "TurntableObject"
bev = obj.modifiers.new('Bevel', 'BEVEL'); bev.width = 0.03; bev.segments = 2
bpy.ops.object.shade_smooth()
mat_obj = create_pbr_material("ChromeMetal", (0.85, 0.85, 0.9, 1.0),
                               roughness=0.1, metallic=0.95, specular=0.9)
assign_material(obj, mat_obj)

scene.frame_set(1)
obj.rotation_euler.z = 0
obj.keyframe_insert(data_path="rotation_euler", index=2, frame=1)
scene.frame_set({end_frame + 1})
obj.rotation_euler.z = math.pi * 2
obj.keyframe_insert(data_path="rotation_euler", index=2, frame={end_frame + 1})
set_interpolation(obj, "rotation_euler", 'LINEAR')
print("Turntable animation keyframes set.")
"""
    return preamble + lights + anim, max(1, end_frame // 2), False


def _anim_spaceship_flight(
    output_blend: str, render: bool, render_dir: str, render_format: str = "PNG", fps: int = 24, end_frame: int = 144
) -> tuple[str, int, bool]:
    preamble = _animation_preamble(fps=fps, end_frame=end_frame)
    lights = _studio_lights_and_camera(cam_target_z=2.0, cam_dist=8.0, cam_lens=35.0)
    anim = """
# ── Spaceship Flight Animation ─────────────────────────────────────────────
bpy.ops.mesh.primitive_cylinder_add(radius=0.35, depth=2.2, vertices=16, location=(0, 0, 1.5))
hull = bpy.context.active_object; hull.name = "SpaceshipHull"
bpy.ops.object.shade_smooth()

bpy.ops.mesh.primitive_cone_add(radius1=0.35, depth=0.9, vertices=16, location=(0, 1.55, 1.5))
nose = bpy.context.active_object; nose.name = "SpaceshipNose"
bpy.ops.object.shade_smooth()

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, -0.5, 1.5))
wings = bpy.context.active_object; wings.name = "SpaceshipWings"
wings.scale = (2.0, 0.8, 0.08)
bpy.ops.object.transform_apply(scale=True)

for idx, eng_x in enumerate((-1.1, 1.1)):
    bpy.ops.mesh.primitive_cylinder_add(radius=0.14, depth=0.6, vertices=12,
                                         location=(eng_x, -1.0, 1.5))
    eng = bpy.context.active_object; eng.name = f"Engine_{idx}"
    bpy.ops.object.shade_smooth()
    mat_eng = create_pbr_material(f"EngineMat_{idx}", (1.0, 0.5, 0.1, 1.0),
                                   roughness=0.1,
                                   emission=(1.0, 0.4, 0.05, 1.0), emission_strength=8.0)
    assign_material(eng, mat_eng)

mat_hull = create_pbr_material("HullMetal", (0.3, 0.35, 0.4, 1.0),
                                roughness=0.25, metallic=0.9, specular=0.8)
mat_nose = create_pbr_material("NoseCone", (0.6, 0.6, 0.65, 1.0),
                                roughness=0.15, metallic=0.95)
assign_material(hull, mat_hull)
assign_material(nose, mat_nose)
assign_material(wings, mat_hull)

for child_name in ("SpaceshipNose", "SpaceshipWings", "Engine_0", "Engine_1"):
    child = bpy.data.objects.get(child_name)
    if child:
        child.parent = hull
        child.matrix_parent_inverse = hull.matrix_world.inverted()

keyframes = [
    (1,   (-6.0, 0.0, 1.5), (0.0, 0.0, 0.0)),
    (36,  (-2.0, 0.0, 2.5), (0.0, 0.15, 0.1)),
    (72,  (0.0,  2.5, 3.8), (0.25, 0.0, 0.0)),
    (108, (2.5,  0.0, 2.5), (0.0, -0.15, -0.1)),
    (144, (6.0,  0.0, 1.5), (0.0, 0.0, 0.0)),
]
for fr, loc, rot in keyframes:
    scene.frame_set(fr)
    hull.location = loc
    hull.rotation_euler = rot
    hull.keyframe_insert(data_path="location", frame=fr)
    hull.keyframe_insert(data_path="rotation_euler", frame=fr)

set_interpolation(hull, "location", 'BEZIER')
set_interpolation(hull, "rotation_euler", 'BEZIER')
print("Spaceship flight animation keyframes set.")
"""
    return preamble + lights + anim, 72, False


def _anim_logo_reveal(
    output_blend: str, render: bool, render_dir: str, render_format: str = "PNG", fps: int = 24, end_frame: int = 90
) -> tuple[str, int, bool]:
    preamble = _animation_preamble(fps=fps, end_frame=end_frame)
    lights = _studio_lights_and_camera(cam_target_z=1.0, cam_dist=4.5, cam_lens=55.0)
    anim = """
# ── Logo / Object Reveal Animation ────────────────────────────────────────
bpy.ops.mesh.primitive_ico_sphere_add(radius=1.0, subdivisions=2, location=(0, 0, 1.0))
logo = bpy.context.active_object; logo.name = "LogoObject"
sub = logo.modifiers.new('Subsurf', 'SUBSURF'); sub.levels = 1
bpy.ops.object.shade_smooth()
mat_logo = create_pbr_material("GoldLogo", (0.95, 0.75, 0.2, 1.0),
                                roughness=0.15, metallic=0.95, specular=0.9)
assign_material(logo, mat_logo)

kf_scale = [(1, 0.05), (20, 0.05), (45, 1.15), (55, 0.95), (65, 1.05), (75, 1.0), (90, 1.0)]
for fr, s in kf_scale:
    scene.frame_set(fr)
    logo.scale = (s, s, s)
    logo.keyframe_insert(data_path="scale", frame=fr)

kf_rot = [(1, 0), (45, math.pi * 1.5), (90, math.pi * 2)]
for fr, r in kf_rot:
    scene.frame_set(fr)
    logo.rotation_euler.z = r
    logo.keyframe_insert(data_path="rotation_euler", index=2, frame=fr)

set_interpolation(logo, "scale", 'BEZIER')
set_interpolation(logo, "rotation_euler", 'BEZIER')
print("Logo reveal animation keyframes set.")
"""
    return preamble + lights + anim, 60, False


def _anim_walk_cycle(
    output_blend: str, render: bool, render_dir: str, render_format: str = "PNG", fps: int = 24, end_frame: int = 96
) -> tuple[str, int, bool]:
    """Articulated hierarchical character walk cycle with swinging limbs & stride."""
    preamble = _animation_preamble(fps=fps, end_frame=end_frame)
    lights = _studio_lights_and_camera(cam_target_z=1.2, cam_dist=6.0, cam_lens=45.0)
    anim = f"""
# ── Articulated Character Walk Cycle ───────────────────────────────────────
pelvis = bpy.data.objects.new("CharacterPelvis", None)
pelvis.location = (0, -2.5, 1.05)
bpy.context.scene.collection.objects.link(pelvis)

mat_body = create_pbr_material("BotArmor", (0.18, 0.45, 0.85, 1.0), roughness=0.25, metallic=0.6)
mat_joint = create_pbr_material("BotJoint", (0.15, 0.15, 0.18, 1.0), roughness=0.4, metallic=0.8)
mat_visor = create_pbr_material("BotVisor", (0.2, 0.9, 1.0, 1.0), roughness=0.05,
                                emission=(0.15, 0.85, 1.0, 1.0), emission_strength=4.0)

def _part(name, kind, loc, scale, parent, mat):
    if kind == 'CUBE':
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    elif kind == 'SPHERE':
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, segments=16, ring_count=12, location=loc)
    else:
        bpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=1.0, vertices=16, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(scale=True)
    bpy.ops.object.shade_smooth()
    assign_material(obj, mat)
    obj.parent = parent
    return obj

torso = _part("CharacterTorso", "CUBE", (0, 0, 0.35), (0.55, 0.32, 0.65), pelvis, mat_body)
head  = _part("CharacterHead",  "SPHERE", (0, 0, 0.88), (0.42, 0.42, 0.42), pelvis, mat_visor)

# Pivots at hip and shoulder
leg_l_piv = bpy.data.objects.new("LegLPivot", None); leg_l_piv.location = (-0.16, 0, 0.0); leg_l_piv.parent = pelvis
leg_r_piv = bpy.data.objects.new("LegRPivot", None); leg_r_piv.location = (0.16, 0, 0.0);  leg_r_piv.parent = pelvis
arm_l_piv = bpy.data.objects.new("ArmLPivot", None); arm_l_piv.location = (-0.38, 0, 0.58); arm_l_piv.parent = pelvis
arm_r_piv = bpy.data.objects.new("ArmRPivot", None); arm_r_piv.location = (0.38, 0, 0.58);  arm_r_piv.parent = pelvis
for piv in (leg_l_piv, leg_r_piv, arm_l_piv, arm_r_piv):
    bpy.context.scene.collection.objects.link(piv)

_part("LegL", "CYLINDER", (0, 0, -0.45), (0.18, 0.18, 0.9), leg_l_piv, mat_joint)
_part("LegR", "CYLINDER", (0, 0, -0.45), (0.18, 0.18, 0.9), leg_r_piv, mat_joint)
_part("ArmL", "CYLINDER", (0, 0, -0.32), (0.14, 0.14, 0.65), arm_l_piv, mat_body)
_part("ArmR", "CYLINDER", (0, 0, -0.32), (0.14, 0.14, 0.65), arm_r_piv, mat_body)

# Keyframe stride across frames 1..{end_frame}
step = max(2, {end_frame} // 24)
for fr in range(1, {end_frame} + 1, step):
    t = (fr - 1) / float(max(1, {end_frame} - 1))
    phase = t * 4.0 * math.pi  # 2 full walk cycles
    swing = 0.55 * math.sin(phase)
    bob = 0.06 * abs(math.cos(phase))
    scene.frame_set(fr)
    pelvis.location = (0.0, -2.5 + 5.0 * t, 0.98 + bob)
    pelvis.keyframe_insert(data_path="location", frame=fr)
    leg_l_piv.rotation_euler.x = swing
    leg_r_piv.rotation_euler.x = -swing
    arm_l_piv.rotation_euler.x = -0.75 * swing
    arm_r_piv.rotation_euler.x = 0.75 * swing
    for piv in (leg_l_piv, leg_r_piv, arm_l_piv, arm_r_piv):
        piv.keyframe_insert(data_path="rotation_euler", index=0, frame=fr)

for obj_kf in (pelvis, leg_l_piv, leg_r_piv, arm_l_piv, arm_r_piv):
    set_interpolation(obj_kf, "", 'BEZIER')
print("Character walk cycle animation keyframes set.")
"""
    return preamble + lights + anim, max(1, end_frame // 2), False


def _anim_physics_stack(
    output_blend: str, render: bool, render_dir: str, render_format: str = "PNG", fps: int = 24, end_frame: int = 120
) -> tuple[str, int, bool]:
    """Rigid-body physics stack animation."""
    preamble = _animation_preamble(fps=fps, end_frame=end_frame)
    lights = _studio_lights_and_camera(cam_target_z=1.5, cam_dist=7.0)
    anim = f"""
# ── Rigid Body Physics Stack ───────────────────────────────────────────────
bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0, 0, 0))
floor = bpy.context.active_object; floor.name = "PhysicsFloor"
bpy.ops.rigidbody.object_add()
floor.rigid_body.type = 'PASSIVE'
mat_floor = create_pbr_material("FloorMat", (0.3, 0.3, 0.32, 1.0), roughness=0.7)
assign_material(floor, mat_floor)

colors = [
    (0.9, 0.2, 0.1, 1.0), (0.1, 0.5, 0.9, 1.0),
    (0.2, 0.8, 0.2, 1.0), (0.9, 0.8, 0.1, 1.0),
    (0.7, 0.2, 0.9, 1.0), (0.9, 0.5, 0.1, 1.0),
]
for i in range(6):
    x = (i % 3 - 1) * 0.7
    y = (i // 3 - 0.5) * 0.7
    z = 2.5 + i * 0.8
    bpy.ops.mesh.primitive_cube_add(size=0.65, location=(x, y, z))
    cube = bpy.context.active_object
    cube.name = f"PhysicsCube_{{i}}"
    bpy.ops.rigidbody.object_add()
    cube.rigid_body.type = 'ACTIVE'
    cube.rigid_body.mass = 1.0
    cube.rigid_body.restitution = 0.3
    mat_c = create_pbr_material(f"CubeMat_{{i}}", colors[i], roughness=0.3, specular=0.6)
    assign_material(cube, mat_c)
    bpy.ops.object.shade_smooth()

if getattr(scene, "rigidbody_world", None) and getattr(scene.rigidbody_world, "point_cache", None):
    scene.rigidbody_world.point_cache.frame_start = 1
    scene.rigidbody_world.point_cache.frame_end = {end_frame}
print("Physics stack animation set up with rigid body simulation.")
"""
    return preamble + lights + anim, 48, render


def _anim_cloth_sim(
    output_blend: str, render: bool, render_dir: str, render_format: str = "PNG", fps: int = 24, end_frame: int = 96
) -> tuple[str, int, bool]:
    """Cloth simulation dropping silk fabric onto a sculpted pedestal sphere."""
    preamble = _animation_preamble(fps=fps, end_frame=end_frame)
    lights = _studio_lights_and_camera(cam_target_z=1.0, cam_dist=5.2)
    anim = """
# ── Cloth Draping Simulation ───────────────────────────────────────────────
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.85, segments=24, ring_count=16, location=(0, 0, 0.85))
ped = bpy.context.active_object; ped.name = "ClothPedestal"
bpy.ops.object.shade_smooth()
ped.modifiers.new("Collision", 'COLLISION')
assign_material(ped, create_pbr_material("GoldPedestal", (0.9, 0.72, 0.25, 1.0), roughness=0.2, metallic=0.9))

bpy.ops.mesh.primitive_plane_add(size=3.2, location=(0, 0, 2.3))
cloth = bpy.context.active_object; cloth.name = "SilkCloth"
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.subdivide(number_cuts=12)
bpy.ops.object.mode_set(mode='OBJECT')
cloth_mod = cloth.modifiers.new("Cloth", 'CLOTH')
cloth_mod.collision_settings.use_collision = True
bpy.ops.object.shade_smooth()
assign_material(cloth, create_pbr_material("CrimsonSilk", (0.78, 0.12, 0.22, 1.0), roughness=0.45, coat=0.3))
print("Cloth simulation scene built.")
"""
    return preamble + lights + anim, 45, render


def _anim_particle_burst(
    output_blend: str, render: bool, render_dir: str, render_format: str = "PNG", fps: int = 24, end_frame: int = 96
) -> tuple[str, int, bool]:
    """Particle fountain dynamics with glowing embers."""
    preamble = _animation_preamble(fps=fps, end_frame=end_frame)
    lights = _studio_lights_and_camera(cam_target_z=1.3, cam_dist=5.8)
    anim = f"""
# ── Particle Dynamics Fountain ─────────────────────────────────────────────
bpy.ops.mesh.primitive_ico_sphere_add(radius=0.07, subdivisions=1, location=(0, 0, -20.0))
spark = bpy.context.active_object; spark.name = "SparkInstance"
assign_material(spark, create_pbr_material("SparkGlow", (1.0, 0.65, 0.15, 1.0),
                                            emission=(1.0, 0.55, 0.1, 1.0), emission_strength=8.0))

bpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=0.3, vertices=24, location=(0, 0, 0.15))
emitter = bpy.context.active_object; emitter.name = "ParticleEmitterBase"
bpy.ops.object.shade_smooth()
assign_material(emitter, create_pbr_material("DarkNozzle", (0.15, 0.15, 0.18, 1.0), roughness=0.25, metallic=0.85))

ps_mod = emitter.modifiers.new("FountainParticles", 'PARTICLE_SYSTEM')
ps = ps_mod.particle_system.settings
ps.count = 180
ps.frame_start = 1
ps.frame_end = {end_frame}
ps.lifetime = 48
ps.normal_factor = 4.2
ps.factor_random = 1.5
ps.render_type = 'OBJECT'
ps.instance_object = spark
print("Particle fountain animation built.")
"""
    return preamble + lights + anim, 36, render


def _anim_generic_keyframe(
    instruction: str,
    output_blend: str,
    render: bool,
    render_dir: str,
    render_format: str = "PNG",
    fps: int = 24,
    end_frame: int = 96,
) -> tuple[str, int, bool]:
    """Generic keyframed animation fallback."""
    safe_label = re.sub(r'[^a-zA-Z0-9 _\-]+', ' ', instruction)[:60].strip()
    preamble = _animation_preamble(fps=fps, end_frame=end_frame)
    lights = _studio_lights_and_camera(cam_target_z=1.0, cam_dist=5.5)
    anim = f"""
# ── Keyframed Animation: {safe_label} ──────────────────────────────────────
bpy.ops.mesh.primitive_ico_sphere_add(radius=0.8, subdivisions=2, location=(0, 0, 1.0))
anim_obj = bpy.context.active_object; anim_obj.name = "AnimatedObject"
sub = anim_obj.modifiers.new('Subsurf', 'SUBSURF'); sub.levels = 1
bpy.ops.object.shade_smooth()
mat_a = create_pbr_material("AnimMat", (0.2, 0.6, 1.0, 1.0),
                             roughness=0.2, metallic=0.3, specular=0.8,
                             emission=(0.1, 0.3, 0.6, 1.0), emission_strength=0.4)
assign_material(anim_obj, mat_a)

for fr in range(1, {end_frame + 1}, 4):
    t = (fr - 1) / float(max(1, {end_frame - 1}))
    angle = t * math.pi * 2
    x = 1.5 * math.sin(angle * 2)
    y = 1.5 * math.sin(angle)
    z = 1.0 + 0.4 * math.sin(angle * 3)
    scene.frame_set(fr)
    anim_obj.location = (x, y, z)
    anim_obj.rotation_euler.z = angle
    anim_obj.keyframe_insert(data_path="location", frame=fr)
    anim_obj.keyframe_insert(data_path="rotation_euler", index=2, frame=fr)

set_interpolation(anim_obj, "location", 'BEZIER')
set_interpolation(anim_obj, "rotation_euler", 'LINEAR')
print("Generic animation keyframes set.")
"""
    return preamble + lights + anim, max(1, end_frame // 2), False


# ---------------------------------------------------------------------------
# Template detection
# ---------------------------------------------------------------------------

_ANIM_KEYWORDS: dict[str, list[str]] = {
    "bouncing_ball": ["bouncing ball", "bounce ball", "bouncing", "rubber ball", "ball bounce"],
    "camera_orbit": ["camera orbit", "orbit camera", "camera fly around", "fly around", "orbit shot", "orbit around"],
    "turntable": ["turntable", "turn table", "product shot", "360 rotation", "rotating object", "product render", "spin"],
    "spaceship_flight": ["spaceship", "space ship", "spacecraft", "rocket flight", "spaceship fly", "flying saucer", "ufo"],
    "logo_reveal": ["logo reveal", "logo animation", "reveal animation", "brand reveal", "intro animation"],
    "walk_cycle": ["walk cycle", "walk animation", "character walk", "bipedal walk", "walking character", "walking robot"],
    "cloth_sim": ["cloth", "fabric", "drape", "silk", "flag animation", "curtain"],
    "particle_burst": ["particle", "particles", "sparks", "fountain", "fireworks", "confetti"],
    "physics_stack": ["physics", "rigid body", "rigidbody", "falling cubes", "stack cubes", "collision", "physics simulation"],
}


def _is_complex_custom_animation(instruction: str) -> bool:
    """Return True when the animation prompt describes custom objects/lighting/counts."""
    import re
    instr = instruction.lower()
    if re.search(r"\b\d+\b", instr):
        return True
    signals = (
        " with ", " and ", " glowing", " sci-fi", " metallic", " pulsing",
        " core", " ring", " kingdom", " spaceship", " island", " custom",
    )
    return sum(1 for s in signals if s in instr) >= 2 or len(instr.split()) >= 7


def detect_animation_type(instruction: str) -> str:
    if _is_complex_custom_animation(instruction):
        return "generic"
    instr = instruction.lower()
    for anim_type, keywords in _ANIM_KEYWORDS.items():
        if any(kw in instr for kw in keywords):
            return anim_type
    return "generic"


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def build_blender_animation_script(
    instruction: str,
    output_blend: str = "",
    render: bool = False,
    render_dir: str = "",
    render_format: str = "PNG",
    fps: int = 24,
    end_frame: int = 96,
    open_viewport: bool = False,
    enable_rigidbody: bool = False,
    enable_particles: bool = False,
    enable_cloth: bool = False,
    use_ai: bool = True,
) -> str:
    """
    Build a complete standalone Blender Python animation script (3.x / 4.x / 5.x).
    """
    import re
    m_frames = re.search(r"\b(\d{2,4})\s*frames?\b", instruction.lower())
    if m_frames:
        end_frame = max(24, min(int(m_frames.group(1)), 1200))

    if not output_blend:
        output_blend = str(Path("D:/ice/outputs/blender") / "animation_output.blend")
    if not render_dir:
        render_dir = str(Path("D:/ice/outputs/blender"))

    anim_type = detect_animation_type(instruction)
    logger.info(f"[BlenderAnim] Building template: {anim_type} for: {instruction!r}")

    dispatch = {
        "bouncing_ball": _anim_bouncing_ball,
        "camera_orbit": _anim_camera_orbit,
        "turntable": _anim_turntable,
        "spaceship_flight": _anim_spaceship_flight,
        "logo_reveal": _anim_logo_reveal,
        "walk_cycle": _anim_walk_cycle,
        "physics_stack": _anim_physics_stack,
        "cloth_sim": _anim_cloth_sim,
        "particle_burst": _anim_particle_burst,
    }

    if use_ai:
        # 100% AI-written animation: NO hardcoded studio lights/camera, NO keyword template hijack,
        # and NO silent fallback to the blue placeholder icosphere!
        logger.info(f"[BlenderAnim] Full-AI standalone mode for: {instruction!r}")
        ai_body = generate_blender_animation_ai(
            instruction, fps=fps, end_frame=end_frame
        )
        ensure_camera = (
            "\n# Ensure a camera exists only if AI did not assign one\n"
            "if bpy.context.scene.camera is None:\n"
            "    _cd = bpy.data.cameras.new('FallbackCamera')\n"
            "    _cd.clip_end = 1000.0\n"
            "    _co = bpy.data.objects.new('FallbackCamera', _cd)\n"
            "    bpy.context.collection.objects.link(_co)\n"
            "    _co.location = (8.0, -10.0, 5.0)\n"
            "    import mathutils as _mu\n"
            "    _co.rotation_euler = (_mu.Vector((0, 0, 1)) - _co.location).to_track_quat('-Z', 'Y').to_euler()\n"
            "    bpy.context.scene.camera = _co\n"
        )
        core_code = (
            _animation_preamble(fps=fps, end_frame=end_frame)
            + "\n# ── 100% AI-Generated Scene, Lighting, Camera & Animation ──────\n"
            + ai_body
            + ensure_camera
        )
        preview_frame, bake_phys = max(1, end_frame // 2), False
    else:
        fn = dispatch.get(anim_type)
        if fn:
            core_code, preview_frame, bake_phys = fn(
                output_blend, render, render_dir, render_format, fps, end_frame
            )
        else:
            core_code, preview_frame, bake_phys = _anim_generic_keyframe(
                instruction, output_blend, render, render_dir, render_format, fps, end_frame
            )

    dynamics = _optional_dynamics_code(
        enable_rigidbody=enable_rigidbody,
        enable_particles=enable_particles,
        enable_cloth=enable_cloth,
    )
    bake_any = bake_phys or enable_rigidbody or enable_particles or enable_cloth
    viewport = _viewport_setup_code(auto_play=open_viewport)
    save = _save_and_render_code(
        output_blend, render, render_dir, render_format, preview_frame, bake_physics=bake_any
    )

    full = core_code + dynamics + viewport + save
    return sanitize_animation_code(full, allow_save=True, strict=False).strip()


def open_blender_viewport(target_path: str, play_animation: bool = True) -> dict[str, Any]:
    """
    Launch Blender GUI interactively with either a `.blend` file or a `.py` build script.
    Never blocks ICE (runs detached).
    """
    blender_exe = _find_blender()
    if not blender_exe:
        return {"success": False, "pid": None, "message": "Blender executable not found."}

    target = Path(target_path)
    if not target.exists():
        return {"success": False, "pid": None, "message": f"Target not found: {target_path}"}

    cmd = [blender_exe]
    if target.suffix.lower() == ".py":
        cmd.extend(["--python", str(target)])
    else:
        cmd.append(str(target))
        if play_animation:
            play_expr = (
                "import bpy; "
                "bpy.app.timers.register(lambda: (bpy.ops.screen.animation_play() "
                "if not bpy.context.screen.is_animation_playing else None, None)[1], first_interval=0.5)"
            )
            cmd.extend(["--python-expr", play_expr])

    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    proc = subprocess.Popen(cmd, cwd=str(Path(blender_exe).parent), creationflags=flags)
    logger.info(f"[BlenderAnim] Opened interactive Blender viewport (PID {proc.pid}) for {target}")
    return {
        "success": True,
        "pid": proc.pid,
        "message": f"Opened Blender viewport (PID {proc.pid}) for {target.name}",
    }


def generate_blender_animation(
    instruction: str,
    output_dir: str = "D:/ice/outputs/blender",
    open_viewport: bool = False,
    render: bool = False,
    render_format: str = "PNG",
    fps: int = 24,
    end_frame: int = 96,
    enable_rigidbody: bool = False,
    enable_particles: bool = False,
    enable_cloth: bool = False,
    use_ai: bool = True,
) -> dict[str, Any]:
    """
    High-level entry point: build, save `.blend`, optionally render, and/or open Blender GUI.
    """
    output_dir_p = Path(output_dir)
    output_dir_p.mkdir(parents=True, exist_ok=True)

    slug = re.sub(r"[^a-z0-9]+", "_", instruction.lower())[:40].strip("_") or "animation"
    blend_path = str(output_dir_p / f"{slug}.blend")
    render_dir = str(output_dir_p / "renders")
    Path(render_dir).mkdir(parents=True, exist_ok=True)

    script = build_blender_animation_script(
        instruction=instruction,
        output_blend=blend_path,
        render=render,
        render_dir=render_dir,
        render_format=render_format,
        fps=fps,
        end_frame=end_frame,
        open_viewport=open_viewport,
        enable_rigidbody=enable_rigidbody,
        enable_particles=enable_particles,
        enable_cloth=enable_cloth,
        use_ai=use_ai,
    )

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8",
        prefix="ice_anim_", dir=tempfile.gettempdir()
    ) as tmp:
        tmp.write(script)
        script_path = tmp.name

    render_output = ""
    if render:
        fmt = (render_format or "PNG").upper()
        if fmt == "MP4":
            render_output = str(Path(render_dir) / "animation.mp4")
        elif fmt == "PNG_SEQUENCE":
            render_output = str(Path(render_dir) / "frame_0001.png")
        else:
            render_output = str(Path(render_dir) / "preview_frame.png")

    result: dict[str, Any] = {
        "success": False,
        "blend_path": blend_path,
        "script_path": script_path,
        "render_path": render_output,
        "message": "",
        "anim_type": detect_animation_type(instruction),
    }

    blender_exe = _find_blender()
    if not blender_exe:
        result["message"] = "Blender not found — script saved but not executed."
        result["script_saved"] = script_path
        return result

    try:
        if open_viewport:
            vp = open_blender_viewport(script_path, play_animation=True)
            result["success"] = vp["success"]
            result["pid"] = vp.get("pid")
            result["message"] = f"Blender GUI opened interactively. File will save to {blend_path}"
        else:
            logger.info("[BlenderAnim] Running Blender headless animation script...")
            res = subprocess.run(
                [blender_exe, "-b", "--python-exit-code", "1", "-P", script_path],
                capture_output=True, text=True, timeout=180,
            )
            stdout_full = (res.stdout or "") + (res.stderr or "")
            blend_exists = Path(blend_path).exists()
            render_ok = (not render) or Path(render_output).exists() or (
                render_format.upper() == "PNG_SEQUENCE" and any(Path(render_dir).glob("frame_*.png"))
            )
            success = (res.returncode == 0) and ("Traceback" not in stdout_full) and blend_exists and render_ok
            result["success"] = success
            result["message"] = (
                f"Animation generated: {blend_path}"
                + (f" (rendered: {render_output})" if render and render_ok else "")
                if success
                else f"Blender returned code {res.returncode}. Output: {stdout_full[-400:]}"
            )
            if success:
                logger.success(f"[BlenderAnim] ✓ {result['message']}")
            else:
                logger.warning(f"[BlenderAnim] ✗ Failed: {result['message'][:250]}")
    except subprocess.TimeoutExpired:
        result["message"] = "Blender headless animation timed out after 180s."
    except Exception as exc:
        result["message"] = f"Animation generation error: {exc}"

    return result
