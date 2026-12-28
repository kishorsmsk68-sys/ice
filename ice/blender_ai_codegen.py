"""
ice/blender_ai_codegen.py
─────────────────────────
Tier 2 AI Dynamic Brain for ICE's Blender generator (static models + animations).

Calls Groq (primary, with model fallback chain) → Gemini → OpenRouter
to generate Blender 3.x / 4.x / 5.x Python mesh and animation code.

Includes strict Python AST + Blender 4.x/5.x safety sanitizer so generated
scripts never execute unsafe OS calls or crash with deprecated API attributes.
"""

from __future__ import annotations

import ast
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import httpx
from loguru import logger

from ice.config import cfg

# ---------------------------------------------------------------------------
# Blender executable detection
# ---------------------------------------------------------------------------

def _build_blender_candidates() -> list[str]:
    """Build ordered list of Blender executable candidates."""
    candidates: list[str] = []

    # 1. cfg-configured path first
    try:
        configured = getattr(cfg, "blender", None)
        if configured:
            p = getattr(configured, "executable_path", None)
            if p:
                candidates.append(str(p))
    except Exception:
        pass

    # 2. Glob scan D:\ and C:\ Blender install dirs, sorted descending so newest is first
    for pattern in (
        r"D:\Blender\blender.exe",
        r"D:\Blender\*\blender.exe",
        r"D:\Blender Foundation\Blender *\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender *\blender.exe",
        r"C:\Program Files (x86)\Blender Foundation\Blender *\blender.exe",
    ):
        glob_matches = glob.glob(pattern)
        candidates.extend(sorted(glob_matches, reverse=True))

    # 3. Known fixed paths (D: drive first, then C:)
    candidates.extend([
        r"D:\Blender Foundation\Blender 5.3\blender.exe",
        r"D:\Blender Foundation\Blender 4.4\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.4\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe",
    ])

    # 4. Microsoft Store / MSIX launcher alias
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        win_apps = Path(local_app) / "Microsoft" / "WindowsApps"
        launcher = win_apps / "blender-launcher.exe"
        if launcher.exists():
            candidates.append(str(launcher))

    # 5. PATH lookup
    which_blender = shutil.which("blender")
    if which_blender:
        candidates.append(which_blender)

    return candidates


_BLENDER_CANDIDATES = _build_blender_candidates()


def _find_blender() -> str | None:
    """Return first existing Blender executable path, or None."""
    for p in _build_blender_candidates():
        if p and Path(p).exists():
            return p
    return None


# ---------------------------------------------------------------------------
# Strict Python AST + Blender 4.x/5.x Safety Sanitizer
# ---------------------------------------------------------------------------

_FORBIDDEN_IMPORTS = frozenset({
    "os", "subprocess", "sys", "shutil", "socket", "ctypes",
    "http", "urllib", "requests", "httpx", "pathlib", "importlib",
    "pickle", "marshal", "pty", "commands", "webbrowser",
})

_FORBIDDEN_CALL_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "breakpoint",
})

_FORBIDDEN_ATTR_CALLS = frozenset({
    ("os", "system"),
    ("os", "popen"),
    ("os", "remove"),
    ("os", "unlink"),
    ("os", "rmdir"),
    ("subprocess", "run"),
    ("subprocess", "Popen"),
    ("subprocess", "call"),
    ("shutil", "rmtree"),
    ("bpy.ops.wm", "read_factory_settings"),
    ("wm", "read_factory_settings"),
})

_DEPRECATED_TEXT_PATCHES: list[tuple[str, str]] = [
    # Render engine selection compatible with Blender 3.x, 4.x, and 5.x
    (
        r"""(\b(?:bpy\.context\.)?scene\.render\.engine)\s*=\s*['"]BLENDER_EEVEE(?:_NEXT)?['"]""",
        r"""\1 = ('BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items} else 'BLENDER_EEVEE')""",
    ),
    # Principled BSDF socket names (Blender 3.x -> 4.x/5.x)
    (
        r"""(\w+\.inputs)\[(?:"Specular"|'Specular')\]""",
        r"""\1["Specular IOR Level" if "Specular IOR Level" in \1 else "Specular"]""",
    ),
    (
        r"""(\w+\.inputs)\[(?:"Subsurface"|'Subsurface')\]""",
        r"""\1["Subsurface Weight" if "Subsurface Weight" in \1 else "Subsurface"]""",
    ),
    (
        r"""(\w+\.inputs)\[(?:"Transmission"|'Transmission')\]""",
        r"""\1["Transmission Weight" if "Transmission Weight" in \1 else "Transmission"]""",
    ),
    (
        r"""(\w+\.inputs)\[(?:"Clearcoat"|'Clearcoat')\]""",
        r"""\1["Coat Weight" if "Coat Weight" in \1 else "Clearcoat"]""",
    ),
    (
        r"""(\w+\.inputs)\[(?:"Clearcoat Roughness"|'Clearcoat Roughness')\]""",
        r"""\1["Coat Roughness" if "Coat Roughness" in \1 else "Clearcoat Roughness"]""",
    ),
    (
        r"""(\w+\.inputs)\[(?:"Emission"|'Emission')\]""",
        r"""\1["Emission Color" if "Emission Color" in \1 else "Emission"]""",
    ),
    # Node tree links.link() -> links.new()
    (r"\blinks\.link\(", "links.new("),
    # PointLight / SpotLight .distance removed in 4.x+
    (r"\.distance\s*=\s*([0-9]+(?:\.[0-9]+)?)", r".shadow_soft_size = 0.25  # patched .distance=\1"),
    # Common LLM typo view_level -> view_layer
    (r"\bview_level\b", "view_layer"),
    # Common LLM typo bm.ops.* -> bmesh.ops.*
    (r"\bbm\.ops\.", "bmesh.ops."),
    # Common LLM typo color_ramp.elements.position -> color_ramp.elements[0].position
    (r"\.color_ramp\.elements\.position\b", ".color_ramp.elements[0].position"),
    # Blender 2.79 -> 2.8+/5.3 scene.ray_cast(depsgraph, origin, dir)
    (
        r"\bscene\.ray_cast\(\s*bpy\.context\.view_layer\s*,",
        "scene.ray_cast(bpy.context.evaluated_depsgraph_get(),",
    ),
    # Primitive argument typos (diameter* -> radius*)
    (r"\bdiameter1\s*=", "radius1="),
    (r"\bdiameter2\s*=", "radius2="),
    (r"\bdiameter\s*=", "radius="),
    # RigidBodyWorld frame_start/frame_end moved to point_cache in 2.8+/4.x/5.x
    (r"(\.rigidbody_world)\.(frame_start|frame_end)\b", r"\1.point_cache.\2"),
    # Headless crashers
    (r"bpy\.ops\.wm\.read_factory_settings\([^)]*\)", "pass  # skipped read_factory_settings"),
    (
        r"bpy\.ops\.mesh\.delete\([^)]*\)",
        "pass  # skipped bpy.ops.mesh.delete (use bmesh.ops.delete instead)",
    ),
]


def _attr_chain(node: ast.AST) -> str:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


class _BlenderASTSafetyVisitor(ast.NodeVisitor):
    """Inspect AST for unsafe imports/calls and deprecated Blender constructs."""

    def __init__(self, allow_save: bool = False) -> None:
        self.violations: list[str] = []
        self.warnings: list[str] = []
        self.allow_save = allow_save

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            top = alias.name.split(".")[0]
            if top in _FORBIDDEN_IMPORTS:
                self.violations.append(f"Forbidden import: '{alias.name}' at line {node.lineno}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = (node.module or "").split(".")[0]
        if mod in _FORBIDDEN_IMPORTS:
            self.violations.append(f"Forbidden from-import: '{node.module}' at line {node.lineno}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in _FORBIDDEN_CALL_NAMES:
                self.violations.append(f"Forbidden call: '{func.id}()' at line {node.lineno}")
            elif func.id == "open":
                # Disallow file writes from AI-generated geometry scripts
                mode_arg = ""
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                    mode_arg = str(node.args[1].value)
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                        mode_arg = str(kw.value.value)
                if any(ch in mode_arg for ch in ("w", "a", "x", "+")):
                    self.violations.append(f"Forbidden file write open(..., mode={mode_arg!r}) at line {node.lineno}")
        elif isinstance(func, ast.Attribute):
            chain = _attr_chain(func)
            obj_chain = chain.rsplit(".", 1)[0] if "." in chain else ""
            if (obj_chain, func.attr) in _FORBIDDEN_ATTR_CALLS:
                self.violations.append(f"Forbidden call: '{chain}()' at line {node.lineno}")
            if chain == "bpy.ops.wm.save_as_mainfile" and not self.allow_save:
                self.warnings.append(f"Direct save_as_mainfile call at line {node.lineno}")
        self.generic_visit(node)


def validate_blender_ast(code: str, allow_save: bool = False) -> tuple[bool, list[str]]:
    """
    Parse Blender Python code into an AST and verify syntax + safety rules.
    Returns (is_safe, list_of_errors).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    visitor = _BlenderASTSafetyVisitor(allow_save=allow_save)
    visitor.visit(tree)
    return len(visitor.violations) == 0, visitor.violations


def sanitize_blender_code(
    code: str,
    *,
    allow_save: bool = False,
    strict: bool = False,
) -> str:
    """
    Sanitize generated Blender Python code for Blender 3.x / 4.x / 5.x safety.

    1. Applies regex-based Blender 3.x -> 4.x/5.x API compatibility patches.
    2. Patches legacy `action.fcurves` loops to work on Blender 5.x Slotted Actions.
    3. Strips unsafe `bpy.ops.wm.save_as_mainfile` when `allow_save=False`.
    4. Runs strict AST safety inspection (`validate_blender_ast`).
       If `strict=True` and unsafe AST violations are found, raises ValueError.
    """
    sanitized = _strip_fences(code)

    for pattern, replacement in _DEPRECATED_TEXT_PATCHES:
        sanitized = re.sub(pattern, replacement, sanitized)

    # Avoid duplicate-link RuntimeError ("Object '...' already in collection")
    if ".objects.link(" in sanitized and "_safe_link" not in sanitized:
        safe_link_helper = (
            "def _safe_link(coll, obj):\n"
            "    if obj is not None and obj.name not in coll.objects:\n"
            "        coll.objects.link(obj)\n"
        )
        sanitized = re.sub(
            r"\b([A-Za-z_][A-Za-z0-9_\.]*)\.objects\.link\(([^(),\n]+)\)",
            r"_safe_link(\1, \2)",
            sanitized,
        )
        sanitized = safe_link_helper + "\n" + sanitized

    # Patch direct `.action.fcurves` access for Blender 5.x slotted action compatibility
    if ".action.fcurves" in sanitized and "_get_action_fcurves" not in sanitized:
        fcurve_helper = (
            "def _get_action_fcurves(anim_data):\n"
            "    if not anim_data or not getattr(anim_data, 'action', None):\n"
            "        return []\n"
            "    act = anim_data.action\n"
            "    if hasattr(act, 'fcurves'):\n"
            "        return list(act.fcurves)\n"
            "    curves = []\n"
            "    slot = getattr(anim_data, 'action_slot', None)\n"
            "    for layer in getattr(act, 'layers', []):\n"
            "        for strip in getattr(layer, 'strips', []):\n"
            "            if slot is not None and hasattr(strip, 'channelbag'):\n"
            "                cb = strip.channelbag(slot)\n"
            "                if cb and hasattr(cb, 'fcurves'):\n"
            "                    curves.extend(cb.fcurves)\n"
            "            for cb in getattr(strip, 'channelbags', []):\n"
            "                if hasattr(cb, 'fcurves'):\n"
            "                    curves.extend(cb.fcurves)\n"
            "    return curves\n"
        )
        sanitized = re.sub(
            r"([A-Za-z_][A-Za-z0-9_]*)\.animation_data\.action\.fcurves",
            r"_get_action_fcurves(\1.animation_data)",
            sanitized,
        )
        sanitized = fcurve_helper + "\n" + sanitized

    if not allow_save:
        sanitized = re.sub(
            r"^\s*bpy\.ops\.wm\.save_as_mainfile\([^)]*\)\s*$",
            "    pass  # save handled by ICE framework",
            sanitized,
            flags=re.MULTILINE,
        )

    # Ensure standard safe modules referenced in generated snippets are imported
    for mod in ("bpy", "bmesh", "math", "mathutils", "random"):
        if re.search(rf"\b{mod}\.", sanitized) and not re.search(
            rf"^\s*(?:import|from)\s+{mod}\b", sanitized, flags=re.MULTILINE
        ):
            sanitized = f"import {mod}\n" + sanitized

    is_safe, violations = validate_blender_ast(sanitized, allow_save=allow_save)
    if not is_safe:
        msg = "; ".join(violations)
        logger.warning(f"[Blender Sanitizer] AST check flagged: {msg}")
        if strict:
            raise ValueError(f"Unsafe or invalid Blender code: {msg}")

    return sanitized


# ---------------------------------------------------------------------------
# Groq model priority list
# ---------------------------------------------------------------------------

_GROQ_MODELS = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]

# ---------------------------------------------------------------------------
# System prompt (Blender 4.x / 5.3 rules)
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are an expert Blender 5.3 Python (bpy/bmesh) technical artist and programmer.
Write the COMPLETE 3D scene yourself — geometry, environment, world/sky, custom lighting, custom camera framing, and PBR shaders.

RULES — NON-NEGOTIABLE, Blender 4.x / 5.3 compatibility:
1. Use links.new(src_socket, dst_socket) — NEVER links.link()
2. For face deletion, use: bmesh.ops.delete(bm, geom=faces_list, context='FACES_ONLY')
   NEVER use bpy.ops.mesh.delete() in headless/background mode
3. PointLight / SpotLight: use shadow_soft_size=0.25 — NEVER .distance attribute
4. NEVER call bpy.ops.wm.read_factory_settings() — crashes headless
5. Do NOT call bpy.ops.wm.save_as_mainfile() — saving/rendering is handled after your script finishes
6. Design and add your OWN scene-appropriate lighting (SUN, AREA, SPOT, world shader) and camera (`scene.camera`, set `cam.data.clip_end = 1000.0` for large worlds) framed cleanly on the hero subject!
7. Use bpy.ops.object.shade_smooth() after creating organic/curved meshes (takes NO arguments)
8. Add bevel modifiers (width=0.02–0.05, segments=2) on hard-surface hero objects
9. Use `bm = bmesh.new()` -> `bm.verts.ensure_lookup_table()` -> `bm.to_mesh(mesh); bm.free(); mesh.update()`
10. create_pbr_material(name, base_color, roughness=0.3, metallic=0.0, specular=0.5, coat=0.0, coat_roughness=0.05, subsurface=0.0, transmission=0.0, ior=1.45, emission=None, emission_strength=1.0, bump_scale=0.0, bump_strength=0.1) and assign_material(obj, mat) are already in scope — always pass 4-tuple RGBA `(r, g, b, 1.0)`!
11. For repeated props (trees/rocks/pillars/buildings), reuse mesh datablocks via `bpy.data.objects.new(name, shared_mesh)`.
12. For `scene.ray_cast`, ALWAYS pass `bpy.context.evaluated_depsgraph_get()` as the 1st argument (NEVER `bpy.context.view_layer`).
13. NEVER import os, subprocess, sys, shutil, socket, or call eval/exec/open.
14. Output ONLY raw Python code starting with `import`. NO markdown fences. NO intro text. NO explanations.

BLENDER 4.x / 5.3 API STRICT CONVENTIONS (Prevent fatal exceptions):
18. Cone primitive: ALWAYS use radius1=..., radius2=..., depth=..., location=...
    NEVER use "diameter1" or "diameter2" — they do NOT exist and raise TypeError!
19. Cylinder primitive: ALWAYS use radius=..., depth=..., location=...
    NEVER use "diameter" — it raises TypeError!
20. Sphere primitive: ALWAYS use radius=..., segments=..., ring_count=..., location=...
    NEVER use "diameter" — it raises TypeError!
21. View layer: ALWAYS use bpy.context.view_layer
    NEVER use "view_level" — it raises AttributeError!
22. Active object: use bpy.context.view_layer.objects.active = obj
23. Principled BSDF inputs: use "Specular IOR Level", "Subsurface Weight", "Transmission Weight", "Coat Weight", "Emission Color".
24. BMesh safety: If you modify a bmesh (add/delete verts or faces) and index into bm.verts[i] or bm.faces[i],
    you MUST call bm.verts.ensure_lookup_table() or bm.faces.ensure_lookup_table() immediately before indexing.
    To convert a BMesh to a Mesh, ALWAYS use `mesh = bpy.data.meshes.new('Name'); bm.to_mesh(mesh); bm.free()` — NEVER call `bpy.data.meshes.new_from_object(bm)`!
25. Assemble parts using primitives: Prefer composing complex objects (spaceships, robots, vehicles, statues, buildings) by combining multiple primitive meshes (cubes, cylinders, cones, spheres) transformed via location, rotation_euler, and scale. Keep code modular with loops/helpers (under ~180 lines) so it never truncates.

PERFORMANCE RULES (non-negotiable for headless execution):
- For single objects: 5-15 well-crafted parts. For large scenes (kingdoms, cities, forests): HONOR all counts requested by the user (e.g. 52 houses, 4 gardens, trees).
- For 20+ repeated items (houses, trees, flowers), share mesh data (`bpy.data.objects.new(name, shared_mesh)`) or build into a combined `bmesh` instead of calling `bpy.ops.object.transform_apply` or adding modifiers in a loop — this builds 100+ items in <0.2s!
- Subdivision levels: max 1 for subsurf modifiers (levels=1, render_levels=1)
- Cylinder/sphere vertex count: max 24-32 vertices (NOT 64 or 128)
- NO bpy.ops.boolean operations — extremely slow headless
- Scripts must complete execution within 20 seconds of CPU time

OUTPUT: Only Python code that creates the 3D mesh objects and applies materials. Nothing else.
"""

_USER_TEMPLATE = """\
Write a complete, standalone, photorealistic Blender 5.3 scene script for: {object_description}

Requirements:
- Multi-part detailed bmesh/procedural hero geometry (honor every requested element and count)
- Full custom environment, sky/world shader, and scene-matched lighting (NO generic studio box lights)
- Custom camera assigned to `bpy.context.scene.camera` with clean hero framing and generous clip_end
- PBR materials via create_pbr_material() (4-tuple RGBA) and assign_material(obj, mat)
- Position terrain/base near Z=0 and build upward; use shared mesh datablocks for repeated props
- Set `scene.view_settings.view_transform = 'AgX'` (wrapped in try/except)
- Output ONLY raw Python code. Take the space you need for high craft and accurate proportions.
"""

_ANIM_AI_SYSTEM_PROMPT = """\
You are an expert Blender 5.3 Python (bpy/bmesh) cinematic animation programmer and look-dev director.
You own the ENTIRE scene: hero multi-part geometry, terrain/environment, world/sky, bounded volumetric fog, custom lighting (sun/god rays/rim), camera rig & tracking, materials, animation keyframes, and color grading.

RULES — STRICT Blender 4.x / 5.3 API (Prevent crashes):
1. Use `scene = bpy.context.scene` and `scene.frame_set(frame)` when keyframing.
2. Keyframe objects with `obj.keyframe_insert(data_path="location", frame=frame)` (and `rotation_euler` / `scale`).
3. For face deletion, use `bmesh.ops.delete(bm, geom=faces, context='FACES_ONLY')`.
4. NEVER call `bpy.ops.wm.read_factory_settings()` or `bpy.ops.wm.save_as_mainfile()`.
5. NEVER import os, subprocess, sys, shutil, socket, or call eval/exec/open.
6. Build your OWN custom lighting (SUN/SPOT/AREA suited to the mood — NO default box lights) and your OWN camera assigned to `scene.camera` (with `clip_end = 1000.0` for wide outdoor scenes).
7. Frame the hero subject prominently in the CENTER of the camera view across the whole animation (use a `TRACK_TO` constraint or computed look-at rotation pointing directly at the hero's center — never clip the hero at the frame edge!).
8. Keep volumetric fog subtle (`Density = 0.002..0.008`, `Anisotropy = 0.5..0.75`) so silhouettes and mountains stay sharp and dramatic, never washed-out grey!
9. `create_pbr_material(...)`, `assign_material(obj, mat)`, `insert_kf(obj, frame, data_path)`, and `set_interpolation(obj, data_path, interp)` are already in scope. Always pass **4-tuple RGBA `(r, g, b, 1.0)`** for colors!
10. NEVER access `.action.fcurves` directly (removed in Blender 5.0 Slotted Actions); ALWAYS use `set_interpolation(obj, data_path, 'BEZIER'|'LINEAR')`.
11. In Blender 5.3+, `scene.node_tree` was removed — wrap any compositor glare/color balance code inside `if getattr(scene, "node_tree", None):` and `try/except`.
12. Set `scene.view_settings.view_transform = 'AgX'` (wrapped in `try/except`).
13. For `scene.ray_cast`, ALWAYS pass `bpy.context.evaluated_depsgraph_get()` as the 1st argument (NEVER `bpy.context.view_layer`).
14. `create_pbr_material` accepts `emission=` (NOT `emission_color=`), `coat=`, `subsurface=`, `transmission=`, `specular=`, `bump_scale=`, `bump_strength=`. Do NOT redefine `create_pbr_material`, `assign_material`, `insert_kf`, or `set_interpolation`.
15. Output ONLY raw Python code starting with `import`. NO markdown fences. NO intro text. NO explanations.
"""

_ANIM_AI_USER_TEMPLATE = """\
Write a complete, cinematic, standalone Blender 5.3 3D animation for: {description}

Animation runs at {fps} FPS, frames 1-{end_frame}.
Context already executed:
{context_code}

Requirements:
- Build detailed, recognizable multi-part procedural hero model(s) (NOT simple placeholder boxes/spheres!)
- Build the complete environment/terrain with noise displacement and shared-mesh instanced props
- Design dramatic custom lighting, world/sky, and subtle atmospheric fog (keep distant ridges clearly visible!)
- Create and animate a smooth camera assigned to `scene.camera` that tracks the hero cleanly CENTERED in frame
- Keyframe smooth motion (banking, pitching, camera chase, secondary motion) across frames 1-{end_frame}
- Apply rich PBR materials (`create_pbr_material` with 4-tuple RGBA) and emissive accents
- Use `set_interpolation(obj, "location", "BEZIER")` or `"LINEAR"`
- Output ONLY raw Python code (no `save_as_mainfile`).
"""

# ---------------------------------------------------------------------------
# Validation scaffold (prepended when running headless Blender check)
# ---------------------------------------------------------------------------

_VALIDATION_PREAMBLE = """\
import bpy, bmesh, math, random
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)

scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = 120
scene.render.fps = 24
# Provide a default Camera so scripts referencing bpy.data.objects['Camera'] or scene.camera validate cleanly
_val_cam_data = bpy.data.cameras.new("Camera")
_val_cam_obj = bpy.data.objects.new("Camera", _val_cam_data)
bpy.context.collection.objects.link(_val_cam_obj)
scene.camera = _val_cam_obj

def create_pbr_material(name, base_color, roughness=0.3, metallic=0.0, specular=0.5,
                        coat=0.0, coat_roughness=0.05, subsurface=0.0, transmission=0.0,
                        ior=1.45, emission=None, emission_strength=1.0,
                        bump_scale=0.0, bump_strength=0.1, emission_color=None,
                        alpha=1.0, **_extra):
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
    if getattr(bpy.app, "version", (4, 0, 0)) < (5, 0, 0) and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    if not bsdf:
        return mat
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
    _set(["Specular IOR Level","Specular"], specular)
    _set(["Subsurface Weight","Subsurface"], subsurface)
    _set("Coat Weight", coat)
    _set("Coat Roughness", coat_roughness)
    _set(["Transmission Weight","Transmission"], transmission)
    _set("IOR", ior)
    if emission:
        _set(["Emission Color","Emission"], emission)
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
        if data_path in fc.data_path:
            for kp in fc.keyframe_points:
                kp.interpolation = interp

# ── AI GENERATED CODE BELOW ──
"""


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _strip_fences(code: str) -> str:
    """Extract Python code cleanly even when wrapped in markdown fences or intro prose."""
    text = code.strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    cleaned = "\n".join(lines).strip()
    try:
        ast.parse(cleaned)
        return cleaned
    except SyntaxError:
        c_lines = cleaned.splitlines()
        for idx, ln in enumerate(c_lines):
            st = ln.strip()
            if st.startswith(("import ", "from ", "def ", "class ", "#", "bpy.", "scene ")):
                candidate = "\n".join(c_lines[idx:]).strip()
                try:
                    ast.parse(candidate)
                    return candidate
                except SyntaxError:
                    pass
    return cleaned


def _call_groq(system_prompt: str, user_msg: str, model: str) -> str:
    """Call Groq REST API; return raw text content. Raises on failure."""
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {cfg.groq.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": 8192,
        "temperature": 0.3,
    }
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(url, json=payload, headers=headers)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def _call_openrouter(system_prompt: str, user_msg: str) -> str:
    """Call OpenRouter as secondary fallback. Raises on failure."""
    base = cfg.openrouter.base_url.rstrip("/")
    url = f"{base}/chat/completions"
    headers = {
        "Authorization": f"Bearer {cfg.openrouter.api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/ice-ai",
        "X-Title": "ICE AI",
    }
    payload = {
        "model": "meta-llama/llama-3.3-70b-instruct",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": 8192,
        "temperature": 0.3,
    }
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(url, json=payload, headers=headers)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def _call_gemini(system_prompt: str, user_msg: str) -> str:
    """Call Google Gemini REST API as tertiary fallback. Raises on failure."""
    if not cfg.gemini.api_key:
        raise ValueError("No Gemini API key")
    model = getattr(cfg.gemini, "model", "gemini-2.0-flash") or "gemini-2.0-flash"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={cfg.gemini.api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": f"{system_prompt}\n\nTask instruction:\n{user_msg}"}
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.25,
            "maxOutputTokens": 16384,
        },
    }
    with httpx.Client(timeout=90.0) as client:
        resp = client.post(url, json=payload)
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


def _validate_blender_code(code: str) -> tuple[bool, str]:
    """
    Validate generated code via AST safety check first, then run headlessly in Blender.
    Returns (is_valid, error_message).
    If Blender is not found, returns (True, "blender_not_found") when AST is valid.
    """
    is_safe, violations = validate_blender_ast(code, allow_save=False)
    if not is_safe:
        return False, "AST validation failed: " + "; ".join(violations)

    blender_exe = _find_blender()
    if not blender_exe:
        logger.warning("[Blender AI] Blender executable not found — skipping subprocess validation")
        return True, "blender_not_found"

    full_script = _VALIDATION_PREAMBLE + code

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(full_script)
        tmp_path = tmp.name

    try:
        result = subprocess.run(
            [blender_exe, "-b", "--python-exit-code", "1", "-P", tmp_path],
            capture_output=True,
            text=True,
            timeout=60,
        )
        stderr = result.stderr or ""
        stdout = result.stdout or ""
        combined = stderr + stdout

        if result.returncode != 0 or "Traceback" in combined or "ERROR" in combined:
            lines = combined.splitlines()
            tb_idx = max((i for i, ln in enumerate(lines) if "Traceback" in ln), default=-1)
            if tb_idx >= 0:
                error_text = "\n".join(lines[tb_idx : tb_idx + 45])[-1800:]
            else:
                error_text = "\n".join(lines[-25:])[-1800:]
            return False, error_text

        return True, ""
    except subprocess.TimeoutExpired:
        return False, "Blender validation timed out after 60s"
    except Exception as exc:
        return False, f"Validation subprocess error: {exc}"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _call_ollama_blender(system_prompt: str, user_msg: str) -> str:
    """Call local dedicated Ollama Blender specialist model (`ice-blender`)."""
    base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    model = os.environ.get("ICE_BLENDER_MODEL", "ice-blender").strip() or "ice-blender"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 1536},
    }
    resp = httpx.post(
        f"{base}/api/chat",
        json=payload,
        timeout=httpx.Timeout(connect=1.5, read=240.0, write=10.0, pool=5.0),
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def _try_local_ice_blender(system_prompt: str, user_msg: str) -> Optional[str]:
    try:
        logger.debug("[Blender AI] Trying local dedicated model: ice-blender")
        raw = _call_ollama_blender(system_prompt, user_msg)
        code = _strip_fences(raw)
        if len(code) > 80:
            logger.debug(f"[Blender AI] Local ice-blender returned {len(code)} chars")
            return code
    except Exception as exc:
        logger.debug(f"[Blender AI] Local ice-blender unavailable ({exc!r})")
    return None


def _fetch_code_from_ai(system_prompt: str, user_msg: str) -> Optional[str]:
    """
    Use Groq -> Gemini -> OpenRouter (~5s) by default, with local `ice-blender`
    (Ollama) as offline fallback — or try `ice-blender` first when
    ICE_BLENDER_PREFER_LOCAL=1 is set.
    """
    prefer_local = os.environ.get("ICE_BLENDER_PREFER_LOCAL", "").strip().lower() in ("1", "true", "yes")
    if prefer_local:
        local_code = _try_local_ice_blender(system_prompt, user_msg)
        if local_code:
            return local_code
    for model in _GROQ_MODELS:
        try:
            logger.debug(f"[Blender AI] Trying Groq model: {model}")
            raw = _call_groq(system_prompt, user_msg, model)
            code = _strip_fences(raw)
            logger.debug(f"[Blender AI] Groq {model} returned {len(code)} chars")
            return code
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            logger.warning(f"[Blender AI] Groq {model} HTTP {status} — trying next")
            if status in (401, 403):
                logger.warning("[Blender AI] Groq auth failed — switching to fallback")
                break
            continue
        except Exception as exc:
            logger.warning(f"[Blender AI] Groq {model} error: {exc!r} — trying next")
            continue

    try:
        if cfg.gemini.api_key:
            logger.debug("[Blender AI] Trying Gemini fallback")
            raw = _call_gemini(system_prompt, user_msg)
            code = _strip_fences(raw)
            logger.debug(f"[Blender AI] Gemini returned {len(code)} chars")
            return code
    except Exception as exc:
        safe_err = re.sub(r"(?i)(key=)[A-Za-z0-9_-]+", r"\1[REDACTED]", repr(exc))
        safe_err = re.sub(r"AIza[A-Za-z0-9_-]{20,}", "[REDACTED]", safe_err)
        logger.warning(f"[Blender AI] Gemini failed: {safe_err} — trying OpenRouter")

    try:
        logger.debug("[Blender AI] Trying OpenRouter fallback")
        raw = _call_openrouter(system_prompt, user_msg)
        code = _strip_fences(raw)
        logger.debug(f"[Blender AI] OpenRouter returned {len(code)} chars")
        return code
    except Exception as exc:
        logger.error(f"[Blender AI] OpenRouter also failed: {exc!r}")

    if not prefer_local:
        return _try_local_ice_blender(system_prompt, user_msg)
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_blender_code_ai(object_description: str, max_attempts: int = 4) -> str:
    """
    Generate full standalone Blender 4.x/5.3 mesh/scene Python code via AI.

    Uses multi-pass self-repair (up to `max_attempts` attempts), feeding the previous
    script and exact Blender 5.3 traceback back to the AI until headless validation passes.
    """
    system_prompt = _SYSTEM_PROMPT
    try:
        from ice.skills_loader import SkillRegistry
        reg = SkillRegistry()
        matched = reg.match(f"blender 3d modeling procedural {object_description}", top_k=2)
        names = [s.name for s in matched]
        if "blender-3d-studio" not in names and "blender-3d-studio" in reg._skills:
            matched.insert(0, reg._skills["blender-3d-studio"])
        _fx_kws = ("fog", "glow", "bloom", "pbr", "lighting", "rim light", "golden-hour", "golden hour",
                   "atmosphere", "atmospheric", "volumetric", "refraction", "reflection", "sss",
                   "subsurface", "color grad", "colour grad", "afterburner", "cinematic", "mist", "water", "glass")
        if any(k in object_description.lower() for k in _fx_kws) and "blender-lookdev-fx" in reg._skills:
            if not any(s.name == "blender-lookdev-fx" for s in matched):
                matched.append(reg._skills["blender-lookdev-fx"])
        matched = [s for s in matched if s.name in ("blender-3d-studio", "blender-lookdev-fx")][:2]
        if matched:
            skill_ctx = "\n\n".join(f"[ACTIVE SKILL: {s.name}]\n{s.body}" for s in matched)
            system_prompt = f"{system_prompt}\n\n{skill_ctx}"
            logger.debug(f"[Blender AI] Active skills: {[s.name for s in matched]}")
    except Exception:
        pass
    user_msg = _USER_TEMPLATE.format(object_description=object_description)
    last_err = ""
    last_code = ""

    for attempt in range(1, max(1, max_attempts) + 1):
        logger.info(f"[Blender AI] Attempt {attempt}/{max_attempts} for: {object_description!r}")
        if attempt == 1 or not last_code:
            prompt_in = user_msg
        else:
            prompt_in = (
                f"FIX THIS BLENDER 5.3 SCRIPT (attempt {attempt}/{max_attempts}) — keep all geometry/lighting/detail intact, "
                f"fix ONLY the bug(s) shown in the traceback.\n\n"
                f"BLENDER 5.3 TRACEBACK:\n{last_err[:1500]}\n\n"
                f"KEY RULES: noise.turbulence(Vector, int_octaves, bool_hard) positional only; "
                f"never mat.transmission (use bsdf.inputs['Transmission Weight']); 4-tuple RGBA colors; "
                f"guard scene.node_tree.\n\n"
                f"PREVIOUS SCRIPT:\n{last_code[:18000]}\n\n"
                f"Output ONLY the complete fixed Python script (no markdown fences)."
            )
        code = _fetch_code_from_ai(system_prompt, prompt_in)
        if not code:
            last_err = "All AI providers failed to return code"
            continue

        code = sanitize_blender_code(code, allow_save=False, strict=False)
        logger.info(f"[Blender AI] Sanitized code ({len(code)} chars); validating...")
        is_valid, err = _validate_blender_code(code)
        if is_valid:
            if err != "blender_not_found":
                logger.success(f"[Blender AI] Code validated on attempt {attempt}/{max_attempts}")
            return code
        last_err = err
        if not last_code or len(code) >= max(1500, int(len(last_code) * 0.5)):
            last_code = code
        logger.warning(f"[Blender AI] Attempt {attempt} validation failed: {err[:1200]}")

    raise RuntimeError(f"AI generated code failed Blender validation after {max_attempts} attempts: {last_err[:500]}")


def generate_blender_animation_ai(
    description: str,
    fps: int = 24,
    end_frame: int = 96,
    context_code: str = "",
    max_attempts: int = 4,
) -> str:
    """
    Generate full standalone Blender 4.x/5.3 cinematic animation code via AI.

    Uses multi-pass self-repair (up to `max_attempts` attempts), feeding the previous
    script and exact Blender 5.3 traceback back to the AI until headless validation passes.
    """
    user_msg = _ANIM_AI_USER_TEMPLATE.format(
        description=description,
        fps=fps,
        end_frame=end_frame,
        context_code=context_code or "(clean empty scene — build your own world, lighting, camera, and hero)",
    )
    anim_sys = _ANIM_AI_SYSTEM_PROMPT
    try:
        from ice.skills_loader import SkillRegistry
        reg = SkillRegistry()
        matched = reg.match(f"blender 3d animation {description}", top_k=2)
        names = [s.name for s in matched]
        if "blender-3d-studio" not in names and "blender-3d-studio" in reg._skills:
            matched.insert(0, reg._skills["blender-3d-studio"])
        _fx_kws = ("fog", "glow", "bloom", "pbr", "lighting", "rim light", "golden-hour", "golden hour",
                   "atmosphere", "atmospheric", "volumetric", "refraction", "reflection", "sss",
                   "subsurface", "color grad", "colour grad", "afterburner", "cinematic", "mist", "water", "glass")
        if any(k in description.lower() for k in _fx_kws) and "blender-lookdev-fx" in reg._skills:
            if not any(s.name == "blender-lookdev-fx" for s in matched):
                matched.append(reg._skills["blender-lookdev-fx"])
        matched = [s for s in matched if s.name in ("blender-3d-studio", "blender-lookdev-fx")][:2]
        if matched:
            skill_ctx = "\n\n".join(f"[ACTIVE SKILL: {s.name}]\n{s.body}" for s in matched)
            anim_sys = f"{anim_sys}\n\n{skill_ctx}"
            logger.debug(f"[BlenderAnim AI] Active skills: {[s.name for s in matched]}")
    except Exception:
        pass

    last_err = ""
    last_code = ""
    for attempt in range(1, max(1, max_attempts) + 1):
        logger.info(f"[BlenderAnim AI] Attempt {attempt}/{max_attempts} for: {description!r}")
        if attempt == 1 or not last_code:
            prompt_in = user_msg
        else:
            prompt_in = (
                f"FIX THIS BLENDER 5.3 ANIMATION SCRIPT (attempt {attempt}/{max_attempts}) — keep all hero geometry, "
                f"terrain, lighting, camera tracking, and keyframes intact; fix ONLY the bug(s) in the traceback.\n\n"
                f"BLENDER 5.3 TRACEBACK:\n{last_err[:1500]}\n\n"
                f"KEY RULES: noise.turbulence(Vector, int_octaves, bool_hard) positional only; "
                f"scene.ray_cast(bpy.context.evaluated_depsgraph_get(), origin, dir); "
                f"fog volume material MUST have Surface UNCONNECTED (only VolumeScatter -> Volume); "
                f"cylinders/cones default along Z (rotate X=-90 for +Y forward); "
                f"never mat.transmission (use bsdf.inputs['Transmission Weight']); 4-tuple RGBA colors; "
                f"set_interpolation(obj, data_path, 'BEZIER'|'LINEAR'); guard scene.node_tree.\n\n"
                f"PREVIOUS SCRIPT:\n{last_code[:18000]}\n\n"
                f"Output ONLY the complete fixed Python script (no markdown fences)."
            )
        code = _fetch_code_from_ai(anim_sys, prompt_in)
        if not code:
            last_err = "All AI providers failed to return animation code"
            continue

        code = sanitize_blender_code(code, allow_save=False, strict=False)
        is_valid, err = _validate_blender_code(code)
        if is_valid:
            if err != "blender_not_found":
                logger.success(f"[BlenderAnim AI] Animation code validated on attempt {attempt}/{max_attempts}")
            return code
        last_err = err
        if not last_code or len(code) >= max(1500, int(len(last_code) * 0.5)):
            last_code = code
        logger.warning(f"[BlenderAnim AI] Attempt {attempt} validation failed: {err[:1200]}")

    raise RuntimeError(f"AI animation code failed validation after {max_attempts} attempts: {last_err[:500]}")
