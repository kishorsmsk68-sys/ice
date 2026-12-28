---
name: blender-3d-studio
description: Create 3D models, kingdoms, islands, scenes, animations, procedural modeling, bmesh, noise displacement, instancing, CAD parts, or Godot games via AI-generated Blender code, Three.js, Sculta, or Godot.
---

# 3D Studio & Blender Procedural Modeling Skill
Inspired by `arjun988/blender-skills`, `digitalkeed/blender-agent-skills`, and `dcc-mcp/dcc-mcp-blender`.

## Routing
1. Default interactive worlds and previews to Three.js WebGL (`threejs_studio.py`).
2. Route CAD/mechanical/watertight parts to Sculta (`.glb`).
3. Generate **AI-written** `bpy`/`bmesh` code for all Blender 3D models & animations (static templates are offline fallback only).

## Procedural Modeling, Noise Displacement & Instancing (`bpy` / `bmesh`)
- **Imports:** Use `import bpy`, `import bmesh`, `import math`, `import mathutils` when needed. Never import `os`, `subprocess`, `sys`, or call `open`/`eval`/`exec`.
- **BMesh lifecycle:** Build in `bm = bmesh.new()`, call `bm.verts.ensure_lookup_table()` before indexing, then `bm.to_mesh(mesh); bm.free(); mesh.update()`. Do NOT call `bm.faces.new(reversed(v))` on an existing face — use `bmesh.ops.recalc_face_normals(bm, faces=bm.faces)`. `bpy.ops.mesh.primitive_*_add` auto-links to `bpy.context.collection`.
- **Silhouette first:** Build multi-part geometry (base, body, trim, bevels, accents) with realistic proportions and ground objects at `z = 0`.
- **Primitive axis convention (CRITICAL):** `primitive_cylinder_add` and `primitive_cone_add` align along the **Z-axis** (`z = -depth/2 .. +depth/2`), NOT Y! For forward-facing vehicles/jets/missiles traveling along `+Y`, rotate `rotation_euler = (math.radians(-90), 0, 0)` (or build via `bmesh` directly along `+Y`!). Keep nose/canopy toward `+Y`, tail/exhaust/afterburner attached flush at `-Y` (exact matching offset, never detached!). Give wings and tail fins real 3D thickness (scaled/extruded cubes or airfoils, never 0-thickness planes!). Use readable PBR albedos (e.g. gunmetal `(0.32, 0.38, 0.46, 1.0)`, `Metallic = 0.85`, `Roughness = 0.28` — never `(0.05, 0.05, 0.07)` pitch black!).
- **Noise displacement:** Use exact Blender 5.3 **positional** signatures:
  - `mathutils.noise.noise(Vector((x, y, z)))` -> float
  - `mathutils.noise.turbulence(Vector((x, y, z)), octaves_int, hard_bool)` (e.g. `noise.turbulence(Vector((x, y, 0.0)), 4, False)` — NO keyword args, `octaves` must be `int`, 3rd arg must be `bool`!)
  - `mathutils.noise.fractal(Vector((x, y, z)), 1.0, 2.0, 4.0)` (H, lacunarity, octaves)
  - Never set `mat.transmission` directly — always set `bsdf.inputs["Transmission Weight"].default_value` (or pass `transmission=...` to `create_pbr_material`).
  - For raycasts: `scene.ray_cast(bpy.context.evaluated_depsgraph_get(), origin, direction)` (NEVER pass `view_layer`).
  - Always recalculate normals (`bmesh.ops.recalc_face_normals(bm, faces=bm.faces)`).
- **Instancing (fast low-RAM scenes):** Reuse a single mesh datablock (`obj = bpy.data.objects.new(name, shared_mesh)`) for repeated trees, pillars, tiles, foliage, rocks, and debris instead of duplicating mesh data.
- **API compatibility (Blender 4.x / 5.3):**
  - Use `radius`, `radius1`, `radius2` (never `diameter*`).
  - Use `bpy.context.view_layer` (never `view_level`).
  - Use `links.new(...)` (never `links.link(...)`).
  - Use Principled BSDF sockets: `Specular IOR Level`, `Subsurface Weight`, `Transmission Weight`, `Coat Weight`, `Emission Color`, `Emission Strength`.
- **Animation:** Keyframe across `1..end_frame` and use `set_interpolation(obj, data_path, 'BEZIER')` (never touch `action.fcurves` directly on Blender 5.x slotted actions).
