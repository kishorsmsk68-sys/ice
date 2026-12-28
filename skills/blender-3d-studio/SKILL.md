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
- **BMesh lifecycle:** Build in `bm = bmesh.new()`, call `bm.verts.ensure_lookup_table()` before indexing, then `bm.to_mesh(mesh); bm.free(); mesh.update()`.
- **Silhouette first:** Build multi-part geometry (base, body, trim, bevels, accents) with realistic proportions and ground objects at `z = 0`.
- **Noise displacement:** Displace terrain/rocks/water/organic meshes using `mathutils.noise.noise(...)` or `turbulence_vector(...)` on `bm.verts`, or attach a `DISPLACE` modifier with a `CLOUDS`/`VORONOI` texture, then recalculate normals (`bmesh.ops.recalc_face_normals`).
- **Instancing (fast low-RAM scenes):** Reuse a single mesh datablock (`obj = bpy.data.objects.new(name, shared_mesh)`) for repeated trees, pillars, tiles, foliage, rocks, and debris instead of duplicating mesh data.
- **API compatibility (Blender 4.x / 5.3):**
  - Use `radius`, `radius1`, `radius2` (never `diameter*`).
  - Use `bpy.context.view_layer` (never `view_level`).
  - Use `links.new(...)` (never `links.link(...)`).
  - Use Principled BSDF sockets: `Specular IOR Level`, `Subsurface Weight`, `Transmission Weight`, `Coat Weight`, `Emission Color`, `Emission Strength`.
- **Animation:** Keyframe across `1..end_frame` and use `set_interpolation(obj, data_path, 'BEZIER')` (never touch `action.fcurves` directly on Blender 5.x slotted actions).
