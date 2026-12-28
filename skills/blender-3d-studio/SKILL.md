---
name: blender-3d-studio
description: Create 3D models, kingdoms, islands, scenes, animations, CAD parts, or Godot games via AI-generated Blender bpy/bmesh code, Three.js, Sculta, or Godot.
---

# 3D Studio & Blender Procedural Modeling Skill
Inspired by `arjun988/blender-skills`, `digitalkeed/blender-agent-skills`, and `dcc-mcp/dcc-mcp-blender`.

## Routing
1. Default interactive worlds and previews to Three.js WebGL (`threejs_studio.py`).
2. Route CAD/mechanical/watertight parts to Sculta (`.glb`).
3. Generate **AI-written** `bpy`/`bmesh` code for all Blender 3D models & animations (static templates are offline fallback only).

## Blender 4.x / 5.3 Procedural `bmesh` Rules
- **Imports:** Always use `import bpy`, `import bmesh`, `import math`, `import mathutils` when needed. Never import `os`, `subprocess`, `sys`, or call `open`/`eval`/`exec`.
- **BMesh lifecycle:** Build geometry in `bm = bmesh.new()`, call `bm.verts.ensure_lookup_table()` before indexing, write back with `bm.to_mesh(mesh); bm.free(); mesh.update()`.
- **Silhouette first:** Compose recognizable multi-part geometry (base/body/details/trim/accents) with realistic proportions, bevels, and grounding on `z = 0`.
- **API compatibility:**
  - Use `radius`, `radius1`, `radius2` (never `diameter`, `diameter1`, `diameter2`).
  - Use `bpy.context.view_layer` (never `view_level`).
  - Use `links.new(...)` (never `links.link(...)`).
  - Use Principled BSDF 4.x/5.3 sockets: `Specular IOR Level`, `Subsurface Weight`, `Transmission Weight`, `Coat Weight`, `Emission Color`.
- **Lighting & framing:** 3-point studio lighting + PBR materials (`create_pbr_material`, `assign_material`) + camera framed to cover the full bounding box.
- **Animation:** Keyframe explicitly across `1..end_frame` and use `set_interpolation(obj, data_path, 'BEZIER')` (never access `action.fcurves` directly on Blender 5.x slotted actions).
