---
name: blender-lookdev-fx
description: Blender PBR materials, subsurface scattering, water refraction, planar reflection, volumetric fog, volumetric light, emissive bloom, glare compositor, and AgX color grading.
---

# Blender Look-Dev, Shaders, Atmosphere & Color Grading Skill
Use alongside `blender-3d-studio` whenever a 3D prompt calls for realism, water, glass, fog, glow, lighting mood, or cinematic color grading.

## 1. Procedural PBR Materials
- Build shader graphs on `mat.node_tree` with `Principled BSDF` + `ShaderNodeTexNoise` / `ShaderNodeTexVoronoi` / `ShaderNodeValToRGB` (ColorRamp) driving `Base Color`, `Roughness`, and `ShaderNodeBump` -> `Normal` (keep `Bump.Strength` in `0.05..0.35`).
- Set metallic/dielectric contrast cleanly (`Metallic = 1.0` for metals, `0.0` for stone/wood/skin/ceramic).

## 2. Subsurface Scattering (SSS)
- For skin, wax, jade, marble, leaves, or petals: set `bsdf.inputs["Subsurface Weight"].default_value = 0.2..0.6` and `Subsurface Scale = 0.02..0.1` (wrap optional `Subsurface Radius` in `try/except`).

## 3. Water Refraction & Planar Reflection
- Water / glass material: `Transmission Weight = 0.9..1.0`, `IOR = 1.333` (water) or `1.45..1.52` (glass), `Roughness = 0.02..0.08`, subtle layered `Noise` -> `Bump` ripples.
- Planar reflection: use a flat reflective surface (`Roughness <= 0.05`, `Coat Weight = 0.5..1.0`), or enable raytraced screen reflections safely (guard EEVEE/Cycles attributes with `hasattr` / `try/except`).

## 4. Volumetric Fog & Volumetric Light (God Rays)
- **CRITICAL (never trap camera in an opaque box!):** Do **NOT** use `create_pbr_material()` for a fog volume cube! Create a fresh material (`mat = bpy.data.materials.new("FogVolume")`), clear its nodes (`nodes.clear()`), add ONLY `ShaderNodeOutputMaterial` + `ShaderNodeVolumeScatter` (`Color = (0.78, 0.84, 0.92, 1.0)`, `Density = 0.002..0.008`, `Anisotropy = 0.55..0.75`), and connect ONLY `Volume` (leave `Surface` completely **UNCONNECTED**!).
- Pair with a strong directional `SUN` (`energy = 4.0..8.0`, warm golden-hour `(1.0, 0.78, 0.52)`) + cool sky rim/world light so silhouettes gleam and distant mountains stay sharp.

## 4b. World Sky Shader (Never Leave Background Flat Grey/Black)
- Configure `scene.world` nodes (`ShaderNodeTexCoord -> SeparateXYZ(Z) -> ColorRamp -> Background -> World Output`) with a bright horizon-to-zenith gradient (e.g. golden-hour warm amber `(1.0, 0.62, 0.34, 1.0)` horizon to cool twilight blue `(0.14, 0.25, 0.48, 1.0)` zenith, `Strength = 1.2..2.2`) so metallic PBR surfaces reflect real sky and dark objects never vanish into black silhouettes.

## 5. Emissive Bloom (Blender 4.2+ / 5.3 Safe)
- Legacy EEVEE `use_bloom` was removed in Blender 4.2+/5.x, and `scene.node_tree` was removed in Blender 5.3 (`scene.compositing_node_group` replaced it).
- Drive glowing parts via `Emission Color` (**4-tuple RGBA** `(r, g, b, 1.0)`) + `Emission Strength = 4.0..20.0`.
- Only configure `CompositorNodeGlare` (`glare_type = 'FOG_GLOW'`, `threshold = 1.0`, `mix = 0.0`, `size = 7`) inside a `try/except` guarding `nt = getattr(scene, "node_tree", None)` so Blender 5.3 never crashes.

## 6. Color Grading (AgX + Camera Safety)
- Always pass **4-tuple RGBA `(r, g, b, 1.0)`** for `Base Color`, `Emission Color`, and tints (never 3-tuples!).
- Never assume `bpy.data.objects["Camera"]` exists — use `scene.camera` or create a new camera object.
- Set `scene.view_settings.view_transform = 'AgX'` (fallback `'Filmic'`), `look = 'AgX - Medium High Contrast'` (wrapped in `try/except`), `exposure = 0.0..0.4`, `gamma = 1.0`.
- For compositor `CompositorNodeColorBalance`, wrap inside `try/except` and guard `getattr(scene, "node_tree", None)`.
