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
- Add a bounded volume cube covering the scene (preferred over unbounded world volume so distant lights don't turn black) with a `ShaderNodeVolumeScatter` (`Density = 0.004..0.025`, `Anisotropy = 0.5..0.75`) linked to `Material Output.inputs["Volume"]`.
- Pair with a strong directional `SUN` or narrow-angle `SPOT` key light + cooler rim light to produce crisp god rays.

## 5. Emissive Bloom (Blender 4.2+ / 5.3 Compositor)
- Legacy EEVEE `use_bloom` was removed in Blender 4.2+/5.x. Drive glowing parts via `Emission Color` + `Emission Strength = 4.0..20.0`, and enable the compositor with `CompositorNodeGlare` (`glare_type = 'FOG_GLOW'`, `threshold = 1.0`, `mix = 0.0`, `size = 7`) — guard socket/property names with `try/except`.

## 6. Color Grading (AgX + Color Balance)
- Set `scene.view_settings.view_transform = 'AgX'` (fallback `'Filmic'`), `look = 'AgX - Medium High Contrast'` (wrapped in `try/except`), `exposure = 0.0..0.4`, `gamma = 1.0`.
- For cinematic tinting, add a compositor `CompositorNodeColorBalance` node (subtle cool shadows / warm highlights via `lift`, `gamma`, `gain` 3-tuples, wrapped in `try/except`).
