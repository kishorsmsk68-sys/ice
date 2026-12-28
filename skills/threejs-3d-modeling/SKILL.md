---
name: threejs-3d-modeling
description: Build optimized, PBR-lit interactive 3D scenes and web models in Three.js with grounding, instancing, sky domes, and animation mixers.
---

# Three.js 3D Modeling & Scene Setup Skill
Inspired by `gamedev-skills/awesome-gamedev-agent-skills` (`threejs-scene-setup`, `threejs-materials-lighting`) and `MengTo/Skills` (`optimize-threejs-games`).

## Rules
1. **Scene setup:** PerspectiveCamera with sensible `near`/`far`, OrbitControls with damping + polar clamp, responsive resize handler, and `pixelRatio` capped at `Math.min(window.devicePixelRatio, 2)`.
2. **Materials & lighting:** HemisphereLight + directional key sun (shadow-casting) + subtle rim/fill; procedural canvas PBR textures (`roughness`, `metalness`, `bumpMap`); ACESFilmicToneMapping.
3. **Grounding & collision:** Place every prop/building strictly on terrain height (`y = groundY`) with bounding-box overlap checks before spawning.
4. **Performance:** Use `THREE.InstancedMesh` for repeated trees, rocks, lanterns, and grass; dispose temporary geometries/textures; avoid creating vectors/materials inside the `requestAnimationFrame` loop.
5. **Animation:** Drive glTF clips through `THREE.AnimationMixer` with clamped delta time.
