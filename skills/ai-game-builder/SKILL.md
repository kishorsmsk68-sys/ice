---
name: ai-game-builder
description: Build playable, polished HTML5 Canvas, 2D arcade, and Three.js browser games using AI codegen with delta-time loop, collision, audio, juice, and offline validation.
---

# AI Game Builder Skill
Inspired by `majidmanzarpour/threejs-game-skills`, `gamedev-skills/awesome-gamedev-agent-skills`, and `MengTo/Skills`.

## Core Architecture (Every Game)
1. **Single self-contained HTML file** — zero external CDNs, zero `<script src="http...">`, zero external images/audio.
2. **Clamped delta-time loop** — use `requestAnimationFrame` with `const dt = Math.min((now - last) / 1000, 0.05)` so physics stays stable across refresh rates.
3. **Explicit state machine** — `START` -> `PLAYING` -> `GAME_OVER` with clean state reset and instant `[Enter]` / `[Space]` / click restart.
4. **Input ergonomics** — support Arrow keys + WASD + Space (and pointer/mouse where natural); call `e.preventDefault()` on arrow/space keys.
5. **Gameplay & enemy systems** — distinct silhouettes, escalating wave/difficulty pacing, reliable AABB or circle collision, invincible brief grace window on hit.
6. **Game feel & juice** — subtle screen shake, hit particles/sparks, crisp floating score popups, smooth background parallax/starfield, and optional Web Audio API SFX wrapped in `try/catch` (unlocked on first gesture).
7. **Responsive canvas & HUD** — crisp dark theme, clear Score / High Score (`localStorage` wrapped in `try/catch`) / Lives / Level HUD, centered start & game-over overlays.
8. **QA before output** — valid ES6 JavaScript, no undeclared variables, no infinite loops, no memory leaks in particle/bullet arrays (cull off-screen entities every tick).
