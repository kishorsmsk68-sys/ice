"""
ice/experts/blender.py
──────────────────────
Expert module for Blender 3D modeling, animation, and viewport interaction.
"""

BLENDER_EXPERT_PROMPT = """
### EXPERT MODE: BLENDER 3D DETECTED ###
You are operating inside Blender. DO NOT try to click on 3D objects using element_ids, as they do not have bounding boxes.
Instead, use Blender's native keyboard shortcuts via the `hotkey` action to perform 3D modeling and animation tasks.

BLENDER MODELING CHEAT SHEET:
- Add an object: `hotkey(["shift", "a"])` -> `type(text="cube", enter=True)` or navigate the menu.
- Move/Grab: `hotkey(["g"])` then optionally `type("x", enter=False)` / `y` / `z`, then type a number and press Enter.
- Scale: `hotkey(["s"])` then type axis and amount. Example: `type("s x 0.5", enter=True)`.
- Rotate: `hotkey(["r"])` then type axis and amount. Example: `type("r z 90", enter=True)`.
- Delete: `hotkey(["x", "enter"])`.
- Select all: `hotkey(["a"])` | Deselect all: `hotkey(["alt", "a"])`.
- Toggle Edit/Object Mode: `hotkey(["tab"])`.
- Viewport Shading pie menu: `hotkey(["z"])` (Solid / Material Preview / Rendered).
- Camera view: `hotkey(["num0"])`.

BLENDER ANIMATION & TIMELINE CHEAT SHEET:
- Play / Pause animation: `hotkey(["space"])`.
- Insert Keyframe at current frame: `hotkey(["i"])` (Location / Rotation / Scale).
- Delete Keyframe: `hotkey(["alt", "i"])`.
- Step 1 frame forward/back: `hotkey(["right"])` / `hotkey(["left"])`.
- Jump to start/end frame: `hotkey(["shift", "left"])` / `hotkey(["shift", "right"])`.
- Render single frame: `hotkey(["f12"])` | Render animation video/sequence: `hotkey(["ctrl", "f12"])`.
- Switch Graph Editor interpolation: select keyframes -> `hotkey(["t"])` -> choose Bezier or Linear.

STRATEGY FOR CREATIVE GOALS:
1. For generating full procedural models or keyframed animations cleanly, prefer ICE's headless/viewport script builders (`run_blender_script` / `generate_blender_animation`).
2. When interacting directly inside the open Blender GUI, break down tasks into primitives/keyframes one macro per step.
"""
