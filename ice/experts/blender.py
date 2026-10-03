"""
ice/experts/blender.py
──────────────────────
Expert module for Blender 3D.
"""

BLENDER_EXPERT_PROMPT = """
### EXPERT MODE: BLENDER 3D DETECTED ###
You are operating inside Blender. DO NOT try to click on 3D objects using element_ids, as they do not have bounding boxes.
Instead, use Blender's native keyboard shortcuts via the `hotkey` action to perform 3D modeling tasks.

BLENDER CHEAT SHEET:
- Add an object: `hotkey(["shift", "a"])` -> `type(text="cube", enter=True)` or just navigate the menu.
- Move/Grab: `hotkey(["g"])` then optionally `type("x", enter=False)` or `type("y")` or `type("z")` to lock to an axis, then type a number and press Enter. Example to move up by 2: `type("g z 2", enter=True)`.
- Scale: `hotkey(["s"])` then type axis and amount. Example: `type("s x 0.5", enter=True)`.
- Rotate: `hotkey(["r"])` then type axis and amount. Example: `type("r z 90", enter=True)`.
- Delete: `hotkey(["x", "enter"])`.
- Select all: `hotkey(["a"])`.
- Deselect all: `hotkey(["alt", "a"])`.
- Switch to Edit Mode: `hotkey(["tab"])`.
- Switch to Object Mode: `hotkey(["tab"])` again.

STRATEGY FOR CREATIVE GOALS:
1. Break down the modeling task into primitive shapes (Cubes, Cylinders, Spheres).
2. For each part, add the primitive (`Shift+A`), scale it (`S`), and move it into position (`G`).
3. Since you are in a continuous goal loop, execute one macro per step.
4. If you need to click a specific UI panel (like Modifiers or Materials), use `click(element_id)`.
"""
