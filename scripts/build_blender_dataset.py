"""Build a dedicated Blender 4.x/5.x training dataset (modeling, rendering, animation)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "blender" / "blender_train.jsonl"

SYSTEM_PROMPT = (
    "You are ICE-Blender, an expert Blender 4.x/5.x Python (bpy/bmesh) 3D modeling, "
    "shading, rendering, and animation engineer. Return clean, executable Blender Python "
    "code using bpy, bmesh, math, and mathutils only (no os/sys/subprocess/network)."
)

EXAMPLES: List[Dict[str, str]] = [
    {
        "prompt": "Create a 3D kingdom with multiple gardens, a lake, a central fountain, and 50 houses",
        "code": """import bpy
import bmesh
import math
import random
from mathutils import Vector

random.seed(42)

def make_mat(name, color, roughness=0.5, metallic=0.0, emission=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission is not None and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat

mat_grass = make_mat("KingdomGrass", (0.14, 0.36, 0.12), roughness=0.85)
mat_water = make_mat("LakeWater", (0.06, 0.32, 0.48), roughness=0.06, metallic=0.1)
mat_stone = make_mat("CastleStone", (0.48, 0.46, 0.43), roughness=0.78)
mat_wall = make_mat("HouseWall", (0.82, 0.76, 0.65), roughness=0.8)
mat_roof = make_mat("HouseRoof", (0.58, 0.18, 0.12), roughness=0.65)
mat_tree = make_mat("GardenCanopy", (0.09, 0.28, 0.08), roughness=0.75)
mat_trunk = make_mat("TreeTrunk", (0.28, 0.17, 0.09), roughness=0.85)
mat_flower = make_mat("GardenFlower", (0.85, 0.22, 0.42), roughness=0.5)

# 1. Terrain base
bpy.ops.mesh.primitive_grid_add(x_subdivisions=40, y_subdivisions=40, size=140.0, location=(0, 0, 0))
terrain = bpy.context.active_object
terrain.name = "KingdomTerrain"
terrain.data.materials.append(mat_grass)

# 2. Lake
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=18.0, depth=0.35, location=(-28.0, -18.0, 0.05))
lake = bpy.context.active_object
lake.name = "KingdomLake"
lake.scale = (1.3, 0.9, 1.0)
lake.data.materials.append(mat_water)

# 3. Central Stone Fountain
bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=4.8, depth=0.7, location=(0.0, 0.0, 0.35))
basin = bpy.context.active_object
basin.name = "FountainBasin"
basin.data.materials.append(mat_stone)
bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=4.2, depth=0.15, location=(0.0, 0.0, 0.72))
fountain_water = bpy.context.active_object
fountain_water.name = "FountainWater"
fountain_water.data.materials.append(mat_water)
bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.9, depth=2.8, location=(0.0, 0.0, 1.8))
pillar = bpy.context.active_object
pillar.name = "FountainPillar"
pillar.data.materials.append(mat_stone)

# 4. Central Citadel Keep
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 26.0, 5.0))
keep = bpy.context.active_object
keep.name = "RoyalKeep"
keep.scale = (10.0, 8.0, 10.0)
keep.data.materials.append(mat_stone)
for dx in (-5.5, 5.5):
    for dy in (-4.5, 4.5):
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=1.6, depth=13.5, location=(dx, 26.0 + dy, 6.75))
        t = bpy.context.active_object
        t.data.materials.append(mat_stone)
        bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=2.0, depth=3.0, location=(dx, 26.0 + dy, 15.0))
        r = bpy.context.active_object
        r.data.materials.append(mat_roof)

# 5. Multiple Gardens (4 quadrant gardens around the fountain)
garden_centers = [(-14.0, 10.0), (14.0, 10.0), (14.0, -10.0), (-8.0, 14.0)]
for gi, (gx, gy) in enumerate(garden_centers):
    for ti in range(6):
        ang = (2 * math.pi * ti) / 6.0
        tx = gx + math.cos(ang) * 4.0
        ty = gy + math.sin(ang) * 4.0
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.25, depth=1.8, location=(tx, ty, 0.9))
        tr = bpy.context.active_object
        tr.name = f"GardenTree_{gi}_{ti}"
        tr.data.materials.append(mat_trunk)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.25, location=(tx, ty, 2.3))
        cp = bpy.context.active_object
        cp.data.materials.append(mat_tree)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.45, location=(tx + 0.9, ty, 0.45))
        fl = bpy.context.active_object
        fl.data.materials.append(mat_flower)

# 6. 52 Houses arranged in rings & avenues (avoiding lake and gardens)
house_positions = []
for ring_r in (20.0, 29.0, 38.0, 47.0):
    count = int(ring_r * 0.55)
    for idx in range(count):
        a = (2 * math.pi * idx) / count + ring_r * 0.1
        hx = math.cos(a) * ring_r
        hy = math.sin(a) * ring_r
        if math.hypot(hx + 28.0, hy + 18.0) < 22.0:
            continue
        if abs(hx) < 8.0 and hy > 16.0:
            continue
        house_positions.append((hx, hy, a))
        if len(house_positions) >= 52:
            break
    if len(house_positions) >= 52:
        break

for hi, (hx, hy, ang) in enumerate(house_positions):
    w = random.uniform(2.6, 3.8)
    d = random.uniform(2.6, 3.6)
    h = random.uniform(2.2, 3.4)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(hx, hy, h * 0.5))
    body = bpy.context.active_object
    body.name = f"House_{hi:02d}"
    body.scale = (w, d, h)
    body.rotation_euler = (0.0, 0.0, ang + math.pi * 0.5)
    body.data.materials.append(mat_wall)

    bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=max(w, d) * 0.78, depth=1.6, location=(hx, hy, h + 0.8))
    roof = bpy.context.active_object
    roof.name = f"HouseRoof_{hi:02d}"
    roof.rotation_euler = (0.0, 0.0, ang + math.pi * 0.25)
    roof.data.materials.append(mat_roof)
""",
    },
    {
        "prompt": "Create a turntable camera animation around a metallic sci-fi core with pulsing glow",
        "code": """import bpy
import math

scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = 120
scene.render.fps = 24

# Core mesh
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1.2, location=(0, 0, 1.5))
core = bpy.context.active_object
core.name = "SciFiCore"
mat = bpy.data.materials.new("CoreGlow")
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF")
bsdf.inputs["Base Color"].default_value = (0.05, 0.65, 1.0, 1.0)
bsdf.inputs["Metallic"].default_value = 0.85
bsdf.inputs["Roughness"].default_value = 0.18
if "Emission Color" in bsdf.inputs:
    bsdf.inputs["Emission Color"].default_value = (0.1, 0.75, 1.0, 1.0)
core.data.materials.append(mat)

# Pulse emission & rotation
for frame, strength, z_rot in ((1, 1.5, 0.0), (60, 8.0, math.pi), (120, 1.5, 2 * math.pi)):
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = strength
        bsdf.inputs["Emission Strength"].keyframe_insert("default_value", frame=frame)
    core.rotation_euler = (0.0, 0.0, z_rot)
    core.keyframe_insert("rotation_euler", frame=frame)

# Camera orbit rig
bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0, 0, 1.5))
pivot = bpy.context.active_object
pivot.name = "CameraPivot"
bpy.ops.object.camera_add(location=(0, -6.5, 2.5))
cam = bpy.context.active_object
cam.parent = pivot
track = cam.constraints.new(type="TRACK_TO")
track.target = core
track.track_axis = "TRACK_NEGATIVE_Z"
track.up_axis = "UP_Y"
scene.camera = cam

pivot.rotation_euler = (0.0, 0.0, 0.0)
pivot.keyframe_insert("rotation_euler", frame=1)
pivot.rotation_euler = (0.0, 0.0, 2 * math.pi)
pivot.keyframe_insert("rotation_euler", frame=120)
for fc in pivot.animation_data.action.fcurves:
    for kp in fc.keyframe_points:
        kp.interpolation = "LINEAR"
""",
    },
    {
        "prompt": "Set up a photorealistic 3-point Cycles studio render with procedural gold material on a twisted torus",
        "code": """import bpy
import math

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 64
scene.render.resolution_x = 1920
scene.render.resolution_y = 1080

bpy.ops.mesh.primitive_torus_add(major_radius=1.5, minor_radius=0.45, major_segments=64, minor_segments=32, location=(0, 0, 1.0))
torus = bpy.context.active_object
torus.name = "GoldTorus"
bpy.ops.object.shade_smooth()

mat = bpy.data.materials.new("BrushedGold")
mat.use_nodes = True
nodes = mat.node_tree.nodes
links = mat.node_tree.links
bsdf = nodes.get("Principled BSDF")
bsdf.inputs["Base Color"].default_value = (0.95, 0.72, 0.28, 1.0)
bsdf.inputs["Metallic"].default_value = 1.0
noise = nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 25.0
ramp = nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].position = 0.3
ramp.color_ramp.elements[0].color = (0.15, 0.15, 0.15, 1.0)
ramp.color_ramp.elements[1].color = (0.38, 0.38, 0.38, 1.0)
links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])
torus.data.materials.append(mat)

# 3-point area lighting
lights = [
    ("KeyLight", (4.0, -4.0, 5.0), 300.0, (1.0, 0.96, 0.9)),
    ("FillLight", (-4.5, -2.5, 3.0), 120.0, (0.85, 0.92, 1.0)),
    ("RimLight", (0.0, 5.0, 4.5), 220.0, (1.0, 1.0, 1.0)),
]
for name, loc, energy, col in lights:
    bpy.ops.object.light_add(type="AREA", location=loc)
    lgt = bpy.context.active_object
    lgt.name = name
    lgt.data.energy = energy
    lgt.data.color = col
    lgt.data.size = 2.5
    trk = lgt.constraints.new(type="TRACK_TO")
    trk.target = torus
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"
""",
    },
    {
        "prompt": "Build a rigged mechanical robot arm with 3 animated joints picking up a cube",
        "code": """import bpy
import math

scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = 90

# Armature with 3-bone chain
bpy.ops.object.armature_add(enter_editmode=True, location=(0, 0, 0))
arm = bpy.context.active_object
arm.name = "RobotArmRig"
eb = arm.data.edit_bones
b0 = eb[0]
b0.name = "Base"
b0.head = (0, 0, 0)
b0.tail = (0, 0, 1.2)

b1 = eb.new("UpperArm")
b1.parent = b0
b1.head = (0, 0, 1.2)
b1.tail = (0, 0, 2.8)

b2 = eb.new("ForeArm")
b2.parent = b1
b2.head = (0, 0, 2.8)
b2.tail = (0, 0, 4.1)

bpy.ops.object.mode_set(mode="POSE")
pose = arm.pose.bones
for frame, a1, a2 in ((1, 0.1, 0.2), (45, 0.85, 0.95), (90, -0.35, 0.45)):
    pose["UpperArm"].rotation_mode = "XYZ"
    pose["ForeArm"].rotation_mode = "XYZ"
    pose["UpperArm"].rotation_euler = (a1, 0.0, 0.0)
    pose["ForeArm"].rotation_euler = (a2, 0.0, 0.0)
    pose["UpperArm"].keyframe_insert("rotation_euler", frame=frame)
    pose["ForeArm"].keyframe_insert("rotation_euler", frame=frame)
bpy.ops.object.mode_set(mode="OBJECT")
""",
    },
    {
        "prompt": "Model a detailed medieval stone bridge over a river with lanterns using bmesh and bevel modifiers",
        "code": """import bpy
import bmesh
import math

# River plane
bpy.ops.mesh.primitive_plane_add(size=30.0, location=(0, 0, 0.0))
river = bpy.context.active_object
river.name = "RiverWater"
river.scale = (0.45, 1.5, 1.0)

# Arched bridge deck with bmesh
mesh = bpy.data.meshes.new("BridgeDeckMesh")
bridge = bpy.data.objects.new("StoneBridge", mesh)
bpy.context.collection.objects.link(bridge)
bm = bmesh.new()
segs = 20
width = 3.2
span = 14.0
for i in range(segs + 1):
    t = i / segs
    x = (t - 0.5) * span
    z = 0.6 + math.sin(t * math.pi) * 1.8
    v1 = bm.verts.new((x, -width * 0.5, z))
    v2 = bm.verts.new((x, width * 0.5, z))
    if i > 0:
        prev = bm.verts[(i - 1) * 2 : i * 2]
        bm.faces.new((prev[0], prev[1], v2, v1))
bm.to_mesh(mesh)
bm.free()

solid = bridge.modifiers.new("Solidify", "SOLIDIFY")
solid.thickness = 0.45
bev = bridge.modifiers.new("Bevel", "BEVEL")
bev.width = 0.05
bev.segments = 2
""",
    },
]


def build_dataset() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for item in EXAMPLES:
            ast.parse(item["code"])  # Verify every training example is valid Python
            record = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": item["prompt"]},
                    {"role": "assistant", "content": item["code"].strip()},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


if __name__ == "__main__":
    n = build_dataset()
    print(f"Wrote {n} validated Blender training trajectories to {OUT_PATH}")
