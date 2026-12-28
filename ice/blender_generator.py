"""
ICE 3D Blender Procedural Model Generator
Produces pro-quality, photorealistic, production-grade 3D assets headlessly in Blender.

Features:
- Studio 3-point lighting setup (Key, Fill, Rim/Back lights).
- Portrait 3/4 camera with target tracking (75-85mm portrait focal length).
- Modern PBR shading (Principled BSDF compatible with Blender 4.x / 5.x / 6.x).
- Curated procedural generators:
    * Coffee Cup / Mug & Saucer with Espresso
    * Wine Glass / Chalice with Red Wine
    * Iconic Blender Donut with Glaze & Colorful Sprinkles
    * Modern Dining Table & Chair Set
    * Medieval Knight's Arming Sword & Shield
    * Stylized Low-Poly Tree & Landscape Island Diorama
    * Elegant Modern Sculptural Vase
    * Radiant Crystal & Gemstone Cluster
    * Architectural Marble & Gold Centerpiece (Universal Fallback)
"""

from __future__ import annotations

import re


def _studio_environment_and_helpers_code(cam_target_z: float = 1.0, cam_dist: float = 4.2) -> str:
    """
    Returns python code for Blender that cleans the scene, sets up studio lighting,
    camera tracking, material preview viewport shading, and PBR material helper.
    """
    return f"""
import bpy
import bmesh
import math
import random

# ── Clean existing scene ───────────────────────────────────────────────
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
for mesh in list(bpy.data.meshes):
    bpy.data.meshes.remove(mesh)
for mat in list(bpy.data.materials):
    bpy.data.materials.remove(mat)

# ── PBR Material Helper ────────────────────────────────────────────────
def create_pbr_material(name, base_color, roughness=0.3, metallic=0.0,
                        specular=0.5, coat=0.0, coat_roughness=0.05,
                        subsurface=0.0, transmission=0.0, ior=1.45,
                        emission=None, emission_strength=1.0,
                        bump_scale=0.0, bump_strength=0.1):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    if not bsdf:
        return mat

    def _set(aliases, val):
        if isinstance(aliases, str):
            aliases = [aliases]
        for a in aliases:
            if a in bsdf.inputs:
                bsdf.inputs[a].default_value = val
                return True
        return False

    _set("Base Color", base_color)
    _set("Roughness", roughness)
    _set("Metallic", metallic)
    _set(["Specular IOR Level", "Specular"], specular)
    _set(["Subsurface Weight", "Subsurface"], subsurface)
    _set("Coat Weight", coat)
    _set("Coat Roughness", coat_roughness)
    _set(["Transmission Weight", "Transmission"], transmission)
    _set("IOR", ior)
    if emission:
        _set(["Emission Color", "Emission"], emission)
        _set("Emission Strength", emission_strength)

    if bump_scale > 0.0:
        tex = nodes.new(type='ShaderNodeTexNoise')
        tex.inputs['Scale'].default_value = bump_scale
        tex.inputs['Detail'].default_value = 3.0
        bmp = nodes.new(type='ShaderNodeBump')
        bmp.inputs['Strength'].default_value = bump_strength
        bmp.inputs['Distance'].default_value = 0.1
        links.new(tex.outputs['Fac'], bmp.inputs['Height'])
        links.new(bmp.outputs['Normal'], bsdf.inputs['Normal'])

    return mat

def assign_material(obj, mat):
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)

# ── Studio Display Backdrop & Pedestal ─────────────────────────────────
# Soft shadow-catcher studio backdrop plane
bpy.ops.mesh.primitive_plane_add(size=30.0, location=(0, 0, -0.01))
ground = bpy.context.active_object
ground.name = "StudioGround"
mat_ground = create_pbr_material("StudioBackdropMat", (0.05, 0.05, 0.06, 1.0), roughness=0.7, metallic=0.05)
assign_material(ground, mat_ground)

# ── 3-Point Studio Lighting ────────────────────────────────────────────
# Target empty at center of subject
target_empty = bpy.data.objects.new("SubjectCenter", None)
target_empty.location = (0.0, 0.0, {cam_target_z})
bpy.context.scene.collection.objects.link(target_empty)

# 1. Key Light (Warm, high intensity, soft area light)
key_light_data = bpy.data.lights.new("KeyLight", 'AREA')
key_light_data.energy = 550.0
key_light_data.size = 2.4
key_light_data.color = (1.0, 0.97, 0.92)
key_obj = bpy.data.objects.new("KeyLight", key_light_data)
key_obj.location = (3.5, -3.5, 3.8)
bpy.context.scene.collection.objects.link(key_obj)
track_key = key_obj.constraints.new('TRACK_TO')
track_key.target = target_empty
track_key.track_axis = 'TRACK_NEGATIVE_Z'
track_key.up_axis = 'UP_Y'

# 2. Fill Light (Cool, diffused, subtle bounce light)
fill_light_data = bpy.data.lights.new("FillLight", 'AREA')
fill_light_data.energy = 220.0
fill_light_data.size = 3.5
fill_light_data.color = (0.88, 0.94, 1.0)
fill_obj = bpy.data.objects.new("FillLight", fill_light_data)
fill_obj.location = (-3.8, -2.5, 2.5)
bpy.context.scene.collection.objects.link(fill_obj)
track_fill = fill_obj.constraints.new('TRACK_TO')
track_fill.target = target_empty
track_fill.track_axis = 'TRACK_NEGATIVE_Z'
track_fill.up_axis = 'UP_Y'

# 3. Rim / Back Light (Crisp contour highlight)
rim_light_data = bpy.data.lights.new("RimLight", 'AREA')
rim_light_data.energy = 420.0
rim_light_data.size = 1.8
rim_light_data.color = (1.0, 1.0, 1.0)
rim_obj = bpy.data.objects.new("RimLight", rim_light_data)
rim_obj.location = (0.0, 4.0, 3.5)
bpy.context.scene.collection.objects.link(rim_obj)
track_rim = rim_obj.constraints.new('TRACK_TO')
track_rim.target = target_empty
track_rim.track_axis = 'TRACK_NEGATIVE_Z'
track_rim.up_axis = 'UP_Y'

# ── Studio Portrait Camera ─────────────────────────────────────────────
cam_data = bpy.data.cameras.new("StudioCamera")
cam_data.lens = 78.0  # Portrait focal length: flattering compression, no fish-eye distortion
cam_obj = bpy.data.objects.new("StudioCamera", cam_data)
cam_obj.location = ({cam_dist * 0.8}, {-cam_dist * 0.85}, {cam_dist * 0.65})
bpy.context.scene.collection.objects.link(cam_obj)
bpy.context.scene.camera = cam_obj
track_cam = cam_obj.constraints.new('TRACK_TO')
track_cam.target = target_empty
track_cam.track_axis = 'TRACK_NEGATIVE_Z'
track_cam.up_axis = 'UP_Y'

# ── Viewport Shading Setup ─────────────────────────────────────────────
# Automatically open in MATERIAL preview mode so colors and lighting are visible immediately
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == 'VIEW_3D':
            for space in area.spaces:
                if space.type == 'VIEW_3D':
                    space.shading.type = 'MATERIAL'
"""


def _generate_coffee_cup() -> str:
    """Pro-quality ceramic coffee mug, ergonomic handle, saucer, and glossy espresso."""
    body = """
# ── Model: Pro Ceramic Coffee Mug & Saucer ─────────────────────────────
# 1. Mug Body
bpy.ops.mesh.primitive_cylinder_add(radius=0.9, depth=1.8, vertices=32, location=(0, 0, 0.95))
cup = bpy.context.active_object
cup.name = 'CeramicMug'

# Taper vertices for realistic mug profile
for v in cup.data.vertices:
    if v.co.z < -0.4:
        v.co.x *= 0.84
        v.co.y *= 0.84
    elif v.co.z > 0.7:
        v.co.x *= 1.05
        v.co.y *= 1.05

# Hollow out top face using bmesh
bm = bmesh.new()
bm.from_mesh(cup.data)
top_faces = [f for f in bm.faces if f.normal.z > 0.85]
bmesh.ops.delete(bm, geom=top_faces, context='FACES_ONLY')
bm.to_mesh(cup.data)
bm.free()
cup.data.update()

sol_cup = cup.modifiers.new('Solidify', 'SOLIDIFY')
sol_cup.thickness = 0.08
sol_cup.offset = -1.0

bev_cup = cup.modifiers.new('Bevel', 'BEVEL')
bev_cup.width = 0.03
bev_cup.segments = 2

sub_cup = cup.modifiers.new('Subsurf', 'SUBSURF')
sub_cup.levels = 2
bpy.ops.object.shade_smooth()

# 2. Ergonomic Curved Handle
bpy.ops.mesh.primitive_torus_add(
    major_radius=0.55, minor_radius=0.11,
    major_segments=36, minor_segments=16,
    location=(1.05, 0, 0.95), rotation=(0, math.pi / 2, 0)
)
handle = bpy.context.active_object
handle.name = 'MugHandle'
handle.scale = (1.0, 1.0, 1.35)
bpy.ops.object.transform_apply(scale=True)
bpy.ops.object.shade_smooth()
sub_h = handle.modifiers.new('Subsurf', 'SUBSURF')
sub_h.levels = 1

# 3. Ceramic Saucer
bpy.ops.mesh.primitive_cylinder_add(radius=1.65, depth=0.06, vertices=36, location=(0, 0, 0.03))
saucer = bpy.context.active_object
saucer.name = 'CeramicSaucer'
for v in saucer.data.vertices:
    if v.co.z > 0:
        v.co.x *= 1.10
        v.co.y *= 1.10
bev_s = saucer.modifiers.new('Bevel', 'BEVEL')
bev_s.width = 0.025
bev_s.segments = 2
sub_s = saucer.modifiers.new('Subsurf', 'SUBSURF')
sub_s.levels = 2
bpy.ops.object.shade_smooth()

# 4. Rich Glossy Espresso Surface
bpy.ops.mesh.primitive_cylinder_add(radius=0.81, depth=0.02, vertices=32, location=(0, 0, 1.55))
coffee = bpy.context.active_object
coffee.name = 'EspressoLiquid'
bpy.ops.object.shade_smooth()

# ── Materials ──────────────────────────────────────────────────────────
# Warm Terracotta / Porcelain Ceramic PBR Material
mat_ceramic = create_pbr_material(
    name="WarmTerracottaCeramic",
    base_color=(0.78, 0.35, 0.22, 1.0),
    roughness=0.16,
    specular=0.6,
    coat=0.85,
    coat_roughness=0.04,
    subsurface=0.06
)
assign_material(cup, mat_ceramic)
assign_material(handle, mat_ceramic)
assign_material(saucer, mat_ceramic)

# Glossy Dark Espresso PBR Material
mat_coffee = create_pbr_material(
    name="DarkEspresso",
    base_color=(0.04, 0.02, 0.01, 1.0),
    roughness=0.02,
    specular=0.8,
    coat=0.9
)
assign_material(coffee, mat_coffee)
"""
    return _studio_environment_and_helpers_code(cam_target_z=0.9, cam_dist=4.0) + body


def _generate_wine_glass() -> str:
    """Pro-quality crystal wine glass with red wine."""
    body = """
# ── Model: Elegant Crystal Wine Glass & Vintage Red Wine ────────────────
# 1. Glass Bowl
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.78, location=(0, 0, 1.85), segments=36, ring_count=20)
bowl = bpy.context.active_object
bowl.name = 'WineGlassBowl'
bowl.scale = (1.0, 1.0, 1.28)
bpy.ops.object.transform_apply(scale=True)

# Remove upper portion for open rim using bmesh
bm = bmesh.new()
bm.from_mesh(bowl.data)
upper_faces = [f for f in bm.faces if f.calc_center_median().z > 2.22]
bmesh.ops.delete(bm, geom=upper_faces, context='FACES_ONLY')
bm.to_mesh(bowl.data)
bm.free()
bowl.data.update()

sol_bowl = bowl.modifiers.new('Solidify', 'SOLIDIFY')
sol_bowl.thickness = 0.035
sub_bowl = bowl.modifiers.new('Subsurf', 'SUBSURF')
sub_bowl.levels = 2
bpy.ops.object.shade_smooth()

# 2. Slender Stem
bpy.ops.mesh.primitive_cylinder_add(radius=0.048, depth=1.35, location=(0, 0, 0.72), vertices=24)
stem = bpy.context.active_object
stem.name = 'WineGlassStem'
bpy.ops.object.shade_smooth()

# 3. Flared Weighted Foot
bpy.ops.mesh.primitive_cylinder_add(radius=0.68, depth=0.04, location=(0, 0, 0.02), vertices=36)
base = bpy.context.active_object
base.name = 'WineGlassFoot'
for v in base.data.vertices:
    if v.co.z > 0:
        v.co.x *= 0.88
        v.co.y *= 0.88
bev_base = base.modifiers.new('Bevel', 'BEVEL')
bev_base.width = 0.015
bev_base.segments = 2
sub_base = base.modifiers.new('Subsurf', 'SUBSURF')
sub_base.levels = 2
bpy.ops.object.shade_smooth()

# 4. Red Wine Liquid
bpy.ops.mesh.primitive_cylinder_add(radius=0.64, depth=0.52, location=(0, 0, 1.58), vertices=32)
wine = bpy.context.active_object
wine.name = 'RedWine'
sub_wine = wine.modifiers.new('Subsurf', 'SUBSURF')
sub_wine.levels = 1
bpy.ops.object.shade_smooth()

# ── Materials ──────────────────────────────────────────────────────────
# Crystal Glass PBR Material
mat_glass = create_pbr_material(
    name="CrystalGlass",
    base_color=(0.98, 0.99, 1.0, 1.0),
    roughness=0.015,
    specular=0.9,
    transmission=0.98,
    ior=1.52
)
assign_material(bowl, mat_glass)
assign_material(stem, mat_glass)
assign_material(base, mat_glass)

# Deep Ruby Red Wine PBR Material
mat_wine = create_pbr_material(
    name="RubyRedWine",
    base_color=(0.38, 0.02, 0.05, 1.0),
    roughness=0.03,
    specular=0.8,
    transmission=0.82,
    ior=1.34
)
assign_material(wine, mat_wine)
"""
    return _studio_environment_and_helpers_code(cam_target_z=1.2, cam_dist=4.5) + body


def _generate_donut() -> str:
    """Iconic Blender donut with glossy strawberry glaze and colorful sprinkles."""
    body = """
# ── Model: Iconic Blender Donut with Glaze & Sprinkles ──────────────────
# 1. Golden Dough Torus
bpy.ops.mesh.primitive_torus_add(
    major_radius=1.1, minor_radius=0.55,
    major_segments=48, minor_segments=24,
    location=(0, 0, 0.55)
)
dough = bpy.context.active_object
dough.name = 'DonutDough'
sub_dough = dough.modifiers.new('Subsurf', 'SUBSURF')
sub_dough.levels = 2
bpy.ops.object.shade_smooth()

# 2. Glossy Icing / Glaze
bpy.ops.mesh.primitive_torus_add(
    major_radius=1.12, minor_radius=0.56,
    major_segments=48, minor_segments=24,
    location=(0, 0, 0.60)
)
icing = bpy.context.active_object
icing.name = 'DonutIcing'
# Keep upper half of torus for icing using bmesh
bm = bmesh.new()
bm.from_mesh(icing.data)
lower_faces = [f for f in bm.faces if f.calc_center_median().z < -0.05]
bmesh.ops.delete(bm, geom=lower_faces, context='FACES_ONLY')
bm.to_mesh(icing.data)
bm.free()
icing.data.update()

sol_i = icing.modifiers.new('Solidify', 'SOLIDIFY')
sol_i.thickness = 0.045
sol_i.offset = 1.0
sub_i = icing.modifiers.new('Subsurf', 'SUBSURF')
sub_i.levels = 2
bpy.ops.object.shade_smooth()

# ── Materials ──────────────────────────────────────────────────────────
# Baked Dough PBR Material
mat_dough = create_pbr_material(
    name="BakedDough",
    base_color=(0.84, 0.54, 0.28, 1.0),
    roughness=0.52,
    subsurface=0.15
)
assign_material(dough, mat_dough)

# Strawberry Glaze PBR Material
mat_icing = create_pbr_material(
    name="StrawberryGlaze",
    base_color=(0.88, 0.16, 0.42, 1.0),
    roughness=0.08,
    specular=0.8,
    coat=0.95,
    coat_roughness=0.03,
    subsurface=0.08
)
assign_material(icing, mat_icing)

# 3. Colorful Candy Sprinkles
sprinkle_colors = [
    (0.15, 0.78, 0.95, 1.0),  # Cyan
    (0.98, 0.85, 0.12, 1.0),  # Bright Yellow
    (0.98, 0.98, 0.98, 1.0),  # White
    (0.45, 0.92, 0.25, 1.0),  # Lime Green
    (0.75, 0.45, 0.95, 1.0),  # Lavender
]
sprinkle_mats = [
    create_pbr_material(f"SprinkleMat_{idx}", col, roughness=0.12, coat=0.6)
    for idx, col in enumerate(sprinkle_colors)
]

random.seed(1337)
for i in range(35):
    angle = random.uniform(0, 2 * math.pi)
    r = random.uniform(0.78, 1.42)
    x = r * math.cos(angle)
    y = r * math.sin(angle)
    z = 1.06 + random.uniform(0, 0.04)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.035, depth=0.14, location=(x, y, z), vertices=12)
    sp = bpy.context.active_object
    sp.name = f"Sprinkle_{i}"
    sp.rotation_euler = (
        random.uniform(-0.5, 0.5),
        random.uniform(-0.5, 0.5),
        random.uniform(0, math.pi)
    )
    bpy.ops.object.shade_smooth()
    assign_material(sp, sprinkle_mats[i % len(sprinkle_mats)])
"""
    return _studio_environment_and_helpers_code(cam_target_z=0.6, cam_dist=3.8) + body


def _generate_furniture() -> str:
    """Pro-quality modern dining table and chair set."""
    body = """
# ── Model: Modern Minimalist Dining Table & Chair Set ──────────────────
# 1. Table Top (Rounded Beveled Oak)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 1.45))
top = bpy.context.active_object
top.name = 'TableTop'
top.scale = (2.6, 1.5, 0.08)
bpy.ops.object.transform_apply(scale=True)
bev_top = top.modifiers.new('Bevel', 'BEVEL')
bev_top.width = 0.025
bev_top.segments = 3
bpy.ops.object.shade_smooth()

# 2. Table Legs (4 Black Steel Tapered Legs)
for lx, ly in [(-1.1, -0.6), (1.1, -0.6), (-1.1, 0.6), (1.1, 0.6)]:
    bpy.ops.mesh.primitive_cylinder_add(radius=0.042, depth=1.42, location=(lx, ly, 0.71), vertices=20)
    leg = bpy.context.active_object
    leg.name = 'TableLeg'
    bpy.ops.object.shade_smooth()

# 3. Chair Seat (Ergonomic Curved Oak)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, -1.05, 0.82))
seat = bpy.context.active_object
seat.name = 'ChairSeat'
seat.scale = (0.75, 0.72, 0.05)
bpy.ops.object.transform_apply(scale=True)
bev_seat = seat.modifiers.new('Bevel', 'BEVEL')
bev_seat.width = 0.02
bev_seat.segments = 3
bpy.ops.object.shade_smooth()

# 4. Chair Backrest
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, -1.38, 1.25))
back = bpy.context.active_object
back.name = 'ChairBack'
back.scale = (0.7, 0.05, 0.45)
bpy.ops.object.transform_apply(scale=True)
bev_back = back.modifiers.new('Bevel', 'BEVEL')
bev_back.width = 0.02
bev_back.segments = 3
bpy.ops.object.shade_smooth()

# 5. Chair Legs
for cx, cy in [(-0.32, -1.36), (0.32, -1.36), (-0.32, -0.74), (0.32, -0.74)]:
    bpy.ops.mesh.primitive_cylinder_add(radius=0.026, depth=0.8, location=(cx, cy, 0.4), vertices=16)
    cleg = bpy.context.active_object
    cleg.name = 'ChairLeg'
    bpy.ops.object.shade_smooth()

# ── Materials ──────────────────────────────────────────────────────────
# Warm Natural Oak Wood PBR Material
mat_wood = create_pbr_material(
    name="WarmOakWood",
    base_color=(0.48, 0.30, 0.16, 1.0),
    roughness=0.32,
    specular=0.5,
    coat=0.25
)
assign_material(top, mat_wood)
assign_material(seat, mat_wood)
assign_material(back, mat_wood)

# Architectural Matte Black Steel PBR Material
mat_metal = create_pbr_material(
    name="MatteBlackSteel",
    base_color=(0.04, 0.04, 0.05, 1.0),
    roughness=0.38,
    metallic=0.92,
    specular=0.7
)
for obj in bpy.data.objects:
    if 'Leg' in obj.name:
        assign_material(obj, mat_metal)
"""
    return _studio_environment_and_helpers_code(cam_target_z=1.0, cam_dist=4.8) + body


def _generate_weapon() -> str:
    """Pro-quality knight's double-edged arming sword and reinforced medieval heater shield."""
    body = """
# ── Model: Knight's Arming Sword & Medieval Heater Shield ──────────────
# 1. Double-Edged Polished Steel Blade
bpy.ops.mesh.primitive_cylinder_add(radius=0.1, depth=2.1, vertices=4, location=(0.35, 0, 1.45))
blade = bpy.context.active_object
blade.name = 'SwordBlade'
blade.scale = (0.18, 0.85, 1.0)
bpy.ops.object.transform_apply(scale=True)
for v in blade.data.vertices:
    if v.co.z > 0.85:
        v.co.x *= 0.08
        v.co.y *= 0.08
bpy.ops.object.shade_smooth()

# 2. Ornate Crossguard
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.35, 0, 0.42))
guard = bpy.context.active_object
guard.name = 'SwordGuard'
guard.scale = (0.08, 0.68, 0.06)
bpy.ops.object.transform_apply(scale=True)
bev_g = guard.modifiers.new('Bevel', 'BEVEL')
bev_g.width = 0.015
bev_g.segments = 2
bpy.ops.object.shade_smooth()

# 3. Leather-Wrapped Grip
bpy.ops.mesh.primitive_cylinder_add(radius=0.038, depth=0.34, location=(0.35, 0, 0.22), vertices=16)
grip = bpy.context.active_object
grip.name = 'SwordGrip'
bpy.ops.object.shade_smooth()

# 4. Brass Pommel
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.075, location=(0.35, 0, 0.04), segments=20, ring_count=16)
pommel = bpy.context.active_object
pommel.name = 'SwordPommel'
bpy.ops.object.shade_smooth()

# 5. Medieval Heater Shield Body
bpy.ops.mesh.primitive_cylinder_add(radius=0.78, depth=0.06, location=(-0.55, 0.1, 1.0), rotation=(math.pi / 2, 0, 0), vertices=6)
shield = bpy.context.active_object
shield.name = 'ShieldBody'
shield.scale = (0.8, 1.0, 1.35)
bpy.ops.object.transform_apply(scale=True)
bev_s = shield.modifiers.new('Bevel', 'BEVEL')
bev_s.width = 0.025
bev_s.segments = 2
bpy.ops.object.shade_smooth()

# 6. Ornamental Shield Boss (Center Emblem)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, location=(-0.55, 0.15, 1.0), segments=20, ring_count=14)
boss = bpy.context.active_object
boss.name = 'ShieldBoss'
boss.scale = (1.0, 0.35, 1.0)
bpy.ops.object.shade_smooth()

# ── Materials ──────────────────────────────────────────────────────────
# Polished Mirror Steel PBR Material
mat_steel = create_pbr_material(
    name="PolishedSteel",
    base_color=(0.92, 0.93, 0.95, 1.0),
    roughness=0.14,
    metallic=0.98,
    specular=0.9
)
assign_material(blade, mat_steel)

# Royal Polished Brass / Gold PBR Material
mat_brass = create_pbr_material(
    name="PolishedBrass",
    base_color=(0.88, 0.68, 0.20, 1.0),
    roughness=0.22,
    metallic=0.92,
    specular=0.8
)
assign_material(guard, mat_brass)
assign_material(pommel, mat_brass)
assign_material(boss, mat_brass)

# Dark Rich Leather PBR Material
mat_leather = create_pbr_material(
    name="DarkLeather",
    base_color=(0.20, 0.10, 0.06, 1.0),
    roughness=0.65,
    specular=0.3
)
assign_material(grip, mat_leather)

# Royal Midnight Blue Lacquer PBR Material
mat_shield = create_pbr_material(
    name="RoyalShieldLacquer",
    base_color=(0.06, 0.14, 0.32, 1.0),
    roughness=0.25,
    specular=0.7,
    coat=0.8
)
assign_material(shield, mat_shield)
"""
    return _studio_environment_and_helpers_code(cam_target_z=1.0, cam_dist=4.4) + body


def _generate_landscape() -> str:
    """Pro-quality stylized low-poly island diorama with pine & oak trees, pond, and rocks."""
    body = """
# ── Model: Stylized Low-Poly Island Diorama ────────────────────────────
# 1. Faceted Island Terrain
bpy.ops.mesh.primitive_cylinder_add(radius=2.6, depth=0.8, vertices=8, location=(0, 0, -0.4))
terrain = bpy.context.active_object
terrain.name = 'IslandTerrain'

# 2. Pine Tree with Tiered Foliage
bpy.ops.mesh.primitive_cylinder_add(radius=0.12, depth=1.0, location=(-0.85, -0.55, 0.5), vertices=8)
trunk1 = bpy.context.active_object
trunk1.name = 'PineTrunk'

pine_foliage_objs = []
for i, (cz, cr, ch) in enumerate([(1.15, 0.95, 0.9), (1.68, 0.75, 0.8), (2.12, 0.52, 0.7)]):
    bpy.ops.mesh.primitive_cone_add(radius1=cr, depth=ch, location=(-0.85, -0.55, cz), vertices=7)
    fol = bpy.context.active_object
    fol.name = f'PineCanopy_{i}'
    pine_foliage_objs.append(fol)

# 3. Stylized Oak Tree with Geometric Canopy
bpy.ops.mesh.primitive_cylinder_add(radius=0.15, depth=1.2, location=(0.95, 0.45, 0.6), vertices=8)
trunk2 = bpy.context.active_object
trunk2.name = 'OakTrunk'
bpy.ops.mesh.primitive_ico_sphere_add(radius=0.92, subdivisions=2, location=(0.95, 0.45, 1.55))
oak_canopy = bpy.context.active_object
oak_canopy.name = 'OakCanopy'

# 4. Translucent Reflective Water Pond
bpy.ops.mesh.primitive_cylinder_add(radius=0.75, depth=0.06, location=(-0.25, 0.85, 0.04), vertices=12)
pond = bpy.context.active_object
pond.name = 'WaterPond'

# 5. Stylized Boulders
rock_objs = []
for rx, ry, rz in [(-1.55, 0.85, 0.15), (0.22, -1.25, 0.12), (1.45, -0.75, 0.1)]:
    bpy.ops.mesh.primitive_ico_sphere_add(radius=0.24, subdivisions=1, location=(rx, ry, rz))
    rock = bpy.context.active_object
    rock.name = 'StylizedRock'
    rock.scale = (1.2, 0.9, 0.6)
    rock_objs.append(rock)

# ── Materials ──────────────────────────────────────────────────────────
mat_grass = create_pbr_material("LushGrass", (0.24, 0.58, 0.18, 1.0), roughness=0.6)
mat_trunk = create_pbr_material("WoodTrunk", (0.35, 0.20, 0.10, 1.0), roughness=0.7)
mat_pine = create_pbr_material("DeepPineFoliage", (0.12, 0.42, 0.22, 1.0), roughness=0.55)
mat_oak = create_pbr_material("VibrantOakFoliage", (0.32, 0.68, 0.15, 1.0), roughness=0.5)
mat_pond = create_pbr_material("CrystalWater", (0.15, 0.65, 0.85, 1.0), roughness=0.03, transmission=0.88, ior=1.33)
mat_rock = create_pbr_material("SlateRock", (0.35, 0.38, 0.42, 1.0), roughness=0.7)

assign_material(terrain, mat_grass)
assign_material(trunk1, mat_trunk)
assign_material(trunk2, mat_trunk)
for obj in pine_foliage_objs:
    assign_material(obj, mat_pine)
assign_material(oak_canopy, mat_oak)
assign_material(pond, mat_pond)
for obj in rock_objs:
    assign_material(obj, mat_rock)
"""
    return _studio_environment_and_helpers_code(cam_target_z=0.9, cam_dist=4.8) + body


def _generate_vase() -> str:
    """Pro-quality modern ceramic vase with curved silhouette and glossy glaze."""
    body = """
# ── Model: Modern Sculptural Ceramic Vase ──────────────────────────────
# 1. Sculpted Vase Body
bpy.ops.mesh.primitive_cylinder_add(radius=0.75, depth=2.4, location=(0, 0, 1.2), vertices=36)
vase = bpy.context.active_object
vase.name = 'ModernCeramicVase'

# Sculpt organic profile: flared base, bulging body, slender neck, flared lip
for v in vase.data.vertices:
    z_norm = (v.co.z + 1.2) / 2.4
    factor = 1.0 + 0.38 * math.sin(z_norm * math.pi)
    if z_norm > 0.68:
        factor *= 0.55
    if z_norm > 0.92:
        factor *= 1.35
    v.co.x *= factor
    v.co.y *= factor

# Hollow out interior using bmesh
bm = bmesh.new()
bm.from_mesh(vase.data)
top_faces = [f for f in bm.faces if f.normal.z > 0.85]
bmesh.ops.delete(bm, geom=top_faces, context='FACES_ONLY')
bm.to_mesh(vase.data)
bm.free()
vase.data.update()

sol_v = vase.modifiers.new('Solidify', 'SOLIDIFY')
sol_v.thickness = 0.05
bev_v = vase.modifiers.new('Bevel', 'BEVEL')
bev_v.width = 0.015
bev_v.segments = 2
sub_v = vase.modifiers.new('Subsurf', 'SUBSURF')
sub_v.levels = 2
bpy.ops.object.shade_smooth()

# 2. Turned Wooden Pedestal
bpy.ops.mesh.primitive_cylinder_add(radius=0.85, depth=0.08, location=(0, 0, 0.04), vertices=36)
pedestal = bpy.context.active_object
pedestal.name = 'VasePedestal'
bev_p = pedestal.modifiers.new('Bevel', 'BEVEL')
bev_p.width = 0.02
bev_p.segments = 2
bpy.ops.object.shade_smooth()

# ── Materials ──────────────────────────────────────────────────────────
# Jade Glazed Ceramic PBR Material
mat_vase = create_pbr_material(
    name="JadeCeramicGlaze",
    base_color=(0.14, 0.48, 0.40, 1.0),
    roughness=0.12,
    specular=0.75,
    coat=0.9,
    coat_roughness=0.03,
    subsurface=0.08
)
assign_material(vase, mat_vase)

# Dark Walnut Wood PBR Material
mat_pedestal = create_pbr_material(
    name="DarkWalnut",
    base_color=(0.22, 0.12, 0.07, 1.0),
    roughness=0.35,
    specular=0.5
)
assign_material(pedestal, mat_pedestal)
"""
    return _studio_environment_and_helpers_code(cam_target_z=1.1, cam_dist=4.2) + body


def _generate_crystal() -> str:
    """Pro-quality radiant gemstone crystal cluster with inner luminosity."""
    body = """
# ── Model: Luminous Gemstone Crystal Cluster ───────────────────────────
# 1. Dark Rocky Matrix Base
bpy.ops.mesh.primitive_ico_sphere_add(radius=1.3, subdivisions=2, location=(0, 0, 0.15))
rock_base = bpy.context.active_object
rock_base.name = 'CrystalRockMatrix'
rock_base.scale = (1.4, 1.2, 0.35)
bpy.ops.object.transform_apply(scale=True)
bpy.ops.object.shade_smooth()

# 2. Multifaceted Hexagonal Crystal Prisms
crystals = []
crystal_specs = [
    # (x, y, z, height, radius, rot_x, rot_y)
    (0.0, 0.0, 1.0, 1.9, 0.34, 0.08, 0.05),
    (0.45, 0.35, 0.85, 1.5, 0.28, 0.22, -0.28),
    (-0.42, 0.32, 0.80, 1.4, 0.26, 0.25, 0.24),
    (0.38, -0.40, 0.75, 1.3, 0.24, -0.28, -0.22),
    (-0.35, -0.38, 0.82, 1.45, 0.27, -0.24, 0.26),
    (0.72, -0.10, 0.55, 0.95, 0.20, -0.12, -0.42),
    (-0.68, 0.05, 0.58, 1.0, 0.21, 0.10, 0.40),
]

for idx, (cx, cy, cz, ch, cr, rx, ry) in enumerate(crystal_specs):
    bpy.ops.mesh.primitive_cylinder_add(radius=cr, depth=ch, vertices=6, location=(cx, cy, cz))
    c_obj = bpy.context.active_object
    c_obj.name = f'Crystal_{idx}'
    c_obj.rotation_euler = (rx, ry, random.uniform(0, math.pi))
    bpy.ops.object.transform_apply(rotation=True)
    # Taper top vertices into a sharp termination facet
    for v in c_obj.data.vertices:
        if v.co.z > (ch * 0.35):
            v.co.x *= 0.12
            v.co.y *= 0.12
    bpy.ops.object.shade_smooth()
    crystals.append(c_obj)

# ── Materials ──────────────────────────────────────────────────────────
# Luminous Amethyst Gemstone PBR Material
mat_gem = create_pbr_material(
    name="LuminousAmethyst",
    base_color=(0.55, 0.15, 0.75, 1.0),
    roughness=0.08,
    specular=0.95,
    transmission=0.88,
    ior=1.58,
    emission=(0.42, 0.08, 0.65, 1.0),
    emission_strength=0.8
)
for c in crystals:
    assign_material(c, mat_gem)

# Volcanic Basalt Rock PBR Material
mat_rock = create_pbr_material(
    name="VolcanicBasalt",
    base_color=(0.10, 0.10, 0.12, 1.0),
    roughness=0.78,
    metallic=0.1
)
assign_material(rock_base, mat_rock)
"""
    return _studio_environment_and_helpers_code(cam_target_z=0.9, cam_dist=4.0) + body


def _generate_fallback_sculpture(prompt: str) -> str:
    """Pro-quality universal architectural centerpiece: faceted gold polyhedron on Carrara marble pedestal."""
    body = f"""
# ── Universal Pro Fallback: Fine Art Architectural Centerpiece ─────────
# Requested concept: {prompt}

# 1. Carrara Marble Display Pedestal (Tier 1 & Tier 2)
bpy.ops.mesh.primitive_cylinder_add(radius=1.8, depth=0.12, location=(0, 0, 0.06), vertices=48)
base_tier1 = bpy.context.active_object
base_tier1.name = 'PedestalBaseTier1'
bev1 = base_tier1.modifiers.new('Bevel', 'BEVEL')
bev1.width = 0.02
bev1.segments = 3
bpy.ops.object.shade_smooth()

bpy.ops.mesh.primitive_cylinder_add(radius=1.4, depth=0.10, location=(0, 0, 0.17), vertices=48)
base_tier2 = bpy.context.active_object
base_tier2.name = 'PedestalBaseTier2'
bev2 = base_tier2.modifiers.new('Bevel', 'BEVEL')
bev2.width = 0.015
bev2.segments = 3
bpy.ops.object.shade_smooth()

# 2. Brass Gallery Stand Column
bpy.ops.mesh.primitive_cylinder_add(radius=0.18, depth=0.6, location=(0, 0, 0.52), vertices=32)
column = bpy.context.active_object
column.name = 'StandColumn'
bpy.ops.object.shade_smooth()

# 3. Geometric Centerpiece Sculpture (Faceted Polyhedron)
bpy.ops.mesh.primitive_ico_sphere_add(radius=0.88, subdivisions=2, location=(0, 0, 1.6))
sculpture = bpy.context.active_object
sculpture.name = 'CenterpieceSculpture'
bev_sc = sculpture.modifiers.new('Bevel', 'BEVEL')
bev_sc.width = 0.03
bev_sc.segments = 2
sub_sc = sculpture.modifiers.new('Subsurf', 'SUBSURF')
sub_sc.levels = 1
bpy.ops.object.shade_smooth()

# ── Materials ──────────────────────────────────────────────────────────
# Carrara Marble PBR Material
mat_marble = create_pbr_material(
    name="CarraraWhiteMarble",
    base_color=(0.94, 0.94, 0.96, 1.0),
    roughness=0.18,
    specular=0.7,
    coat=0.6,
    coat_roughness=0.05
)
assign_material(base_tier1, mat_marble)
assign_material(base_tier2, mat_marble)

# Brushed Architectural Gold PBR Material
mat_gold = create_pbr_material(
    name="BrushedArchitecturalGold",
    base_color=(0.95, 0.78, 0.28, 1.0),
    roughness=0.20,
    metallic=0.95,
    specular=0.85
)
assign_material(column, mat_gold)
assign_material(sculpture, mat_gold)
"""
    return _studio_environment_and_helpers_code(cam_target_z=1.1, cam_dist=4.5) + body


def _generate_building() -> str:
    """Pro-quality modern modular architectural skyscraper with detailed lobby, window arrays, and rooftop mechanicals."""
    return '''
import bpy
import bmesh
import math
import random

# Clean scene
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
for mesh in list(bpy.data.meshes):
    bpy.data.meshes.remove(mesh)
for mat in list(bpy.data.materials):
    bpy.data.materials.remove(mat)

def create_pbr_material(name, base_color, roughness=0.5, metallic=0.0,
                        specular=0.5, coat=0.0, transmission=0.0, ior=1.45,
                        emission=None, emission_strength=1.0,
                        bump_scale=0.0, bump_strength=0.1):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    if not bsdf:
        return mat

    def _set(aliases, val):
        if isinstance(aliases, str):
            aliases = [aliases]
        for a in aliases:
            if a in bsdf.inputs:
                bsdf.inputs[a].default_value = val
                return True
        return False

    _set("Base Color", base_color)
    _set("Roughness", roughness)
    _set("Metallic", metallic)
    _set(["Specular IOR Level", "Specular"], specular)
    _set("Coat Weight", coat)
    _set(["Transmission Weight", "Transmission"], transmission)
    _set("IOR", ior)
    if emission:
        _set(["Emission Color", "Emission"], emission)
        _set("Emission Strength", emission_strength)

    if bump_scale > 0.0:
        tex = nodes.new(type='ShaderNodeTexNoise')
        tex.inputs['Scale'].default_value = bump_scale
        tex.inputs['Detail'].default_value = 3.0
        bmp = nodes.new(type='ShaderNodeBump')
        bmp.inputs['Strength'].default_value = bump_strength
        bmp.inputs['Distance'].default_value = 0.1
        links.new(tex.outputs['Fac'], bmp.inputs['Height'])
        links.new(bmp.outputs['Normal'], bsdf.inputs['Normal'])

    return mat

def assign_material(obj, mat):
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)

# Materials
mat_concrete = create_pbr_material('ConcreteFacade', (0.75, 0.74, 0.72, 1.0), roughness=0.8, bump_scale=20.0, bump_strength=0.08)
mat_dark_frame = create_pbr_material('DarkMetalFrame', (0.12, 0.12, 0.14, 1.0), roughness=0.3, metallic=0.85)
mat_glass = create_pbr_material('ReflectiveGlass', (0.10, 0.15, 0.22, 1.0), roughness=0.05, specular=0.95, metallic=0.1)
mat_lit_window = create_pbr_material('LitOfficeWindow', (1.0, 0.92, 0.75, 1.0), roughness=0.1, emission=(1.0, 0.88, 0.65, 1.0), emission_strength=3.5)
mat_roof = create_pbr_material('RoofTar', (0.15, 0.15, 0.16, 1.0), roughness=0.9, bump_scale=15.0, bump_strength=0.12)
mat_road = create_pbr_material('AsphaltRoad', (0.12, 0.12, 0.13, 1.0), roughness=0.85, bump_scale=25.0, bump_strength=0.06)
mat_sidewalk = create_pbr_material('SidewalkStone', (0.68, 0.68, 0.69, 1.0), roughness=0.75, bump_scale=20.0, bump_strength=0.05)

# 1. Ground & Street
bpy.ops.mesh.primitive_plane_add(size=60.0, location=(0, 0, -0.02))
road = bpy.context.active_object
road.name = 'CityStreet'
assign_material(road, mat_road)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.1))
sidewalk = bpy.context.active_object
sidewalk.name = 'SidewalkPlaza'
sidewalk.scale = (22.0, 22.0, 0.2)
bpy.ops.object.transform_apply(scale=True)
bev_sw = sidewalk.modifiers.new('Bevel', 'BEVEL')
bev_sw.width = 0.05
bev_sw.segments = 2
assign_material(sidewalk, mat_sidewalk)

# 2. Building Lobby / Podium (Ground floor, 4.5m tall)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 2.45))
lobby = bpy.context.active_object
lobby.name = 'BuildingLobby'
lobby.scale = (14.0, 14.0, 4.5)
bpy.ops.object.transform_apply(scale=True)
bev_lb = lobby.modifiers.new('Bevel', 'BEVEL')
bev_lb.width = 0.12
bev_lb.segments = 2
assign_material(lobby, mat_dark_frame)

# Grand Glass Entrance
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, -7.05, 2.2))
entrance = bpy.context.active_object
entrance.name = 'LobbyGlassEntrance'
entrance.scale = (6.5, 0.2, 3.8)
bpy.ops.object.transform_apply(scale=True)
assign_material(entrance, mat_lit_window)

# 3. Main Tower Structure (10 modular stories)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 17.2))
tower = bpy.context.active_object
tower.name = 'TowerCore'
tower.scale = (11.6, 11.6, 25.0)
bpy.ops.object.transform_apply(scale=True)
bev_tw = tower.modifiers.new('Bevel', 'BEVEL')
bev_tw.width = 0.15
bev_tw.segments = 2
assign_material(tower, mat_concrete)

# Windows Grid: Array of recessed window panels on all 4 facades
num_floors = 8
windows_per_floor = 4
for floor in range(num_floors):
    z = 6.2 + floor * 2.8
    for side in range(windows_per_floor):
        offset = -4.2 + side * 2.8
        # Front & Back facades
        for y_pos in (-5.85, 5.85):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(offset, y_pos, z))
            win = bpy.context.active_object
            win.name = f'Win_FB_{floor}_{side}'
            win.scale = (2.0, 0.15, 1.8)
            bpy.ops.object.transform_apply(scale=True)
            mat = mat_lit_window if random.random() < 0.45 else mat_glass
            assign_material(win, mat)
        # Left & Right facades
        for x_pos in (-5.85, 5.85):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x_pos, offset, z))
            win = bpy.context.active_object
            win.name = f'Win_LR_{floor}_{side}'
            win.scale = (0.15, 2.0, 1.8)
            bpy.ops.object.transform_apply(scale=True)
            mat = mat_lit_window if random.random() < 0.45 else mat_glass
            assign_material(win, mat)

# 4. Rooftop Details
# Parapet Wall
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 30.2))
parapet = bpy.context.active_object
parapet.name = 'RoofParapet'
parapet.scale = (11.8, 11.8, 1.0)
bpy.ops.object.transform_apply(scale=True)
assign_material(parapet, mat_concrete)

# Roof Deck
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 29.75))
roof_deck = bpy.context.active_object
roof_deck.name = 'RoofDeck'
roof_deck.scale = (11.2, 11.2, 0.2)
bpy.ops.object.transform_apply(scale=True)
assign_material(roof_deck, mat_roof)

# Elevator Penthouse Bulkhead
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-2.0, 1.5, 31.8))
penthouse = bpy.context.active_object
penthouse.name = 'ElevatorPenthouse'
penthouse.scale = (4.5, 4.0, 3.2)
bpy.ops.object.transform_apply(scale=True)
bev_ph = penthouse.modifiers.new('Bevel', 'BEVEL')
bev_ph.width = 0.08
bev_ph.segments = 2
assign_material(penthouse, mat_concrete)

# Rooftop AC Units
for ac_i, (ac_x, ac_y) in enumerate([(2.8, -2.5), (2.8, 1.5)]):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(ac_x, ac_y, 30.8))
    ac = bpy.context.active_object
    ac.name = f'AC_Unit_{ac_i}'
    ac.scale = (2.2, 1.8, 1.6)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(ac, mat_dark_frame)

# Communications Antenna Spire
bpy.ops.mesh.primitive_cylinder_add(radius=0.08, depth=7.5, location=(-2.0, 1.5, 36.8), vertices=16)
antenna = bpy.context.active_object
antenna.name = 'RoofAntennaSpire'
assign_material(antenna, mat_dark_frame)

# Flashing Red Beacon
mat_beacon = create_pbr_material('RedBeacon', (1.0, 0.05, 0.05, 1.0), roughness=0.1, emission=(1.0, 0.05, 0.05, 1.0), emission_strength=8.0)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.22, location=(-2.0, 1.5, 40.6))
beacon = bpy.context.active_object
beacon.name = 'AntennaBeacon'
assign_material(beacon, mat_beacon)

# 5. Sun & Atmosphere Lighting
sun_data = bpy.data.lights.new('SunLight', 'SUN')
sun_data.energy = 4.2
sun_data.color = (1.0, 0.94, 0.85)
sun_obj = bpy.data.objects.new('SunLight', sun_data)
sun_obj.rotation_euler = (math.radians(52), math.radians(18), math.radians(-38))
bpy.context.scene.collection.objects.link(sun_obj)

# Ambient Sky Bounce
sky_data = bpy.data.lights.new('SkyFill', 'AREA')
sky_data.energy = 350.0
sky_data.size = 18.0
sky_data.color = (0.75, 0.88, 1.0)
sky_obj = bpy.data.objects.new('SkyFill', sky_data)
sky_obj.location = (-15.0, 15.0, 25.0)
sky_obj.rotation_euler = (math.radians(-40), math.radians(30), 0)
bpy.context.scene.collection.objects.link(sky_obj)

# Camera
cam_target = bpy.data.objects.new('BuildingCenter', None)
cam_target.location = (0, 0, 18.0)
bpy.context.scene.collection.objects.link(cam_target)

cam_data = bpy.data.cameras.new('ArchitecturalCamera')
cam_data.lens = 45.0
cam_obj = bpy.data.objects.new('ArchitecturalCamera', cam_data)
cam_obj.location = (28.0, -32.0, 24.0)
bpy.context.scene.collection.objects.link(cam_obj)
bpy.context.scene.camera = cam_obj
track = cam_obj.constraints.new('TRACK_TO')
track.target = cam_target
track.track_axis = 'TRACK_NEGATIVE_Z'
track.up_axis = 'UP_Y'

for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == 'VIEW_3D':
            for space in area.spaces:
                if space.type == 'VIEW_3D':
                    space.shading.type = 'MATERIAL'
'''


def _generate_gaming_world() -> str:
    """Pro-quality dynamic fantasy RPG gaming world diorama with terrain, river, bridge, fortress, and forest."""
    return '''
import bpy
import bmesh
import math
import random

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
for mesh in list(bpy.data.meshes):
    bpy.data.meshes.remove(mesh)
for mat in list(bpy.data.materials):
    bpy.data.materials.remove(mat)

def create_pbr_material(name, base_color, roughness=0.5, metallic=0.0,
                        specular=0.5, coat=0.0, transmission=0.0, ior=1.45,
                        emission=None, emission_strength=1.0,
                        bump_scale=0.0, bump_strength=0.1):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    if not bsdf:
        return mat

    def _set(aliases, val):
        if isinstance(aliases, str):
            aliases = [aliases]
        for a in aliases:
            if a in bsdf.inputs:
                bsdf.inputs[a].default_value = val
                return True
        return False

    _set("Base Color", base_color)
    _set("Roughness", roughness)
    _set("Metallic", metallic)
    _set(["Specular IOR Level", "Specular"], specular)
    _set("Coat Weight", coat)
    _set(["Transmission Weight", "Transmission"], transmission)
    _set("IOR", ior)
    if emission:
        _set(["Emission Color", "Emission"], emission)
        _set("Emission Strength", emission_strength)

    if bump_scale > 0.0:
        tex = nodes.new(type='ShaderNodeTexNoise')
        tex.inputs['Scale'].default_value = bump_scale
        tex.inputs['Detail'].default_value = 3.0
        bmp = nodes.new(type='ShaderNodeBump')
        bmp.inputs['Strength'].default_value = bump_strength
        bmp.inputs['Distance'].default_value = 0.1
        links.new(tex.outputs['Fac'], bmp.inputs['Height'])
        links.new(bmp.outputs['Normal'], bsdf.inputs['Normal'])

    return mat

def assign_material(obj, mat):
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)

# Materials
mat_grass = create_pbr_material('LushGrass', (0.18, 0.42, 0.12, 1.0), roughness=0.85, bump_scale=30.0, bump_strength=0.06)
mat_rock = create_pbr_material('MountainRock', (0.35, 0.35, 0.36, 1.0), roughness=0.9, bump_scale=15.0, bump_strength=0.18)
mat_water = create_pbr_material('RiverWater', (0.05, 0.35, 0.55, 1.0), roughness=0.04, transmission=0.92, ior=1.333, specular=0.95, bump_scale=8.0, bump_strength=0.04)
mat_stone_wall = create_pbr_material('CastleStone', (0.48, 0.47, 0.45, 1.0), roughness=0.82, bump_scale=20.0, bump_strength=0.15)
mat_roof_tile = create_pbr_material('RoofSlateTile', (0.55, 0.18, 0.14, 1.0), roughness=0.6, bump_scale=25.0, bump_strength=0.10)
mat_wood = create_pbr_material('AgedWood', (0.32, 0.20, 0.11, 1.0), roughness=0.75, bump_scale=18.0, bump_strength=0.12)
mat_fire = create_pbr_material('CampfireGlow', (1.0, 0.4, 0.05, 1.0), roughness=0.1, emission=(1.0, 0.45, 0.08, 1.0), emission_strength=12.0)
mat_pine = create_pbr_material('PineNeedles', (0.08, 0.24, 0.10, 1.0), roughness=0.7)

# 1. Sculpted Mountainous Landscape (46m x 46m)
bpy.ops.mesh.primitive_grid_add(x_subdivisions=42, y_subdivisions=42, size=46.0, location=(0, 0, 0))
terrain = bpy.context.active_object
terrain.name = 'WorldTerrain'

for v in terrain.data.vertices:
    x, y = v.co.x, v.co.y
    dist_to_river = abs(y - (0.35 * x - 2.5))
    if dist_to_river < 3.8:
        v.co.z = -1.2 + 0.3 * math.sin(x * 0.4)
    else:
        elevation = 2.5 * math.sin(x * 0.14) * math.cos(y * 0.14)
        if x < -5 and y > 0:
            elevation += 5.5 + 2.0 * math.cos(x * 0.25)
        elif x > 5 and y < -5:
            elevation += 3.2
        v.co.z = max(0.1, elevation)

terrain.data.update()
bpy.ops.object.shade_smooth()
sub_ter = terrain.modifiers.new('Subsurf', 'SUBSURF')
sub_ter.levels = 1
assign_material(terrain, mat_grass)

# 2. Winding River Water Plane
bpy.ops.mesh.primitive_plane_add(size=46.0, location=(0, -2.5, -0.4))
water = bpy.context.active_object
water.name = 'RiverSurface'
water.scale = (1.0, 0.18, 1.0)
water.rotation_euler = (0, 0, math.radians(20))
bpy.ops.object.transform_apply(scale=True, rotation=True)
assign_material(water, mat_water)

# 3. Stone Arched Bridge
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-1.2, -2.8, 0.5))
bridge = bpy.context.active_object
bridge.name = 'StoneArchBridge'
bridge.scale = (3.2, 8.5, 0.6)
bridge.rotation_euler = (0, 0, math.radians(-65))
bpy.ops.object.transform_apply(scale=True, rotation=True)
bev_br = bridge.modifiers.new('Bevel', 'BEVEL')
bev_br.width = 0.08
bev_br.segments = 2
assign_material(bridge, mat_stone_wall)

# 4. Medieval RPG Fortress / Citadel
fx, fy, fz = 6.0, 7.0, 1.8

# Central Keep
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(fx, fy, fz + 4.0))
keep = bpy.context.active_object
keep.name = 'FortressKeep'
keep.scale = (7.5, 7.5, 8.0)
bpy.ops.object.transform_apply(scale=True)
bev_kp = keep.modifiers.new('Bevel', 'BEVEL')
bev_kp.width = 0.12
bev_kp.segments = 2
assign_material(keep, mat_stone_wall)

# 4 Corner Towers & Conical Roofs
for ti, (tx_off, ty_off) in enumerate([(-4.5, -4.5), (4.5, -4.5), (-4.5, 4.5), (4.5, 4.5)]):
    bpy.ops.mesh.primitive_cylinder_add(radius=1.6, depth=9.5, location=(fx + tx_off, fy + ty_off, fz + 4.75), vertices=24)
    tower = bpy.context.active_object
    tower.name = f'Tower_{ti}'
    bpy.ops.object.shade_smooth()
    assign_material(tower, mat_stone_wall)

    bpy.ops.mesh.primitive_cone_add(radius1=1.9, depth=2.8, location=(fx + tx_off, fy + ty_off, fz + 10.9), vertices=24)
    roof = bpy.context.active_object
    roof.name = f'TowerRoof_{ti}'
    bpy.ops.object.shade_smooth()
    assign_material(roof, mat_roof_tile)

# Curtain Walls
for wi, (wx, wy, wsx, wsy) in enumerate([
    (fx, fy - 4.5, 7.0, 1.2),
    (fx, fy + 4.5, 7.0, 1.2),
    (fx - 4.5, fy, 1.2, 7.0),
    (fx + 4.5, fy, 1.2, 7.0),
]):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(wx, wy, fz + 2.5))
    wall = bpy.context.active_object
    wall.name = f'CurtainWall_{wi}'
    wall.scale = (wsx, wsy, 5.0)
    bpy.ops.object.transform_apply(scale=True)
    assign_material(wall, mat_stone_wall)

# Arched Gateway
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(fx, fy - 4.5, fz + 1.6))
gate = bpy.context.active_object
gate.name = 'CastlePortcullis'
gate.scale = (2.2, 1.5, 3.2)
bpy.ops.object.transform_apply(scale=True)
assign_material(gate, mat_wood)

# 5. Forest: Scatter Procedural Pine Trees
random.seed(42)
for pi in range(16):
    px = random.uniform(-18.0, 18.0)
    py = random.uniform(-18.0, 18.0)
    if math.hypot(px - fx, py - fy) < 9.0 or abs(py - (0.35 * px - 2.5)) < 4.0:
        continue
    pz = 0.5
    bpy.ops.mesh.primitive_cylinder_add(radius=0.18, depth=1.6, location=(px, py, pz + 0.8), vertices=12)
    trunk = bpy.context.active_object
    trunk.name = f'TreeTrunk_{pi}'
    assign_material(trunk, mat_wood)
    for ci, (cr, cz) in enumerate([(1.4, 1.8), (1.1, 2.7), (0.75, 3.5)]):
        bpy.ops.mesh.primitive_cone_add(radius1=cr, depth=1.4, location=(px, py, pz + cz), vertices=12)
        canopy = bpy.context.active_object
        canopy.name = f'Canopy_{pi}_{ci}'
        bpy.ops.object.shade_smooth()
        assign_material(canopy, mat_pine)

# 6. Outpost Camp: Campfire
cx, cy, cz = -6.0, -8.0, 0.8
bpy.ops.mesh.primitive_torus_add(major_radius=0.75, minor_radius=0.18, location=(cx, cy, cz))
stones = bpy.context.active_object
stones.name = 'CampfireStones'
assign_material(stones, mat_rock)

bpy.ops.mesh.primitive_cone_add(radius1=0.45, depth=0.85, location=(cx, cy, cz + 0.45), vertices=10)
flame = bpy.context.active_object
flame.name = 'CampfireFlame'
assign_material(flame, mat_fire)

fire_light = bpy.data.lights.new('CampfireLight', 'POINT')
fire_light.energy = 220.0
fire_light.color = (1.0, 0.48, 0.12)
fire_light.shadow_soft_size = 0.25
fire_obj = bpy.data.objects.new('CampfireLight', fire_light)
fire_obj.location = (cx, cy, cz + 0.8)
bpy.context.scene.collection.objects.link(fire_obj)

# 7. Cinematic Golden Hour Lighting & Sky
sun_data = bpy.data.lights.new('GoldenHourSun', 'SUN')
sun_data.energy = 4.8
sun_data.color = (1.0, 0.88, 0.72)
sun_obj = bpy.data.objects.new('GoldenHourSun', sun_data)
sun_obj.rotation_euler = (math.radians(38), math.radians(12), math.radians(-55))
bpy.context.scene.collection.objects.link(sun_obj)

sky_data = bpy.data.lights.new('AmbientSky', 'AREA')
sky_data.energy = 280.0
sky_data.size = 25.0
sky_data.color = (0.72, 0.85, 1.0)
sky_obj = bpy.data.objects.new('AmbientSky', sky_data)
sky_obj.location = (0, 0, 30.0)
bpy.context.scene.collection.objects.link(sky_obj)

cam_target = bpy.data.objects.new('WorldCenter', None)
cam_target.location = (1.0, 1.0, 2.0)
bpy.context.scene.collection.objects.link(cam_target)

cam_data = bpy.data.cameras.new('GameWorldCamera')
cam_data.lens = 38.0
cam_obj = bpy.data.objects.new('GameWorldCamera', cam_data)
cam_obj.location = (28.0, -32.0, 26.0)
bpy.context.scene.collection.objects.link(cam_obj)
bpy.context.scene.camera = cam_obj
track = cam_obj.constraints.new('TRACK_TO')
track.target = cam_target
track.track_axis = 'TRACK_NEGATIVE_Z'
track.up_axis = 'UP_Y'

for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == 'VIEW_3D':
            for space in area.spaces:
                if space.type == 'VIEW_3D':
                    space.shading.type = 'MATERIAL'
'''


def _is_complex_custom_scene(instruction: str) -> bool:
    """Return True when the prompt specifies custom multi-part details or counts."""
    instr = instruction.lower()
    if re.search(r"\b\d+\b", instr):
        return True
    detail_signals = (
        " with ", " and ", " multiple ", " lake", " fountain", " garden",
        " bridge", " river", " custom", " detailed", " futuristic", " sci-fi",
        " animated", " animation",
    )
    hits = sum(1 for sig in detail_signals if sig in instr)
    return hits >= 2 or len(instr.split()) >= 7


def detect_model_type(instruction: str) -> str:
    """Determine the best suited 3D procedural generator based on user request keywords."""
    if _is_complex_custom_scene(instruction):
        return "ai_custom"

    instr = instruction.lower()

    if any(k in instr for k in ("gaming world", "game world", "gaming", "game level", "rpg", "fantasy world", "game diorama", "kingdom", "citadel", "fortress", "castle", "village", "town", "realm", "gamming")):
        return "gaming_world"

    if any(k in instr for k in ("building", "skyscraper", "house", "tower", "apartment", "mansion", "architecture", "city", "facade", "office", "urban")):
        return "building"

    if any(k in instr for k in ("cup", "coffee", "mug", "tea", "espresso", "latte", "cappuccino")):
        return "coffee_cup"

    if any(k in instr for k in ("wine", "glass", "chalice", "goblet", "champagne", "cocktail")):
        return "wine_glass"

    if any(k in instr for k in ("donut", "doughnut", "pastry", "bagel")):
        return "donut"

    if any(k in instr for k in ("table", "chair", "desk", "furniture", "stool", "bench", "dining")):
        return "furniture"

    if any(k in instr for k in ("sword", "shield", "blade", "weapon", "knight", "dagger", "armor")):
        return "weapon"

    if any(k in instr for k in ("tree", "landscape", "island", "forest", "nature", "mountain", "terrain", "low-poly", "low poly", "diorama")):
        return "landscape"

    if any(k in instr for k in ("vase", "pottery", "urn", "flask", "bottle", "pitcher")):
        return "vase"

    if any(k in instr for k in ("crystal", "gem", "diamond", "mineral", "amethyst", "ruby", "emerald", "sapphire", "cluster")):
        return "crystal"

    return "fallback"


_ANIMATION_INTENT_KEYWORDS = (
    "animation", "animate", "keyframe", "turntable", "orbit camera", "camera orbit",
    "bouncing ball", "walk cycle", "logo reveal", "rigid body", "rigidbody",
    "cloth simulation", "particle fountain", "particle burst", "render video",
    "mp4 animation", "fly around", "spaceship flight",
)


def detect_animation_intent(instruction: str) -> bool:
    """Return True when the user instruction asks for a 3D animation rather than a static asset."""
    instr = instruction.lower()
    return any(kw in instr for kw in _ANIMATION_INTENT_KEYWORDS)


def build_blender_script(
    instruction: str,
    *,
    output_blend: str = "",
    render: bool = False,
    render_dir: str = "",
    render_format: str = "PNG",
    open_viewport: bool = False,
) -> str:
    """
    Unified entry point: automatically builds either a 3D Animation script or a
    pro-quality static 3D asset script depending on the instruction.
    """
    clean = re.sub(r'\s*\[Advisory memory[^\]]*\]', '', instruction, flags=re.DOTALL).strip()
    if detect_animation_intent(clean):
        from ice.blender_animation import build_blender_animation_script
        return build_blender_animation_script(
            clean,
            output_blend=output_blend,
            render=render,
            render_dir=render_dir,
            render_format=render_format,
            open_viewport=open_viewport,
        )
    return build_pro_blender_script(clean)


def build_pro_blender_script(instruction: str, *, use_ai: bool = True) -> str:
    """
    Build a complete, standalone, production-grade Python script for Blender 4.x/5.3+.

    AI-first: injects `skills/blender-3d-studio/SKILL.md` and generates custom `bpy`/`bmesh`
    code via AI for ALL 3D model requests. Static templates are offline/failure fallbacks only.
    """
    # Strip any reflexion advisory injected by the executive kernel
    clean_instruction = re.sub(r'\s*\[Advisory memory[^\]]*\]', '', instruction, flags=re.DOTALL).strip()
    instruction = clean_instruction

    if detect_animation_intent(instruction):
        from ice.blender_animation import build_blender_animation_script
        return build_blender_animation_script(instruction, use_ai=use_ai)

    # 100% AI-written standalone 3D scene (NO hardcoded studio box lights or silent fallback sphere)
    if use_ai:
        from loguru import logger as _logger
        from ice.blender_ai_codegen import generate_blender_code_ai, sanitize_blender_code
        _logger.info(f"[Blender AI] Generating 100% AI standalone 3D script for: {instruction!r}")
        ai_mesh_code = generate_blender_code_ai(instruction)
        ai_mesh_code = sanitize_blender_code(ai_mesh_code, allow_save=False)
        minimal_helpers = (
            "import bpy, bmesh, math, random\n"
            "bpy.ops.object.select_all(action='SELECT')\n"
            "bpy.ops.object.delete(use_global=False)\n"
            "def create_pbr_material(name, base_color, roughness=0.3, metallic=0.0, specular=0.5, "
            "coat=0.0, coat_roughness=0.05, subsurface=0.0, transmission=0.0, ior=1.45, "
            "emission=None, emission_strength=1.0, bump_scale=0.0, bump_strength=0.1, "
            "emission_color=None, alpha=1.0, **_extra):\n"
            "    if emission is None and emission_color is not None: emission = emission_color\n"
            "    if isinstance(emission, (int, float)): emission_strength = float(emission); emission = None\n"
            "    if 'coat_weight' in _extra: coat = _extra['coat_weight']\n"
            "    elif 'clearcoat' in _extra: coat = _extra['clearcoat']\n"
            "    if 'subsurface_weight' in _extra: subsurface = _extra['subsurface_weight']\n"
            "    if 'transmission_weight' in _extra: transmission = _extra['transmission_weight']\n"
            "    if 'specular_ior_level' in _extra: specular = _extra['specular_ior_level']\n"
            "    mat = bpy.data.materials.new(name=name)\n"
            "    if getattr(bpy.app, 'version', (4,0,0)) < (5,0,0) and hasattr(mat, 'use_nodes'): mat.use_nodes = True\n"
            "    nodes, links = mat.node_tree.nodes, mat.node_tree.links\n"
            "    bsdf = nodes.get('Principled BSDF')\n"
            "    if not bsdf: return mat\n"
            "    def _set(aliases, val):\n"
            "        if isinstance(aliases, str): aliases = [aliases]\n"
            "        for a in aliases:\n"
            "            if a in bsdf.inputs:\n"
            "                cur = bsdf.inputs[a].default_value\n"
            "                if isinstance(val, (tuple, list)) and hasattr(cur, '__len__'):\n"
            "                    if len(cur) == 4 and len(val) == 3: val = (val[0], val[1], val[2], 1.0)\n"
            "                    elif len(cur) == 3 and len(val) == 4: val = (val[0], val[1], val[2])\n"
            "                bsdf.inputs[a].default_value = val; return True\n"
            "        return False\n"
            "    _set('Base Color', base_color); _set('Roughness', roughness); _set('Metallic', metallic); _set('Alpha', alpha)\n"
            "    _set(['Specular IOR Level','Specular'], specular); _set(['Subsurface Weight','Subsurface'], subsurface)\n"
            "    _set('Coat Weight', coat); _set('Coat Roughness', coat_roughness)\n"
            "    _set(['Transmission Weight','Transmission'], transmission); _set('IOR', ior)\n"
            "    if emission:\n"
            "        _set(['Emission Color','Emission'], emission); _set('Emission Strength', emission_strength)\n"
            "    if bump_scale > 0.0:\n"
            "        tex = nodes.new(type='ShaderNodeTexNoise'); tex.inputs['Scale'].default_value = bump_scale\n"
            "        bmp = nodes.new(type='ShaderNodeBump'); bmp.inputs['Strength'].default_value = bump_strength\n"
            "        links.new(tex.outputs['Fac'], bmp.inputs['Height'])\n"
            "        links.new(bmp.outputs['Normal'], bsdf.inputs['Normal'])\n"
            "    return mat\n"
            "def assign_material(obj, mat):\n"
            "    if obj.data.materials: obj.data.materials[0] = mat\n"
            "    else: obj.data.materials.append(mat)\n"
        )
        full_script = (
            minimal_helpers
            + "\n# ── 100% AI-Generated Scene, Lighting, Camera & Geometry ──────────\n"
            + ai_mesh_code
        ).strip()
        _logger.success(f"[Blender AI] Generated {len(ai_mesh_code)} chars of full AI scene code")
        return full_script

    # Deterministic offline / failure fallback templates
    model_type = detect_model_type(instruction)
    if model_type == "gaming_world":
        return _generate_gaming_world().strip()
    elif model_type == "building":
        return _generate_building().strip()
    elif model_type == "coffee_cup":
        return _generate_coffee_cup().strip()
    elif model_type == "wine_glass":
        return _generate_wine_glass().strip()
    elif model_type == "donut":
        return _generate_donut().strip()
    elif model_type == "furniture":
        return _generate_furniture().strip()
    elif model_type == "weapon":
        return _generate_weapon().strip()
    elif model_type == "landscape":
        return _generate_landscape().strip()
    elif model_type == "vase":
        return _generate_vase().strip()
    elif model_type == "crystal":
        return _generate_crystal().strip()
    clean_prompt = re.sub(r'[\r\n"\\\']+', ' ', instruction).strip()
    return _generate_fallback_sculpture(clean_prompt).strip()


# Re-export animation API cleanly from blender_generator for caller convenience
from ice.blender_animation import (  # noqa: E402, F401
    build_blender_animation_script,
    detect_animation_type,
    generate_blender_animation,
    open_blender_viewport,
    sanitize_animation_code,
)
from ice.blender_ai_codegen import (  # noqa: E402, F401
    generate_blender_animation_ai,
    sanitize_blender_code,
)
