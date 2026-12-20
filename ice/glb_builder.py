"""Zero-dependency pure-Python binary glTF 2.0 (.glb) builder for real on-disk assets.

Generates valid, watertight, Y-up binary `.glb` meshes with PBR materials
(normals, positions, indices, metallic/roughness, baseColorFactor) directly on disk
so Three.js, Godot, and Blender can load real `.glb` files instead of empty paths.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import List, Sequence, Tuple

from ice.anatomy_canon import AnatomyStyle, compute_human_proportions

Vec3 = Tuple[float, float, float]
RGBA = Tuple[float, float, float, float]


class GlbSceneBuilder:
    """Accumulates triangulated sub-meshes and writes a single valid glTF 2.0 `.glb`."""

    def __init__(self) -> None:
        self._meshes: List[Tuple[List[Vec3], List[Vec3], List[int], RGBA, float, float, str]] = []

    def add_box(
        self,
        center: Vec3,
        size: Vec3,
        *,
        color: RGBA = (0.85, 0.82, 0.76, 1.0),
        metallic: float = 0.0,
        roughness: float = 0.7,
        name: str = "box",
    ) -> None:
        cx, cy, cz = center
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        faces = [
            # (+X)
            ((1, 0, 0), [(hx, -hy, -hz), (hx, -hy, hz), (hx, hy, hz), (hx, hy, -hz)]),
            # (-X)
            ((-1, 0, 0), [(-hx, -hy, hz), (-hx, -hy, -hz), (-hx, hy, -hz), (-hx, hy, hz)]),
            # (+Y)
            ((0, 1, 0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
            # (-Y)
            ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
            # (+Z)
            ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
            # (-Z)
            ((0, 0, -1), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
        ]
        verts: List[Vec3] = []
        norms: List[Vec3] = []
        indices: List[int] = []
        for n, quad in faces:
            base = len(verts)
            for vx, vy, vz in quad:
                verts.append((cx + vx, cy + vy, cz + vz))
                norms.append(n)
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        self._meshes.append((verts, norms, indices, color, metallic, roughness, name))

    def add_cylinder(
        self,
        center: Vec3,
        radius_top: float,
        radius_bottom: float,
        height: float,
        *,
        segments: int = 16,
        color: RGBA = (0.95, 0.77, 0.30, 1.0),
        metallic: float = 0.85,
        roughness: float = 0.25,
        name: str = "cyl",
    ) -> None:
        cx, cy, cz = center
        hy = height * 0.5
        verts: List[Vec3] = []
        norms: List[Vec3] = []
        indices: List[int] = []

        # Side quads
        for i in range(segments):
            a0 = (2.0 * math.pi * i) / segments
            a1 = (2.0 * math.pi * (i + 1)) / segments
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            base = len(verts)
            verts.extend([
                (cx + c0 * radius_bottom, cy - hy, cz + s0 * radius_bottom),
                (cx + c1 * radius_bottom, cy - hy, cz + s1 * radius_bottom),
                (cx + c1 * radius_top, cy + hy, cz + s1 * radius_top),
                (cx + c0 * radius_top, cy + hy, cz + s0 * radius_top),
            ])
            norms.extend([(c0, 0.0, s0), (c1, 0.0, s1), (c1, 0.0, s1), (c0, 0.0, s0)])
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

        # Top cap
        top_c = len(verts)
        verts.append((cx, cy + hy, cz))
        norms.append((0.0, 1.0, 0.0))
        for i in range(segments):
            a = (2.0 * math.pi * i) / segments
            verts.append((cx + math.cos(a) * radius_top, cy + hy, cz + math.sin(a) * radius_top))
            norms.append((0.0, 1.0, 0.0))
        for i in range(segments):
            nxt = (i + 1) % segments
            indices.extend([top_c, top_c + 1 + nxt, top_c + 1 + i])

        # Bottom cap
        bot_c = len(verts)
        verts.append((cx, cy - hy, cz))
        norms.append((0.0, -1.0, 0.0))
        for i in range(segments):
            a = (2.0 * math.pi * i) / segments
            verts.append((cx + math.cos(a) * radius_bottom, cy - hy, cz + math.sin(a) * radius_bottom))
            norms.append((0.0, -1.0, 0.0))
        for i in range(segments):
            nxt = (i + 1) % segments
            indices.extend([bot_c, bot_c + 1 + i, bot_c + 1 + nxt])

        self._meshes.append((verts, norms, indices, color, metallic, roughness, name))

    def build_bytes(self) -> bytes:
        bin_buf = bytearray()
        buffer_views = []
        accessors = []
        materials = []
        meshes = []
        nodes = []

        def _pad4() -> None:
            while len(bin_buf) % 4 != 0:
                bin_buf.append(0)

        for idx, (verts, norms, indices, color, metallic, roughness, name) in enumerate(self._meshes):
            # Positions
            _pad4()
            pos_offset = len(bin_buf)
            min_v = [min(v[c] for v in verts) for c in range(3)]
            max_v = [max(v[c] for v in verts) for c in range(3)]
            for v in verts:
                bin_buf.extend(struct.pack("<3f", *v))
            pos_bv = len(buffer_views)
            buffer_views.append({"buffer": 0, "byteOffset": pos_offset, "byteLength": len(verts) * 12, "target": 34962})
            pos_acc = len(accessors)
            accessors.append({
                "bufferView": pos_bv, "componentType": 5126, "count": len(verts),
                "type": "VEC3", "min": min_v, "max": max_v,
            })

            # Normals
            _pad4()
            nrm_offset = len(bin_buf)
            for n in norms:
                bin_buf.extend(struct.pack("<3f", *n))
            nrm_bv = len(buffer_views)
            buffer_views.append({"buffer": 0, "byteOffset": nrm_offset, "byteLength": len(norms) * 12, "target": 34962})
            nrm_acc = len(accessors)
            accessors.append({"bufferView": nrm_bv, "componentType": 5126, "count": len(norms), "type": "VEC3"})

            # Indices
            _pad4()
            ind_offset = len(bin_buf)
            for i in indices:
                bin_buf.extend(struct.pack("<H", i))
            ind_bv = len(buffer_views)
            buffer_views.append({"buffer": 0, "byteOffset": ind_offset, "byteLength": len(indices) * 2, "target": 34963})
            ind_acc = len(accessors)
            accessors.append({"bufferView": ind_bv, "componentType": 5123, "count": len(indices), "type": "SCALAR"})

            mat_idx = len(materials)
            materials.append({
                "name": f"mat_{name}",
                "pbrMetallicRoughness": {
                    "baseColorFactor": list(color),
                    "metallicFactor": metallic,
                    "roughnessFactor": roughness,
                },
            })
            mesh_idx = len(meshes)
            meshes.append({
                "name": name,
                "primitives": [{
                    "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc},
                    "indices": ind_acc,
                    "material": mat_idx,
                }],
            })
            nodes.append({"name": name, "mesh": mesh_idx})

        gltf = {
            "asset": {"version": "2.0", "generator": "ICE-GlbSceneBuilder"},
            "scene": 0,
            "scenes": [{"nodes": list(range(len(nodes)))}],
            "nodes": nodes,
            "meshes": meshes,
            "materials": materials,
            "accessors": accessors,
            "bufferViews": buffer_views,
            "buffers": [{"byteLength": len(bin_buf)}],
        }
        json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        while len(json_bytes) % 4 != 0:
            json_bytes += b" "
        _pad4()

        total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
        header = struct.pack("<III", 0x46546C67, 2, total_len)
        json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
        bin_chunk = struct.pack("<II", len(bin_buf), 0x004E4942) + bytes(bin_buf)
        return header + json_chunk + bin_chunk

    def write(self, out_path: Path | str) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.build_bytes())
        return p


def build_anatomical_human_glb(
    out_path: Path | str,
    *,
    height_m: float = 1.75,
    style: AnatomyStyle = "heroic",
    winged: bool = False,
    body_color: RGBA = (0.94, 0.77, 0.30, 1.0),
    metallic: float = 0.86,
    roughness: float = 0.24,
) -> Path:
    """Write a real binary .glb human figure adhering strictly to `anatomy_canon`."""
    p = compute_human_proportions(height_m=height_m, style=style)
    s = p.head_height
    j = p.joints
    b = GlbSceneBuilder()

    # Pelvis, waist, chest, neck, head
    b.add_cylinder((0.0, j["pelvis"][1], 0.0), s * 0.62, s * 0.56, p.pelvis_height, color=body_color, metallic=metallic, roughness=roughness, name="pelvis")
    b.add_cylinder((0.0, j["spine"][1] + p.torso_height * 0.22, 0.0), s * 0.55, s * 0.60, p.torso_height * 0.44, color=body_color, metallic=metallic, roughness=roughness, name="waist")
    b.add_cylinder((0.0, j["spine"][1] + p.torso_height * 0.70, 0.0), s * 0.84, s * 0.55, p.torso_height * 0.58, color=body_color, metallic=metallic, roughness=roughness, name="ribcage")
    b.add_cylinder((0.0, j["neck"][1] + p.neck_height * 0.5, 0.0), s * 0.22, s * 0.26, p.neck_height, color=body_color, metallic=metallic, roughness=roughness, name="neck")
    b.add_cylinder((0.0, j["head"][1] + s * 0.5, 0.0), s * 0.34, s * 0.40, s * 0.96, color=body_color, metallic=metallic, roughness=roughness, name="head")

    for side, sx in (("l", 1.0), ("r", -1.0)):
        hx = j[f"hip_{side}"][0]
        b.add_cylinder((hx, (j[f"hip_{side}"][1] + j[f"knee_{side}"][1]) * 0.5, 0.0), s * 0.30, s * 0.22, p.thigh_length, color=body_color, metallic=metallic, roughness=roughness, name=f"thigh_{side}")
        b.add_cylinder((hx, (j[f"knee_{side}"][1] + j[f"ankle_{side}"][1]) * 0.5, 0.0), s * 0.21, s * 0.15, p.shin_length, color=body_color, metallic=metallic, roughness=roughness, name=f"shin_{side}")
        b.add_box((hx, p.foot_height * 0.5, s * 0.18), (s * 0.30, p.foot_height, s * 0.68), color=body_color, metallic=metallic, roughness=roughness, name=f"foot_{side}")

        ax = j[f"shoulder_{side}"][0]
        b.add_cylinder((ax, (j[f"shoulder_{side}"][1] + j[f"elbow_{side}"][1]) * 0.5, 0.0), s * 0.20, s * 0.16, p.upper_arm_length, color=body_color, metallic=metallic, roughness=roughness, name=f"upper_arm_{side}")
        b.add_cylinder((ax, (j[f"elbow_{side}"][1] + j[f"wrist_{side}"][1]) * 0.5, 0.0), s * 0.15, s * 0.12, p.forearm_length, color=body_color, metallic=metallic, roughness=roughness, name=f"forearm_{side}")

        if winged:
            for f in range(4):
                span = s * (2.6 - f * 0.45)
                b.add_box(
                    (sx * (s * 1.0 + span * 0.42), j["chest"][1] + s * (0.9 - f * 0.48), -s * (0.65 + f * 0.12)),
                    (span, s * 0.38, s * 0.14),
                    color=body_color, metallic=metallic, roughness=roughness, name=f"wing_{side}_{f}",
                )

    if winged:
        b.add_cylinder((0.0, j["chest"][1] + s * 0.25, s * 1.15), s * 0.35, s * 0.35, s * 0.7, color=(0.22, 0.74, 0.97, 1.0), metallic=0.2, roughness=0.1, name="anemo_orb")

    return b.write(out_path)


def build_plaza_arch_glb(out_path: Path | str) -> Path:
    """Write a real binary .glb stone plaza archway asset."""
    b = GlbSceneBuilder()
    stone = (0.78, 0.76, 0.72, 1.0)
    dark = (0.55, 0.53, 0.50, 1.0)
    b.add_box((-3.8, 3.0, 0.0), (1.4, 6.0, 1.6), color=stone, roughness=0.78, name="pillar_l")
    b.add_box((3.8, 3.0, 0.0), (1.4, 6.0, 1.6), color=stone, roughness=0.78, name="pillar_r")
    b.add_box((-3.8, 0.4, 0.0), (1.9, 0.8, 2.0), color=dark, roughness=0.82, name="base_l")
    b.add_box((3.8, 0.4, 0.0), (1.9, 0.8, 2.0), color=dark, roughness=0.82, name="base_r")
    b.add_box((0.0, 6.5, 0.0), (9.8, 1.2, 2.0), color=stone, roughness=0.76, name="lintel")
    b.add_box((0.0, 7.35, 0.0), (10.6, 0.5, 2.4), color=dark, roughness=0.8, name="cornice")
    return b.write(out_path)
