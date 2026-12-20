"""Phase 5: Lightweight Godot 4 playable project scaffolder consuming AssetManifest (.glb)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from ice.studio_router import AssetManifest, save_manifest


def export_godot_project(manifest: AssetManifest, out_dir: Path | str) -> Dict[str, Path]:
    """Create a minimal Godot 4 project folder referencing the manifest's .glb assets."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "assets").mkdir(exist_ok=True)

    project_godot = target / "project.godot"
    project_godot.write_text(
        "; Engine configuration file.\n"
        "config_version=5\n\n"
        "[application]\n"
        f'config/name="{manifest.scene_id}"\n'
        'run/main_scene="res://main.tscn"\n'
        'config/features=PackedStringArray("4.3", "GL Compatibility")\n',
        encoding="utf-8",
    )

    ext_resources = []
    nodes = [
        '[node name="World" type="Node3D"]',
        "",
        '[node name="Sun" type="DirectionalLight3D" parent="."]',
        "transform = Transform3D(0.866, -0.353, 0.353, 0, 0.707, 0.707, -0.5, -0.612, 0.612, 20, 30, 20)",
        "shadow_enabled = true",
        "",
        '[node name="Camera3D" type="Camera3D" parent="."]',
        "transform = Transform3D(1, 0, 0, 0, 0.866, 0.5, 0, -0.5, 0.866, 0, 18, 42)",
        "",
        '[node name="Ground" type="CSGCylinder3D" parent="."]',
        f"radius = {manifest.blueprint.terrain_radius}",
        "height = 2.0",
        "sides = 32",
        "use_collision = true",
        "",
    ]

    for idx, asset in enumerate(manifest.assets, start=1):
        res_id = f"{idx}_{asset.id}"
        res_path = asset.path.replace("\\", "/")
        if not res_path.startswith("res://"):
            res_path = f"res://{res_path}"
        ext_resources.append(f'[ext_resource type="PackedScene" path="{res_path}" id="{res_id}"]')
        px, py, pz = (asset.pos + [0.0, 0.0, 0.0])[:3]
        s = asset.scale
        nodes.extend([
            f'[node name="{asset.id}" parent="." instance=ExtResource("{res_id}")]',
            f"transform = Transform3D({s}, 0, 0, 0, {s}, 0, 0, 0, {s}, {px}, {py}, {pz})",
            "",
        ])

    load_steps = len(ext_resources) + 1
    tscn_lines = [f"[gd_scene load_steps={load_steps} format=3]", "", *ext_resources, "", *nodes]
    main_tscn = target / "main.tscn"
    main_tscn.write_text("\n".join(tscn_lines), encoding="utf-8")

    manifest_path = save_manifest(manifest, target / "manifest.json")
    return {
        "project": project_godot,
        "scene": main_tscn,
        "manifest": manifest_path,
    }
