"""Production tests for ICE Anime/3D Movie Director & Visual Quality Critic."""

from __future__ import annotations

import json

from PIL import Image

from ice.director_engine import critique_scene_manifest, plan_movie, save_movie_plan
from ice.studio_router import AssetManifest, AssetRef, SceneBlueprint
from ice.threejs_studio import build_threejs_studio_html


def test_plan_movie_builds_multi_shot_anime_plan_and_saves_shots_json(tmp_path):
    plan = plan_movie(
        "Create an anime movie scene in Mondstadt with a hero character, giant winged statue, and 52 houses at sunset",
        render_mode="anime_toon",
        anatomy_style="anime",
    )
    assert plan.render_mode == "anime_toon"
    assert len(plan.shots) == 4
    assert plan.total_duration_s > 10.0
    ids = {a.id for a in plan.manifest.assets}
    assert "central_statue" in ids
    assert "hero_character" in ids

    saved = save_movie_plan(plan, tmp_path)
    loaded = json.loads(saved.read_text(encoding="utf-8"))
    assert loaded["movie_id"] == plan.movie_id
    assert len(loaded["shots"]) == 4


def test_critic_audits_grounding_scale_and_frame_exposure(tmp_path):
    # Clean manifest -> PASS
    good = AssetManifest(
        scene_id="good_scene",
        blueprint=SceneBlueprint(central_statue=True, houses=52),
        assets=[AssetRef(id="statue", source="mesh3d_colab", path="assets/statue.glb", pos=[0, 2.3, 0], scale=1.0)],
    )
    rep_good = critique_scene_manifest(good)
    assert rep_good.verdict == "PASS"
    assert rep_good.score == 100.0
    assert rep_good.metrics["statue_head_count"] == 8.0

    # Bad manifest (sunken + invalid scale) -> FAIL
    bad = AssetManifest(
        scene_id="bad_scene",
        blueprint=SceneBlueprint(central_statue=False),
        assets=[
            AssetRef(id="sunk", source="sculta", path="assets/a.glb", pos=[0, -2.0, 0], scale=1.0),
            AssetRef(id="huge", source="sculta", path="assets/b.glb", pos=[0, 0.0, 0], scale=99.0),
        ],
    )
    rep_bad = critique_scene_manifest(bad)
    assert rep_bad.verdict == "FAIL"
    assert rep_bad.score < 70.0

    # Dark flat rendered frame -> WARN visual_frame findings
    dark_img = tmp_path / "dark_frame.png"
    Image.new("RGB", (64, 64), (10, 10, 10)).save(dark_img)
    rep_dark = critique_scene_manifest(good, frame_image_path=dark_img)
    assert rep_dark.verdict == "WARN"
    assert any(f.category == "visual_frame" for f in rep_dark.findings)


def test_threejs_studio_includes_anime_toon_cel_shader_toggle():
    plan = plan_movie("Create a Mondstadt city with 52 houses and giant statue")
    html = build_threejs_studio_html(plan.manifest)
    assert "MeshToonMaterial" in html
    assert "toggleToon" in html
    assert "Anime Toon" in html
    assert "standIns" in html
    assert "sunDir" in html
    assert "trunkInst" in html
    assert "capture" in html


def test_critic_catches_missing_glb_and_overlapping_assets(tmp_path):
    m_missing = AssetManifest(
        scene_id="missing_glb_scene",
        blueprint=SceneBlueprint(central_statue=False),
        assets=[AssetRef(id="statue", source="mesh3d_colab", path="assets/does_not_exist.glb", pos=[0, 0, 0], scale=1.0)],
    )
    rep_miss = critique_scene_manifest(m_missing, studio_dir=tmp_path)
    assert rep_miss.verdict == "FAIL"
    assert any("does_not_exist.glb" in f.message for f in rep_miss.findings)

    m_overlap = AssetManifest(
        scene_id="overlap_scene",
        blueprint=SceneBlueprint(central_statue=False),
        assets=[
            AssetRef(id="a", source="sculta", path="assets/a.glb", pos=[0.0, 0.0, 0.0], scale=1.0),
            AssetRef(id="b", source="sculta", path="assets/b.glb", pos=[0.5, 0.0, 0.5], scale=1.0),
        ],
    )
    rep_ov = critique_scene_manifest(m_overlap)
    assert rep_ov.verdict == "WARN"
    assert any("overlap" in f.message for f in rep_ov.findings)
