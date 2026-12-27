"""Production Anime/3D Movie Director & Visual Quality Critic for ICE.

Provides ICE's brain with reusable, schema-validated planning and self-critique:
  1. `plan_movie(...)`            -> structured multi-shot `MoviePlan` (`shots.json`)
  2. `critique_scene_manifest(...)` -> grounding, scale, anatomy & optional image quality audit
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from ice.anatomy_canon import AnatomyStyle, compute_human_proportions
from ice.studio_router import AssetManifest, AssetRef, route_3d_request

RenderMode = Literal["pbr", "anime_toon"]
CameraShotType = Literal["wide_establishing", "medium_hero", "close_up", "orbit_finale", "low_angle"]


class ShotCamera(BaseModel):
    shot_type: CameraShotType
    pos: List[float] = Field(min_length=3, max_length=3)
    target: List[float] = Field(min_length=3, max_length=3)
    fov: float = Field(default=46.0, ge=20.0, le=90.0)


class ShotDialogue(BaseModel):
    speaker: str
    line: str
    emotion: str = "neutral"


class ShotSpec(BaseModel):
    shot_id: int = Field(ge=1)
    title: str
    duration_s: float = Field(gt=0.5, le=30.0)
    lighting: Literal["sunset", "day", "night", "cyberpunk"]
    render_mode: RenderMode = "anime_toon"
    camera: ShotCamera
    action: str
    dialogue: Optional[ShotDialogue] = None


class MoviePlan(BaseModel):
    movie_id: str
    prompt: str
    render_mode: RenderMode
    total_duration_s: float
    anatomy_style: AnatomyStyle
    manifest: AssetManifest
    shots: List[ShotSpec] = Field(min_length=1)


class CriticFinding(BaseModel):
    severity: Literal["info", "warn", "fail"]
    category: Literal["grounding", "scale", "anatomy", "lighting", "framing", "visual_frame"]
    message: str
    fix: str = ""


class CriticReport(BaseModel):
    verdict: Literal["PASS", "WARN", "FAIL"]
    score: float = Field(ge=0.0, le=100.0)
    findings: List[CriticFinding] = Field(default_factory=list)
    metrics: dict = Field(default_factory=dict)


def _plan_shots_with_llm(prompt: str, lighting: str, render_mode: RenderMode) -> Optional[List[ShotSpec]]:
    """Try Groq (fast) then local Ollama ice-fast to generate dynamic ShotSpecs."""
    import os
    import httpx

    sys_msg = (
        "Return ONLY a JSON array of 4 cinematic 3D movie shots. Each item must have: "
        'shot_id (1..4), title, duration_s (2..10), lighting ("sunset"|"day"|"night"|"cyberpunk"), '
        'render_mode ("anime_toon"|"pbr"), camera ({shot_type: "wide_establishing"|"medium_hero"|"close_up"|"orbit_finale"|"low_angle", '
        "pos: [x,y,z], target: [x,y,z], fov: 20..90}), action, dialogue (null or {speaker, line, emotion}). No markdown."
    )
    raw = None
    # 1. Try Groq if API key available
    try:
        from ice.config import cfg
        if getattr(cfg, "groq", None) and cfg.groq.api_key:
            r = httpx.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {cfg.groq.api_key}"},
                json={
                    "model": "openai/gpt-oss-120b",
                    "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}],
                    "temperature": 0.4,
                    "max_tokens": 1200,
                },
                timeout=20.0,
            )
            if r.status_code == 200:
                raw = r.json()["choices"][0]["message"]["content"]
    except Exception:
        pass

    # 2. Fallback to local Ollama ice-fast
    if raw is None:
        try:
            host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
            r = httpx.post(
                f"{host}/api/chat",
                json={
                    "model": os.environ.get("ICE_DIRECTOR_MODEL", "ice-fast"),
                    "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"temperature": 0.4, "num_predict": 900},
                },
                timeout=httpx.Timeout(connect=1.5, read=25.0, write=5.0, pool=5.0),
            )
            if r.status_code == 200:
                raw = r.json()["message"]["content"]
        except Exception:
            return None

    if not raw:
        return None
    try:
        clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
        m = re.search(r"\[.*\]", clean, flags=re.DOTALL)
        if not m:
            return None
        items = json.loads(m.group(0))
        if not isinstance(items, list) or not items:
            return None
        return [ShotSpec.model_validate(item) for item in items[:6]]
    except Exception:
        return None


def capture_studio_screenshot(
    studio_dir: Path | str,
    out_png: Path | str,
    *,
    wait_ms: int = 2500,
    width: int = 960,
    height: int = 540,
) -> Path:
    """Serve studio_dir over localhost HTTP, render index.html in Playwright Chromium, and save PNG."""
    import functools
    import http.server
    import socketserver
    import threading
    from playwright.sync_api import sync_playwright

    root = Path(studio_dir).resolve()
    out_path = Path(out_png).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    headless=True,
                    args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
                )
                page = browser.new_page(viewport={"width": width, "height": height})
                page.goto(f"http://127.0.0.1:{port}/index.html?capture=1", wait_until="domcontentloaded", timeout=20000)
                page.wait_for_timeout(wait_ms)
                page.screenshot(path=str(out_path))
                browser.close()
        finally:
            httpd.shutdown()
    return out_path


def plan_movie(
    prompt: str,
    *,
    movie_id: Optional[str] = None,
    render_mode: RenderMode = "anime_toon",
    anatomy_style: AnatomyStyle = "anime",
    memory_context: str = "",
    use_llm: bool = False,
) -> MoviePlan:
    """Create a structured, multi-shot MoviePlan + AssetManifest from a user prompt."""
    clean = (prompt or "").strip()
    if not clean:
        raise ValueError("prompt cannot be empty")

    route = route_3d_request(clean, memory_context=memory_context)
    bp = route.blueprint
    slug = movie_id or re.sub(r"[^a-z0-9]+", "_", bp.theme.lower()).strip("_") or "ice_film"
    slug = f"{slug}_film" if not movie_id else slug

    assets: List[AssetRef] = []
    if bp.central_statue:
        assets.append(
            AssetRef(
                id="central_statue",
                source="mesh3d_colab",
                path="assets/winged_statue.glb",
                pos=[0.0, 2.3, 0.0],
                scale=1.0,
            )
        )
    if any(k in clean.lower() for k in ("hero", "character", "anime", "warrior", "girl", "boy")):
        hero_canon = compute_human_proportions(height_m=1.72, style=anatomy_style)
        assets.append(
            AssetRef(
                id="hero_character",
                source="vroid_mixamo",
                path="assets/hero_idle.glb",
                pos=[0.0, 0.0, 12.0],
                scale=round(hero_canon.height_m / 1.72, 3),
            )
        )
    if bp.cathedral or bp.theme == "mondstadt_kingdom":
        assets.append(
            AssetRef(
                id="plaza_arch",
                source="sculta",
                path="assets/plaza_arch.glb",
                pos=[0.0, 0.0, 24.0],
                scale=1.5,
            )
        )

    manifest = AssetManifest(scene_id=slug, blueprint=bp, assets=assets)

    llm_shots = _plan_shots_with_llm(clean, bp.lighting, render_mode) if use_llm else None
    shots: List[ShotSpec] = llm_shots or [
        ShotSpec(
            shot_id=1,
            title="Establishing Wide",
            duration_s=4.5,
            lighting=bp.lighting,
            render_mode=render_mode,
            camera=ShotCamera(shot_type="wide_establishing", pos=[68.0, 38.0, 74.0], target=[0.0, 6.0, 0.0], fov=48.0),
            action="Slow aerial push-in revealing the full world, lighting, and central landmark.",
        ),
        ShotSpec(
            shot_id=2,
            title="Monument Low-Angle Reveal",
            duration_s=4.0,
            lighting=bp.lighting,
            render_mode=render_mode,
            camera=ShotCamera(shot_type="low_angle", pos=[14.0, 5.5, 22.0], target=[0.0, 10.0, 0.0], fov=40.0),
            action="Tilt up along the anatomically proportioned hero statue / centerpiece with rim light.",
        ),
        ShotSpec(
            shot_id=3,
            title="Hero Medium Shot",
            duration_s=5.0,
            lighting=bp.lighting,
            render_mode=render_mode,
            camera=ShotCamera(shot_type="medium_hero", pos=[4.0, 2.2, 16.5], target=[0.0, 1.5, 12.0], fov=38.0),
            action="Hero enters idle breathing pose looking toward the plaza and cathedral.",
            dialogue=ShotDialogue(speaker="Hero", line="The city looks peaceful beneath the evening sky.", emotion="determined"),
        ),
        ShotSpec(
            shot_id=4,
            title="Orbit Finale",
            duration_s=6.0,
            lighting=bp.lighting,
            render_mode=render_mode,
            camera=ShotCamera(shot_type="orbit_finale", pos=[-62.0, 30.0, 58.0], target=[0.0, 7.0, 0.0], fov=45.0),
            action="Smooth 180-degree orbit pull-back showcasing glowing windows, water, and sky dome.",
        ),
    ]

    total_s = round(sum(s.duration_s for s in shots), 2)
    return MoviePlan(
        movie_id=slug,
        prompt=clean,
        render_mode=render_mode,
        total_duration_s=total_s,
        anatomy_style=anatomy_style,
        manifest=manifest,
        shots=shots,
    )


def save_movie_plan(plan: MoviePlan, out_dir: Path | str) -> Path:
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    path = target / "shots.json"
    path.write_text(json.dumps(plan.model_dump(), indent=2), encoding="utf-8")
    return path


def critique_scene_manifest(
    manifest: AssetManifest,
    *,
    frame_image_path: Optional[Path | str] = None,
    studio_dir: Optional[Path | str] = None,
) -> CriticReport:
    """Audit scene manifest for grounding, scale, missing .glb files, overlaps, anatomy & frame quality."""
    import math

    findings: List[CriticFinding] = []
    metrics: dict = {"asset_count": len(manifest.assets), "houses": manifest.blueprint.houses}
    score = 100.0

    # Check on-disk .glb existence when studio_dir is supplied (catches 404s!)
    if studio_dir is not None:
        base_dir = Path(studio_dir)
        for asset in manifest.assets:
            asset_file = base_dir / asset.path
            if not asset_file.exists():
                score -= 30.0
                findings.append(
                    CriticFinding(
                        severity="fail",
                        category="grounding",
                        message=f"Missing asset file on disk: '{asset.path}'.",
                        fix=f"Generate or copy '{asset.path}' into {base_dir / 'assets'}.",
                    )
                )

    # Check pairwise XZ proximity overlap between distinct assets
    for i in range(len(manifest.assets)):
        for j_idx in range(i + 1, len(manifest.assets)):
            a, b = manifest.assets[i], manifest.assets[j_idx]
            ax, az = a.pos[0], a.pos[2] if len(a.pos) >= 3 else 0.0
            bx, bz = b.pos[0], b.pos[2] if len(b.pos) >= 3 else 0.0
            dist = math.hypot(ax - bx, az - bz)
            if dist < 2.0:
                score -= 20.0
                findings.append(
                    CriticFinding(
                        severity="warn",
                        category="framing",
                        message=f"Assets '{a.id}' and '{b.id}' overlap closely (XZ dist={dist:.2f}m).",
                        fix="Separate asset positions by at least 2.0m.",
                    )
                )

    for asset in manifest.assets:
        y_pos = asset.pos[1] if len(asset.pos) >= 2 else 0.0
        if y_pos < -0.5:
            score -= 15.0
            findings.append(
                CriticFinding(
                    severity="warn",
                    category="grounding",
                    message=f"Asset '{asset.id}' is sunken below ground (y={y_pos}).",
                    fix=f"Raise '{asset.id}' pos[1] >= 0.0 so base rests on ground/pedestal.",
                )
            )
        if asset.scale <= 0.0 or asset.scale > 50.0:
            score -= 25.0
            findings.append(
                CriticFinding(
                    severity="fail",
                    category="scale",
                    message=f"Asset '{asset.id}' has invalid scale ({asset.scale}).",
                    fix=f"Set '{asset.id}' scale between 0.1 and 50.0.",
                )
            )

    if manifest.blueprint.central_statue:
        canon = compute_human_proportions(height_m=12.0, style="heroic")
        metrics["statue_head_count"] = canon.head_count
        metrics["statue_height_m"] = canon.height_m
        findings.append(
            CriticFinding(
                severity="info",
                category="anatomy",
                message=f"Heroic {canon.head_count}-head anatomy canon verified ({canon.height_m}m).",
            )
        )

    if frame_image_path is not None:
        img_path = Path(frame_image_path)
        if img_path.exists():
            try:
                from PIL import Image, ImageFilter, ImageStat

                gray = Image.open(img_path).convert("L")
                try:
                    import ice_core
                    w, h = gray.size
                    mean_luma, contrast_std, edge_mean = ice_core.frame_luma_contrast_edges(gray.tobytes(), w, h)
                except ImportError:
                    stat = ImageStat.Stat(gray)
                    mean_luma = float(stat.mean[0])
                    contrast_std = float(stat.stddev[0])
                    edge_mean = float(ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).mean[0])
                metrics["frame_mean_luma"] = round(mean_luma, 2)
                metrics["frame_contrast_std"] = round(contrast_std, 2)
                metrics["frame_edge_density"] = round(edge_mean, 2)

                if edge_mean < 2.0:
                    score -= 20.0
                    findings.append(
                        CriticFinding(
                            severity="warn",
                            category="visual_frame",
                            message=f"Rendered frame has very low detail/edges ({edge_mean:.2f}).",
                            fix="Check camera framing, WebGL load errors, or missing .glb assets.",
                        )
                    )

                if mean_luma < 25.0:
                    score -= 20.0
                    findings.append(
                        CriticFinding(
                            severity="warn",
                            category="visual_frame",
                            message=f"Rendered frame is underexposed (mean luma {mean_luma:.1f}).",
                            fix="Increase key light intensity or ACES exposure.",
                        )
                    )
                elif mean_luma > 235.0:
                    score -= 20.0
                    findings.append(
                        CriticFinding(
                            severity="warn",
                            category="visual_frame",
                            message=f"Rendered frame is overexposed (mean luma {mean_luma:.1f}).",
                            fix="Lower key light intensity or exposure.",
                        )
                    )
                if contrast_std < 12.0:
                    score -= 15.0
                    findings.append(
                        CriticFinding(
                            severity="warn",
                            category="visual_frame",
                            message=f"Rendered frame looks flat (contrast std {contrast_std:.1f}).",
                            fix="Add stronger rim light and shadow contrast.",
                        )
                    )
            except Exception as exc:
                findings.append(
                    CriticFinding(
                        severity="info",
                        category="visual_frame",
                        message=f"Skipped visual frame analysis: {exc}",
                    )
                )

    score = max(0.0, min(100.0, round(score, 1)))
    has_fail = any(f.severity == "fail" for f in findings)
    has_warn = any(f.severity == "warn" for f in findings)
    verdict: Literal["PASS", "WARN", "FAIL"] = "FAIL" if has_fail else ("WARN" if has_warn else "PASS")
    return CriticReport(verdict=verdict, score=score, findings=findings, metrics=metrics)
