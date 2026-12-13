"""Sync D:/ice/deploy/hf_space with the latest ice_cloud/, brains/, and Dockerfile."""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPACE_DIR = ROOT / "deploy" / "hf_space"


def sync_hf_space() -> Path:
    SPACE_DIR.mkdir(parents=True, exist_ok=True)
    for folder in ("brains", "ice_cloud"):
        dst = SPACE_DIR / folder
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(
            ROOT / folder,
            dst,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
    shutil.copy2(ROOT / "pyproject.toml", SPACE_DIR / "pyproject.toml")
    shutil.copy2(ROOT / "deploy" / "cloud" / "Dockerfile", SPACE_DIR / "Dockerfile")

    readme = SPACE_DIR / "README.md"
    if not readme.exists():
        readme.write_text(
            "---\n"
            "title: ICE Cloud 2.0\n"
            "emoji: 🧊\n"
            "colorFrom: blue\n"
            "colorTo: cyan\n"
            "sdk: docker\n"
            "app_port: 7860\n"
            "pinned: false\n"
            "---\n\n"
            "# ICE Cloud 2.0 Control Plane\n\n"
            "Set `ICE_CLOUD_API_TOKEN` in Space **Settings -> Variables and secrets**.\n",
            encoding="utf-8",
        )
    return SPACE_DIR


if __name__ == "__main__":
    out = sync_hf_space()
    print(f"Synced HF Space bundle to: {out}")
