"""Sculta (Rust headless 3D/CAD) bridge + Blender .glb handoff for ICE & ICE Cloud."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List


def find_sculta_runner() -> List[str] | None:
    """Return the Sculta CLI command prefix (native `sculta` or `npx -y sculta-3d`)."""
    native = shutil.which("sculta")
    if native:
        return [native]
    npx = shutil.which("npx") or shutil.which("npx.cmd") or shutil.which("npx.ps1")
    if npx:
        if npx.lower().endswith(".ps1"):
            npx_cmd = str(Path(npx).with_suffix(".cmd"))
            if Path(npx_cmd).exists():
                return [npx_cmd, "-y", "sculta-3d"]
        return [npx, "-y", "sculta-3d"]
    return None


def is_sculta_available() -> bool:
    return find_sculta_runner() is not None


def run_sculta_pipe(
    pipe_code: str,
    out_dir: str | Path,
    *,
    name: str = "sculta_asset",
    timeout_s: float = 30.0,
) -> Dict[str, Any]:
    """Execute a Sculta-Pipe script and export a watertight .glb file."""
    runner = find_sculta_runner()
    if runner is None:
        return {"ok": False, "error": "Neither sculta nor npx is installed on PATH."}

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c for c in name if c.isalnum() or c in ("_", "-")) or "sculta_asset"
    script_file = out_path / f"{safe_name}.sculta"
    glb_file = out_path / f"{safe_name}.glb"
    script_file.write_text(pipe_code.strip() + "\n", encoding="utf-8")

    cmd = [*runner, "export", str(script_file), "-o", str(glb_file)]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception as exc:
        return {"ok": False, "error": f"Sculta execution failed: {exc}"}

    if proc.returncode != 0 or not glb_file.exists():
        return {
            "ok": False,
            "error": (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip(),
        }
    return {
        "ok": True,
        "glb_path": str(glb_file),
        "script_path": str(script_file),
    }


def run_sculta_pipe_cached(
    pipe_code: str,
    cache_dir: str | Path,
    *,
    timeout_s: float = 30.0,
) -> Dict[str, Any]:
    """Export .glb using SHA-256 cache key so identical Sculta parts reuse in 0 ms."""
    import hashlib

    key = hashlib.sha256(f"sculta:{pipe_code.strip()}".encode("utf-8")).hexdigest()[:16]
    name = f"sculta_{key}"
    cached_glb = Path(cache_dir) / f"{name}.glb"
    if cached_glb.exists():
        return {
            "ok": True,
            "cached": True,
            "cache_key": key,
            "glb_path": str(cached_glb),
        }
    res = run_sculta_pipe(pipe_code, cache_dir, name=name, timeout_s=timeout_s)
    res["cached"] = False
    res["cache_key"] = key
    return res


def blender_import_glb_snippet(glb_path: str, asset_name: str = "ScultaAsset") -> str:
    """Return clean Blender 4.x/5.x Python code to import a Sculta .glb asset."""
    norm = str(glb_path).replace("\\", "/")
    return (
        "import bpy\n"
        f"bpy.ops.wm.gltf_import(filepath={norm!r})\n"
        "if bpy.context.selected_objects:\n"
        f"    bpy.context.selected_objects[0].name = {asset_name!r}\n"
    )
