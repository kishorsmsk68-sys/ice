"""Dedicated pre-kernel task dispatcher keeping ice/agent.py lean.

Handles optional cloud offload (ICE Cloud 2.0) and lightweight multi-tool 3D Studio
routing (Three.js / Sculta / Godot) while recording context through world_state when present.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Optional

from loguru import logger


def _gate_router_action(
    agent: Any,
    command: str,
    action_type: str,
    params: Optional[dict[str, Any]] = None,
    *,
    confirm_prompt: Optional[str] = None,
) -> tuple[bool, str]:
    """Gate a pre-kernel task_router action through Agent._gate_action or authorize_action."""
    gate_fn = getattr(agent, "_gate_action", None)
    if callable(gate_fn):
        allowed = bool(
            gate_fn(
                command,
                action_type,
                params,
                announce=False,
                confirm_prompt=confirm_prompt,
            )
        )
        msg = "" if allowed else (getattr(agent, "_last_gate_message", "") or "Action cancelled or blocked.")
        return allowed, msg

    try:
        from ice.kernel.models import ActionOrigin, KernelAction
        from ice.kernel.safety import authorize_action

        action = KernelAction(
            action_type=action_type,
            params=dict(params or {}),
            thought=command,
            origin=ActionOrigin.USER,
        )
        confirm_fn = getattr(agent, "_confirm_action", None)
        confirm_cb = None
        if callable(confirm_fn):
            def confirm_cb(atype: str, _p: dict, reason: str) -> bool:
                return bool(confirm_fn(atype, confirm_prompt or reason))

        allowed, verdict = authorize_action(
            command,
            action,
            confirm_cb=confirm_cb,
        )
        if not allowed:
            return False, f"Action cancelled or blocked: {verdict.reason}"
        return True, ""
    except Exception as exc:
        logger.error(f"[TaskRouter] Safety gate error for '{action_type}': {exc}. Failing closed.")
        return False, "I could not verify that action safely, so I stopped it."


def try_cloud_offload(agent: Any, command: str) -> bool:
    """Optionally offload eligible goals to ICE Cloud 2.0 when enabled via env."""
    if os.environ.get("ICE_CLOUD_OFFLOAD_ENABLED", "").strip().lower() not in ("1", "true", "yes"):
        return False
    bridge = getattr(agent, "cloud_bridge", None)
    if bridge is None or not bridge.enabled:
        return False
    allowed_raw = os.environ.get("ICE_CLOUD_OFFLOAD_BRAINS", "research,system").strip().lower()
    allowed_brains = {b.strip() for b in allowed_raw.split(",") if b.strip()}

    routed = bridge.maybe_offload(command, auto_submit=False)
    if not routed or not routed.get("decision"):
        return False
    decision = routed["decision"]
    brain_id = str(decision.get("brain_id", ""))
    if decision.get("needs_clarification"):
        return False
    if "*" not in allowed_brains and "all" not in allowed_brains and brain_id not in allowed_brains:
        return False

    preview = str(command or "")[:200]
    allowed, blocked_msg = _gate_router_action(
        agent,
        command,
        "cloud_upload",
        {"recipient": f"ICE Cloud ({brain_id})", "message": preview},
        confirm_prompt=(
            f"Upload this goal to ICE Cloud ({brain_id})? "
            f"Payload: '{preview}'."
        ),
    )
    if not allowed:
        logger.warning(f"[CloudBridge] {blocked_msg}")
        _emit_and_speak(agent, blocked_msg)
        return True

    submitted = bridge.maybe_offload(command, auto_submit=True)
    if not submitted or not submitted.get("job"):
        return False
    job = submitted["job"]
    job_id = job.get("job_id", "unknown")
    status_str = job.get("status", "QUEUED")
    if status_str == "WAITING":
        msg = f"ICE Cloud queued {brain_id} job {job_id} — awaiting your approval."
    else:
        msg = f"Offloaded to ICE Cloud ({brain_id}, job {job_id})."
    logger.info(f"[CloudBridge] {msg}")
    agent._ui.emit("chat", msg)
    agent._ui.emit("done", True)
    return True


def try_studio_pipeline(agent: Any, command: str) -> bool:
    """Route 3D prompts through the lightweight multi-tool Studio pipeline (Three.js/Sculta/Godot).

    Set ICE_STUDIO_PIPELINE_ENABLED=0 to disable and revert to Blender-only routing.
    Explicit 'in blender' / 'cycles' / '.blend' prompts always pass through to Blender 5.3.
    """
    if os.environ.get("ICE_STUDIO_PIPELINE_ENABLED", "1").strip().lower() in ("0", "false", "no"):
        return False
    low = (command or "").lower()
    create_verbs = ("create", "make", "build", "generate", "design")
    scene_terms = (
        "3d", "mondstadt", "monstadt", "kingdom", "cyberpunk",
        "sculta", "godot", "playable game", "cad ", "fantasy island",
    )
    if not any(v in low for v in create_verbs) or not any(t in low for t in scene_terms):
        return False

    from ice.godot_export import export_godot_project
    from ice.memory.selective_retriever import SelectiveChatRetriever
    from ice.studio_router import AssetManifest, route_3d_request
    from ice.threejs_studio import write_studio_bundle

    mem_ctx = ""
    try:
        mem = SelectiveChatRetriever()
        mem_ctx = mem.format_context(command, topic="3d", top_k=3, max_chars=600)
    except Exception:
        mem_ctx = ""

    route = route_3d_request(command, memory_context=mem_ctx)
    if route.primary_tool == "blender":
        return False

    slug = re.sub(r"[^a-z0-9]+", "_", route.blueprint.theme.lower()).strip("_") or "studio_scene"
    out_root = (Path(os.environ.get("ICE_STUDIO_OUT_DIR", r"D:\ice\outputs\studio")) / slug).resolve()
    manifest = AssetManifest(scene_id=slug, blueprint=route.blueprint, assets=[])

    if route.primary_tool == "godot":
        target_dir = (out_root / "godot").resolve()
        planned_files = [
            target_dir / "project.godot",
            target_dir / "main.tscn",
            target_dir / "manifest.json",
        ]
    elif route.primary_tool == "sculta":
        target_dir = None
        planned_files = []
    else:
        target_dir = out_root
        planned_files = [
            target_dir / "manifest.json",
            target_dir / "index.html",
        ]

    if target_dir is not None:
        existing_paths = [str(p) for p in planned_files if p.exists()]
        if existing_paths:
            allowed, blocked_msg = _gate_router_action(
                agent,
                command,
                "overwrite_file",
                {"paths": existing_paths},
                confirm_prompt=f"Overwrite existing file(s): {', '.join(existing_paths)}?",
            )
        else:
            allowed, blocked_msg = _gate_router_action(
                agent,
                command,
                "create_file",
                {"paths": [str(p) for p in planned_files]},
            )
        if not allowed:
            logger.warning(f"[StudioPipeline] {blocked_msg}")
            _emit_and_speak(agent, blocked_msg)
            return True

    if route.primary_tool == "godot":
        out = export_godot_project(manifest, target_dir)
        msg = f"ICE Studio (Godot) created playable project at {out['project']}"
    elif route.primary_tool == "sculta":
        msg = f"ICE Studio routed CAD request to Sculta ({route.reason})."
    else:
        out = write_studio_bundle(manifest, target_dir)
        msg = f"ICE Studio (Three.js) created interactive scene at {out['html']}"

    # Keep world_state informed when running inside a live Agent instance
    ws: Optional[Any] = getattr(agent, "world_state", None)
    if ws is not None and hasattr(ws, "record_step"):
        try:
            ws.record_step("studio_pipeline", msg)
        except Exception:
            pass

    logger.info(f"[StudioPipeline] {msg}")
    _emit_and_speak(agent, msg)
    return True


def _emit_and_speak(agent: Any, msg: str) -> None:
    """Emit message to UI chat, speak it aloud via TTS, and mark task done."""
    agent._ui.emit("chat", msg)
    try:
        ws = getattr(agent, "world_state", None)
        if ws is not None:
            ws.last_speech = msg
    except Exception:
        pass
    try:
        from ice.speak import say
        say(msg)
    except Exception:
        pass
    agent._ui.emit("done", True)


def _is_loopback_url(url: str) -> bool:
    from urllib.parse import urlsplit
    host = (urlsplit(url if "://" in url else f"http://{url}").hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def try_skydive_fast_path(agent: Any, command: str) -> bool:
    """Handle multi-app opening, native Rust File Explorer ops, and explicit Edge Gemma queries."""
    from ice.skydive_engine import (
        execute_file_plan,
        execute_multi_open,
        format_file_result,
        parse_edge_gemma_query,
        plan_file_command,
        split_commands,
        try_edge_gemma_query,
    )

    # 1. Native Rust File Explorer operations (paths resolved BEFORE asking, acted on directly)
    plan = plan_file_command(command)
    if plan is not None:
        action = plan.get("action", "")
        confirm_delete = False

        if action == "safe_delete":
            target = str(plan["path"])
            if plan.get("is_dir"):
                fc = plan.get("file_count")
                if fc is None:
                    count_text = "an unknown number of files"
                elif fc == 1:
                    count_text = "1 file"
                else:
                    count_text = f"{fc} files"
                prompt_text = (
                    f"Permanently delete folder '{target}' containing {count_text}? "
                    "This is permanent and cannot be undone (does not use the Recycle Bin)."
                )
            else:
                prompt_text = (
                    f"Permanently delete '{target}'? "
                    "This is permanent and cannot be undone (does not use the Recycle Bin)."
                )
            allowed, blocked_msg = _gate_router_action(
                agent,
                command,
                "delete_file",
                {"path": target, "is_dir": bool(plan.get("is_dir"))},
                confirm_prompt=prompt_text,
            )
            if not allowed:
                logger.info(f"[SkydiveFS] {blocked_msg}")
                _emit_and_speak(agent, blocked_msg)
                return True
            confirm_delete = True

        elif action == "rename_or_move":
            src = str(plan["src"])
            dst = str(plan["dst"])
            kind = str(plan.get("kind", "move"))
            action_type = "rename_file" if kind == "rename" else "move_file"
            verb = "Rename" if kind == "rename" else "Move"
            prompt_text = (
                f"{verb} '{src}' to '{dst}' (will overwrite existing '{dst}')?"
                if plan.get("will_overwrite")
                else f"{verb} '{src}' to '{dst}'?"
            )
            allowed, blocked_msg = _gate_router_action(
                agent,
                command,
                action_type,
                {"src": src, "dst": dst},
                confirm_prompt=prompt_text,
            )
            if not allowed:
                logger.info(f"[SkydiveFS] {blocked_msg}")
                _emit_and_speak(agent, blocked_msg)
                return True

        elif action == "create_file":
            target = str(plan["path"])
            if plan.get("will_overwrite"):
                allowed, blocked_msg = _gate_router_action(
                    agent,
                    command,
                    "overwrite_file",
                    {"path": target},
                    confirm_prompt=f"Overwrite existing file '{target}'?",
                )
            else:
                allowed, blocked_msg = _gate_router_action(
                    agent,
                    command,
                    "create_file",
                    {"path": target},
                )
            if not allowed:
                logger.info(f"[SkydiveFS] {blocked_msg}")
                _emit_and_speak(agent, blocked_msg)
                return True

        elif action == "create_dir":
            target = str(plan["path"])
            allowed, blocked_msg = _gate_router_action(
                agent,
                command,
                "create_dir",
                {"path": target},
            )
            if not allowed:
                logger.info(f"[SkydiveFS] {blocked_msg}")
                _emit_and_speak(agent, blocked_msg)
                return True

        try:
            fs_res = execute_file_plan(plan, confirm_delete=confirm_delete)
        except OSError as exc:
            msg = f"File Explorer error: {exc}"
            logger.warning(f"[SkydiveFS] {msg}")
            _emit_and_speak(agent, msg)
            return True

        if fs_res is not None:
            msg = format_file_result(fs_res)
            logger.info(f"[SkydiveFS] {msg}")
            _emit_and_speak(agent, msg)
            return True

    # 2. Multi-app / multi-tab open commands (allowlisted URLs/apps only; no file writes/uploads)
    low = (command or "").lower().strip()
    if low.startswith(("open ", "launch ", "start ")):
        parts = split_commands(command)
        if len(parts) >= 2:
            res = execute_multi_open(command)
            if res["opened"]:
                labels = [item.split(":", 1)[-1] for item in res["opened"]]
                msg = f"Opened {', '.join(labels)}."
                if res["skipped"]:
                    msg += f" Skipped {', '.join(res['skipped'])}."
                logger.info(f"[SkydiveMultiOpen] {msg}")
                _emit_and_speak(agent, msg)
                return True

    # 3. Explicit Edge Gemma 4 queries (local loopback unprompted; remote OLLAMA_HOST gated)
    parsed_edge = parse_edge_gemma_query(command)
    if parsed_edge is not None:
        ollama_base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        if not _is_loopback_url(ollama_base):
            img_note = f", image='{parsed_edge['image_path']}'" if parsed_edge.get("image_path") else ""
            prompt_preview = (parsed_edge.get("prompt") or "")[:200]
            allowed, blocked_msg = _gate_router_action(
                agent,
                command,
                "cloud_upload",
                {
                    "recipient": ollama_base,
                    "message": f"prompt='{prompt_preview}'{img_note}",
                },
                confirm_prompt=(
                    f"Send query to remote Ollama host '{ollama_base}'? "
                    f"Payload: prompt='{prompt_preview}'{img_note}."
                ),
            )
            if not allowed:
                logger.warning(f"[SkydiveEdge] {blocked_msg}")
                _emit_and_speak(agent, blocked_msg)
                return True

        edge_reply = try_edge_gemma_query(command)
        if edge_reply is not None:
            logger.info(f"[SkydiveEdge] {edge_reply[:120]}")
            _emit_and_speak(agent, edge_reply)
            return True
    return False


def dispatch_pre_kernel(agent: Any, command: str) -> bool:
    """Unified pre-kernel dispatch hook called by Agent._execute_task."""
    return (
        try_skydive_fast_path(agent, command)
        or try_cloud_offload(agent, command)
        or try_studio_pipeline(agent, command)
    )
