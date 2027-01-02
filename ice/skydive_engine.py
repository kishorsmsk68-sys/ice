"""Skydive-style fast desktop engine combining:
  - DeskDive pattern : Rust `ice_core` speed (multi-command split + native fs_* ops)
  - Freefall pattern : Safety guardrail requiring confirmation before destructive deletes
  - DSDiveX pattern  : Fast `think=False` local Gemma 4 E2B calls via Ollama
  - Edge Gallery     : Progressive-disclosure `SKILL.md` prompt injection
"""

from __future__ import annotations

import base64
import os
import re
import webbrowser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx
from loguru import logger

from ice.skills_loader import SkillRegistry

_SITE_MAP: Dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "you tube": "https://www.youtube.com",
    "gemini": "https://gemini.google.com",
    "chatgpt": "https://chatgpt.com",
    "chat gpt": "https://chatgpt.com",
    "gmail": "https://mail.google.com",
    "google": "https://www.google.com",
    "github": "https://github.com",
    "whatsapp web": "https://web.whatsapp.com",
}

_APP_MAP: Dict[str, str] = {
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "notepad": "notepad.exe",
    "file explorer": "explorer.exe",
    "explorer": "explorer.exe",
    "chrome": "chrome",
    "edge": "msedge",
    "paint": "mspaint.exe",
    "cmd": "cmd.exe",
}


def split_commands(text: str) -> List[str]:
    """Use Rust `ice_core.split_multi_command` with Python fallback."""
    try:
        import ice_core
        return list(ice_core.split_multi_command(text))
    except ImportError:
        parts = [p.strip() for p in re.split(r"(?i)\s*(?:,\s*(?:and\s+|then\s+)?|\s+and\s+|\s+then\s+|\s+also\s+|\s*&\s*)\s*", text) if p.strip()]
        return parts


def execute_multi_open(
    command: str,
    *,
    open_url_fn: Optional[Callable[[str], Any]] = None,
    open_app_fn: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    """Execute every open/launch target in a multi-app/multi-tab command (never stops at #1)."""
    sub_cmds = split_commands(command)
    opened: List[str] = []
    skipped: List[str] = []

    url_runner = open_url_fn or (lambda u: webbrowser.open_new_tab(u))

    def _default_app(exe: str) -> None:
        if os.name == "nt":
            os.startfile(exe)  # type: ignore[attr-defined]

    app_runner = open_app_fn or _default_app

    for sub in sub_cmds:
        low = sub.lower().strip()
        m = re.match(r"^(?:open|launch|start)\s+(?:the\s+)?(.+)$", low)
        if not m:
            continue
        target = m.group(1).strip()
        if target in _SITE_MAP:
            url_runner(_SITE_MAP[target])
            opened.append(f"url:{target}")
        elif target in _APP_MAP:
            app_runner(_APP_MAP[target])
            opened.append(f"app:{target}")
        else:
            skipped.append(target)

    return {"sub_commands": sub_cmds, "opened": opened, "skipped": skipped}


_last_file_path: Optional[str] = None


def set_last_file_path(path: Optional[str]) -> None:
    global _last_file_path
    _last_file_path = str(path) if path else None


def get_last_file_path() -> Optional[str]:
    return _last_file_path


def _open_local_file(path_str: str) -> Dict[str, Any]:
    target = Path(path_str)
    if not target.exists():
        return {"action": "open_file", "path": path_str, "ok": False, "message": f"File not found: {path_str}"}
    if os.name == "nt":
        os.startfile(str(target))  # type: ignore[attr-defined]
    set_last_file_path(str(target))
    return {"action": "open_file", "path": str(target), "ok": True}


def plan_file_command(command: str) -> Optional[Dict[str, Any]]:
    """Parse a File Explorer command and resolve all target paths before prompting or acting."""
    low = (command or "").strip()
    llow = low.lower()

    # Open explicit local file path: "open that D:\ice\tmp_e2e_renamed.txt"
    m_open_path = re.match(
        r"^(?:open|launch|view)\s+(?:the\s+|that\s+|this\s+)?(?:file\s+)?\"?([a-zA-Z]:[\\/][^\r\n\"]+)\"?$",
        low,
        re.IGNORECASE,
    )
    if m_open_path:
        path = str(Path(m_open_path.group(1).strip().strip('"')).resolve())
        return {"action": "open_file", "path": path}

    # Open recently created/renamed file: "open that file i renamed before"
    if re.match(
        r"^(?:open|launch|view|show)\s+(?:that|the|my)\s+(?:(?:renamed|last|previous|recent|created|new)\s+)?file(?:\s+(?:i|we)\s+(?:just\s+)?(?:renamed|created|made|moved)(?:\s+before|\s+earlier)?)?$",
        llow.strip(" .!?"),
    ):
        if _last_file_path:
            return {"action": "open_file", "path": str(Path(_last_file_path).resolve())}
        return {
            "action": "open_file",
            "path": "",
            "missing_memory": True,
            "message": "I don't remember a recently created or renamed file yet.",
        }

    # List directory: "list files in D:\ice"
    m_list = re.match(r"^(?:list|show)\s+(?:files|folders|dir|directory)?\s*(?:in|at)?\s+\"?([a-zA-Z]:[\\/][^\r\n\"]+)\"?$", low, re.IGNORECASE)
    if m_list:
        path = str(Path(m_list.group(1).strip().strip('"')).resolve())
        return {"action": "list_dir", "path": path}

    # Create folder: "create folder D:\ice\tmp_test"
    m_mkdir = re.match(r"^(?:create|make)\s+(?:a\s+)?(?:folder|directory|dir)\s+(?:at\s+)?\"?([a-zA-Z]:[\\/][^\r\n\"]+)\"?$", low, re.IGNORECASE)
    if m_mkdir:
        path = str(Path(m_mkdir.group(1).strip().strip('"')).resolve())
        return {"action": "create_dir", "path": path}

    # Create file: "create file D:\ice\note.txt"
    m_mkfile = re.match(r"^(?:create|make)\s+(?:a\s+)?file\s+(?:at\s+)?\"?([a-zA-Z]:[\\/][^\r\n\"]+)\"?$", low, re.IGNORECASE)
    if m_mkfile:
        path_obj = Path(m_mkfile.group(1).strip().strip('"')).resolve()
        return {"action": "create_file", "path": str(path_obj), "will_overwrite": path_obj.exists()}

    # Rename / move: "rename D:\ice\a.txt to b.txt" or "move file D:\ice\a.txt to D:\ice\sub\a.txt"
    m_mv = re.match(
        r"^(rename|move)\s+(?:(?:file|folder|dir|path)\s+)?\"?([a-zA-Z]:[\\/][^\r\n\"]+?)\"?\s+(?:to|into)\s+\"?([^\r\n\"]+)\"?$",
        low,
        re.IGNORECASE,
    )
    if m_mv:
        verb = m_mv.group(1).lower()
        src_obj = Path(m_mv.group(2).strip().strip('"')).resolve()
        raw_dst = m_mv.group(3).strip().strip('"')
        dst_obj = Path(raw_dst)
        if not dst_obj.is_absolute():
            dst_obj = src_obj.parent / raw_dst
        dst_obj = dst_obj.resolve()
        kind = "rename" if verb == "rename" and src_obj.parent == dst_obj.parent else "move"
        return {
            "action": "rename_or_move",
            "kind": kind,
            "src": str(src_obj),
            "dst": str(dst_obj),
            "will_overwrite": dst_obj.exists(),
        }

    # Safe delete (Freefall guardrail): "delete file D:\ice\note.txt"
    m_del = re.match(r"^(?:delete|remove)\s+(?:file|folder|dir|path)?\s*\"?([a-zA-Z]:[\\/][^\r\n\"]+)\"?$", low, re.IGNORECASE)
    if m_del:
        target_obj = Path(m_del.group(1).strip().strip('"')).resolve()
        is_dir = target_obj.is_dir()
        file_count: Optional[int] = None
        if is_dir:
            try:
                file_count = sum(1 for item in target_obj.rglob("*") if item.is_file())
            except OSError:
                file_count = None
        return {
            "action": "safe_delete",
            "path": str(target_obj),
            "is_dir": is_dir,
            "file_count": file_count,
        }

    # Search files: "find files named report in D:\ice"
    m_find = re.match(r"^(?:find|search)\s+(?:files?|folders?)\s+(?:named\s+)?\"?([^\s\"]+)\"?\s+in\s+\"?([a-zA-Z]:[\\/][^\r\n\"]+)\"?$", llow)
    if m_find:
        q = m_find.group(1).strip('"')
        root = str(Path(m_find.group(2).strip().strip('"')).resolve())
        return {"action": "find_files", "query": q, "root": root}

    return None


def execute_file_plan(
    plan: Dict[str, Any],
    *,
    confirm_delete: bool = False,
    open_file_fn: Optional[Callable[[str], Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Execute a previously resolved file plan using its exact resolved paths."""
    action = plan.get("action")
    if action == "open_file":
        if plan.get("missing_memory"):
            return {
                "action": "open_file",
                "path": "",
                "ok": False,
                "message": str(plan.get("message", "No remembered file.")),
            }
        path = str(plan["path"])
        if open_file_fn is not None:
            open_file_fn(path)
            set_last_file_path(path)
            return {"action": "open_file", "path": path, "ok": True}
        return _open_local_file(path)

    try:
        import ice_core
    except ImportError:
        return None

    if action == "list_dir":
        path = str(plan["path"])
        entries = ice_core.fs_list_dir(path, 50)
        return {"action": "list_dir", "path": path, "entries": entries, "count": len(entries)}

    if action == "create_dir":
        path = str(plan["path"])
        ok = ice_core.fs_create_dir(path)
        return {"action": "create_dir", "path": path, "ok": ok}

    if action == "create_file":
        path = str(plan["path"])
        ok = ice_core.fs_create_file(path, "")
        if ok:
            set_last_file_path(path)
        return {"action": "create_file", "path": path, "ok": ok}

    if action == "rename_or_move":
        src = str(plan["src"])
        dst = str(plan["dst"])
        ok = ice_core.fs_rename_or_move(src, dst)
        if ok:
            set_last_file_path(dst)
        return {"action": "rename_or_move", "src": src, "dst": dst, "ok": ok}

    if action == "safe_delete":
        path = str(plan["path"])
        # Always run Rust protected-path check without ever calling permanent delete.
        rust_ok, rust_msg = ice_core.fs_safe_delete(path, False)
        if not rust_ok and str(rust_msg).startswith("BLOCKED:"):
            return {"action": "safe_delete", "path": path, "ok": False, "message": rust_msg}
        if not Path(path).exists():
            return {"action": "safe_delete", "path": path, "ok": False, "message": f"Path not found: '{path}'"}
        if not confirm_delete:
            return {
                "action": "safe_delete",
                "path": path,
                "ok": False,
                "message": f"CONFIRM_REQUIRED: move '{path}' to the Recycle Bin",
            }
        try:
            import send2trash
            send2trash.send2trash(path)
        except Exception as exc:
            logger.error(f"[SkydiveFS] Recycle Bin delete failed for '{path}': {exc}")
            return {
                "action": "safe_delete",
                "path": path,
                "ok": False,
                "message": f"Could not move '{path}' to the Recycle Bin ({exc}). Nothing was permanently deleted.",
            }
        if _last_file_path and Path(path).resolve() == Path(_last_file_path).resolve():
            set_last_file_path(None)
        return {"action": "safe_delete", "path": path, "ok": True, "message": f"Moved '{path}' to the Recycle Bin."}

    if action == "find_files":
        q = str(plan["query"])
        root = str(plan["root"])
        hits = ice_core.fs_find_files(root, q, 25)
        return {"action": "find_files", "query": q, "root": root, "hits": hits}

    return None


def handle_file_command(
    command: str,
    *,
    confirm_delete: bool = False,
    open_file_fn: Optional[Callable[[str], Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Run native Rust File Explorer commands (list, find, open, create, rename/move, safe delete)."""
    plan = plan_file_command(command)
    if plan is None:
        return None
    return execute_file_plan(plan, confirm_delete=confirm_delete, open_file_fn=open_file_fn)


def format_file_result(res: Dict[str, Any]) -> str:
    """Format a `handle_file_command` result into concise, TTS-friendly text."""
    action = res.get("action", "")
    if action == "open_file":
        if res.get("ok"):
            return f"Opened {Path(res.get('path', '')).name}."
        return str(res.get("message") or f"Could not open {res.get('path', '')}.")
    if action == "list_dir":
        entries = res.get("entries", [])
        count = res.get("count", len(entries))
        if count == 0:
            return f"Folder {res.get('path', '')} is empty."
        preview = ", ".join(f"{name}/" if is_dir else name for name, is_dir, _ in entries[:10])
        suffix = f" (+{count - 10} more)" if count > 10 else ""
        return f"Found {count} items in {res.get('path', '')}: {preview}{suffix}."
    if action == "find_files":
        hits = res.get("hits", [])
        if not hits:
            return f"No files matching '{res.get('query', '')}' found in {res.get('root', '')}."
        preview = ", ".join(Path(h).name for h in hits[:10])
        suffix = f" (+{len(hits) - 10} more)" if len(hits) > 10 else ""
        return f"Found {len(hits)} matches for '{res.get('query', '')}': {preview}{suffix}."
    if action == "create_dir":
        return f"Created folder {res.get('path', '')}." if res.get("ok") else f"Blocked or failed creating folder {res.get('path', '')}."
    if action == "create_file":
        return f"Created file {res.get('path', '')}." if res.get("ok") else f"Blocked or failed creating file {res.get('path', '')}."
    if action == "rename_or_move":
        if res.get("ok"):
            return f"Moved {res.get('src', '')} to {res.get('dst', '')}."
        return f"Blocked or failed moving {res.get('src', '')} to {res.get('dst', '')}."
    if action == "safe_delete":
        return str(res.get("message", "Delete status unknown."))
    return f"File Explorer ({action}): done."


def ask_gemma4_edge(
    prompt: str,
    *,
    model: str = "gemma4:e2b",
    image_path: Optional[Path | str] = None,
    fast_no_think: bool = True,
    skills: Optional[SkillRegistry] = None,
    timeout_s: float = 60.0,
    keep_alive: Optional[str] = None,
) -> str:
    """Call local Google Edge Gemma 4 model via Ollama with SKILL.md progressive disclosure."""
    reg = skills or SkillRegistry()
    active_skill_prompt = reg.build_active_prompt(prompt, top_k=2)
    system_parts = ["You are ICE, a concise Windows desktop AI assistant."]
    if active_skill_prompt:
        system_parts.append(active_skill_prompt)

    user_msg: Dict[str, Any] = {"role": "user", "content": prompt}
    if image_path is not None:
        img_bytes = Path(image_path).read_bytes()
        user_msg["images"] = [base64.b64encode(img_bytes).decode("ascii")]

    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": "\n\n".join(system_parts)},
            user_msg,
        ],
        "stream": False,
        "think": not fast_no_think,
        "keep_alive": keep_alive if keep_alive is not None else os.environ.get("OLLAMA_KEEP_ALIVE", "30m"),
        "options": {"temperature": 0.2, "num_predict": 512},
    }
    base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    resp = httpx.post(f"{base}/api/chat", json=payload, timeout=timeout_s)
    resp.raise_for_status()
    return str(resp.json()["message"]["content"]).strip()


def parse_edge_gemma_query(command: str) -> Optional[Dict[str, Optional[str]]]:
    """Parse an explicit Edge Gemma / image inspection command without making any network call."""
    if os.environ.get("ICE_EDGE_GEMMA_ENABLED", "1").strip().lower() in ("0", "false", "no"):
        return None
    text = (command or "").strip()
    if not text:
        return None

    m_img = re.match(
        r"^(?:describe|analyze|inspect|read)\s+(?:the\s+)?(?:image|screenshot|picture|photo)\s+\"?([a-zA-Z]:[\\/][^\r\n\"|:]+?\.(?:png|jpe?g|webp|bmp))\"?(?:\s*[:|-]\s*(.+))?$",
        text,
        re.IGNORECASE,
    )
    if m_img:
        img_path = str(Path(m_img.group(1).strip()).resolve())
        prompt = (m_img.group(2) or "Describe the main elements visible in this image concisely.").strip()
        return {"prompt": prompt, "image_path": img_path}

    m_ask = re.match(r"^(?:ask\s+gemma|ask\s+edge|local\s+ai)\s*[:,-]?\s+(.+)$", text, re.IGNORECASE)
    if m_ask:
        return {"prompt": m_ask.group(1).strip(), "image_path": None}
    return None


def try_edge_gemma_query(
    command: str,
    *,
    skills: Optional[SkillRegistry] = None,
    timeout_s: float = 60.0,
) -> Optional[str]:
    """Route explicit local Gemma 4 / image inspection queries to `ask_gemma4_edge`.

    Returns None for normal desktop commands or when Ollama is unavailable so the caller
    falls through cleanly without hijacking apps, WhatsApp, Gmail, or 3D Studio.
    """
    parsed = parse_edge_gemma_query(command)
    if parsed is None:
        return None
    image_path = parsed["image_path"]
    prompt = parsed["prompt"] or ""
    if image_path is not None and not Path(image_path).is_file():
        return f"Image not found: {image_path}"

    try:
        return ask_gemma4_edge(
            prompt,
            image_path=image_path,
            fast_no_think=True,
            skills=skills,
            timeout_s=timeout_s,
        )
    except Exception as exc:
        logger.warning(f"[SkydiveEdge] gemma4:e2b unavailable, falling through: {exc}")
        return None
