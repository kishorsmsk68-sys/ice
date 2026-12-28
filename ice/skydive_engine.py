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


def handle_file_command(command: str, *, confirm_delete: bool = False) -> Optional[Dict[str, Any]]:
    """Run native Rust File Explorer commands (list, find, create folder/file, safe delete)."""
    low = (command or "").strip()
    llow = low.lower()

    try:
        import ice_core
    except ImportError:
        return None

    # List directory: "list files in D:\ice"
    m_list = re.match(r"^(?:list|show)\s+(?:files|folders|dir|directory)?\s*(?:in|at)?\s+([a-zA-Z]:[\\/][^\r\n]+)$", low, re.IGNORECASE)
    if m_list:
        path = m_list.group(1).strip().strip('"')
        entries = ice_core.fs_list_dir(path, 50)
        return {"action": "list_dir", "path": path, "entries": entries, "count": len(entries)}

    # Create folder: "create folder D:\ice\tmp_test"
    m_mkdir = re.match(r"^(?:create|make)\s+(?:a\s+)?(?:folder|directory|dir)\s+(?:at\s+)?([a-zA-Z]:[\\/][^\r\n]+)$", low, re.IGNORECASE)
    if m_mkdir:
        path = m_mkdir.group(1).strip().strip('"')
        ok = ice_core.fs_create_dir(path)
        return {"action": "create_dir", "path": path, "ok": ok}

    # Create file: "create file D:\ice\note.txt"
    m_mkfile = re.match(r"^(?:create|make)\s+(?:a\s+)?file\s+(?:at\s+)?([a-zA-Z]:[\\/][^\r\n]+)$", low, re.IGNORECASE)
    if m_mkfile:
        path = m_mkfile.group(1).strip().strip('"')
        ok = ice_core.fs_create_file(path, "")
        return {"action": "create_file", "path": path, "ok": ok}

    # Safe delete (Freefall guardrail): "delete file D:\ice\note.txt"
    m_del = re.match(r"^(?:delete|remove)\s+(?:file|folder|dir|path)?\s*([a-zA-Z]:[\\/][^\r\n]+)$", low, re.IGNORECASE)
    if m_del:
        path = m_del.group(1).strip().strip('"')
        ok, msg = ice_core.fs_safe_delete(path, confirm_delete)
        return {"action": "safe_delete", "path": path, "ok": ok, "message": msg}

    # Search files: "find files named report in D:\ice"
    m_find = re.match(r"^(?:find|search)\s+(?:files?|folders?)\s+(?:named\s+)?([^\s]+)\s+in\s+([a-zA-Z]:[\\/][^\r\n]+)$", llow)
    if m_find:
        q, root = m_find.group(1).strip('"'), m_find.group(2).strip().strip('"')
        hits = ice_core.fs_find_files(root, q, 25)
        return {"action": "find_files", "query": q, "root": root, "hits": hits}

    return None


def ask_gemma4_edge(
    prompt: str,
    *,
    model: str = "gemma4:e2b",
    image_path: Optional[Path | str] = None,
    fast_no_think: bool = True,
    skills: Optional[SkillRegistry] = None,
    timeout_s: float = 60.0,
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
        "options": {"temperature": 0.2, "num_predict": 512},
    }
    base = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    resp = httpx.post(f"{base}/api/chat", json=payload, timeout=timeout_s)
    resp.raise_for_status()
    return str(resp.json()["message"]["content"]).strip()
