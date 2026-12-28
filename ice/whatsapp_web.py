"""
ice/whatsapp_web.py
───────────────────
Client for the WhatsApp Sidecar process.
Spawns `whatsapp_sidecar.py` in a separate process to guarantee complete
isolation from the main Ice agent's asyncio event loop.
"""

from __future__ import annotations

import os
import sys
import json
import uuid
import time
import subprocess
import threading
from typing import Any
from loguru import logger
from pathlib import Path

_process: subprocess.Popen | None = None
_proc_lock = threading.Lock()
_responses: dict[str, dict] = {}
_resp_lock = threading.Lock()
_reader_thread: threading.Thread | None = None
_ready_event = threading.Event()


def _reader_loop():
    """Reads JSON responses from the sidecar stdout."""
    global _process, _responses
    while _process and _process.stdout:
        line = _process.stdout.readline()
        if not line:
            break
        try:
            data = json.loads(line)
            req_id = data.get("id")
            if req_id:
                with _resp_lock:
                    _responses[req_id] = data
            elif data.get("type") == "ready":
                _ready_event.set()
                logger.info("[WhatsAppWeb] Sidecar process is ready.")
        except Exception:
            pass
    logger.warning("[WhatsAppWeb] Sidecar process exited.")


def _ensure_process():
    """Starts the sidecar process if it's not running."""
    global _process, _reader_thread
    with _proc_lock:
        if _process is None or _process.poll() is not None:
            script_path = Path(__file__).parent / "whatsapp_sidecar.py"
            _process = subprocess.Popen(
                [sys.executable, str(script_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1  # line buffered
            )
            logger.info("[WhatsAppWeb] Spawned WhatsApp sidecar process.")
            
            _ready_event.clear()
            _reader_thread = threading.Thread(target=_reader_loop, daemon=True)
            _reader_thread.start()

            # Wait dynamically for sidecar ready signal (up to 4s) instead of blind sleep
            _ready_event.wait(timeout=4.0)


def _send_command(action: str, timeout: float = 10.0, **kwargs) -> dict:
    """Sends a JSON command to the sidecar and waits for the response."""
    _ensure_process()
    req_id = str(uuid.uuid4())
    cmd = {"id": req_id, "action": action, **kwargs}
    
    with _proc_lock:
        if not _process or not _process.stdin:
            return {"success": False, "error": "Process dead"}
        try:
            _process.stdin.write(json.dumps(cmd) + "\n")
            _process.stdin.flush()
        except Exception as e:
            return {"success": False, "error": str(e)}

    # Wait for response
    deadline = time.time() + timeout
    while time.time() < deadline:
        with _resp_lock:
            if req_id in _responses:
                return _responses.pop(req_id)
        time.sleep(0.1)
    
    return {"success": False, "error": "Timeout"}


# ── Public API ────────────────────────────────────────────────────────────────

def is_logged_in() -> bool:
    resp = _send_command("ping", timeout=3.0)
    return resp.get("success", False)


def is_available() -> bool:
    """Check if WhatsApp Web sidecar is available and logged in."""
    return is_logged_in()


def open_chat(contact: str) -> bool:
    """Open chat for contact in WhatsApp Web."""
    resp = _send_command("open_chat", timeout=10.0, contact=contact)
    return resp.get("success", False)


def stop() -> None:
    """Cleanly terminate the sidecar process if running."""
    global _process
    with _proc_lock:
        if _process and _process.poll() is None:
            try:
                _process.terminate()
                _process.wait(timeout=2.0)
            except Exception:
                try:
                    _process.kill()
                except Exception:
                    pass
            _process = None


def send_message(contact: str, text: str) -> bool:
    resp = _send_command("send_message", contact=contact, text=text)
    if resp.get("success"):
        logger.info(f"[WhatsAppWeb] ✓ Sent '{text}' to '{contact}' via Sidecar.")
        return True
    logger.warning(f"[WhatsAppWeb] Failed to send message to '{contact}'.")
    return False


def get_unread_chats() -> list[dict[str, str]]:
    resp = _send_command("get_unread")
    if resp.get("success"):
        return resp.get("data", [])
    return []


def execute_action(action_dict: dict[str, Any]) -> bool:
    action = action_dict.get("action")
    params = action_dict.get("params", {})

    if action == "whatsapp_send_message":
        return send_message(params.get("contact", ""), params.get("message", ""))
    elif action == "whatsapp_read_messages":
        # read is rarely used in execute_action directly without fallback
        return True
    return False
