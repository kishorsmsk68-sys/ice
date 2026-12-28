"""
ice/whatsapp_baileys.py
───────────────────────
Python bridge to the Baileys WhatsApp Node.js sidecar.

Manages the Node.js child process lifecycle, communicates via
newline-delimited JSON on stdin/stdout, and exposes full WhatsApp capabilities:
- Text messages
- Media files (images, documents, PDFs, video)
- Voice notes (PTT)
- Reactions
- Contact & group search
- Phone registration checks
- Headless, persistent authentication (auth_info/)

QR Code Flow (first use):
  1. Start ICE AI (or run: python -m ice.whatsapp_baileys --login)
  2. A QR code prints in the terminal and emits to UI.
  3. Scan it with WhatsApp Mobile -> Linked Devices -> Link a Device.
  4. Auth credentials persist in D:/ice/baileys_sidecar/auth_info/
  5. Subsequent runs connect automatically in background.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from loguru import logger

# ── Process state ─────────────────────────────────────────────────────────────

_process: subprocess.Popen | None = None
_proc_lock = threading.Lock()
_is_ready = False
_ready_event = threading.Event()
_user_info: dict[str, Any] = {}
_responses: dict[str, dict] = {}
_resp_lock = threading.Lock()
_reader_thread: threading.Thread | None = None
_qr_callback: Optional[Callable[[str], None]] = None

# ── Path resolution ───────────────────────────────────────────────────────────

_SIDECAR_DIR = Path(__file__).parent.parent / "baileys_sidecar"
_SIDECAR_SCRIPT = _SIDECAR_DIR / "index.js"


def _find_node() -> str:
    """Find the node executable."""
    import shutil
    found = shutil.which("node")
    if found:
        return found
    for path in [
        r"C:\Program Files\nodejs\node.exe",
        r"C:\Program Files (x86)\nodejs\node.exe",
    ]:
        if os.path.exists(path):
            return path
    return "node"


# ── Reader thread ─────────────────────────────────────────────────────────────

def _reader_loop() -> None:
    """Reads JSON lines from the Node.js sidecar stdout."""
    global _process, _is_ready, _user_info

    while _process and _process.stdout:
        try:
            line = _process.stdout.readline()
        except Exception:
            break
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except Exception:
            logger.debug(f"[Baileys] Non-JSON stdout: {line[:120]}")
            continue

        msg_type = data.get("type")
        req_id = data.get("id")

        if msg_type == "ready":
            _is_ready = True
            _user_info = data.get("user") or {}
            _ready_event.set()
            user_phone = _user_info.get("id", "").split(":")[0] if _user_info else "active"
            logger.success(f"[Baileys] WhatsApp connected and ready (User: {user_phone}).")

        elif msg_type == "qr":
            qr_data = data.get("data", "")
            logger.info("[Baileys] QR code received — scan with WhatsApp mobile app.")
            try:
                from ice.ui_server import get_ui
                get_ui().emit("whatsapp_qr", qr_data)
            except Exception:
                pass
            if _qr_callback:
                try:
                    _qr_callback(qr_data)
                except Exception:
                    pass

        elif msg_type == "disconnected":
            _is_ready = False
            _ready_event.clear()
            logger.warning(
                f"[Baileys] WhatsApp disconnected (code={data.get('code')}). "
                f"Will reconnect: {data.get('willReconnect', False)}"
            )

        elif msg_type == "incoming_message":
            from_jid = data.get("from", "")
            text = data.get("text", "")
            logger.info(f"[Baileys] Incoming message from {from_jid}: {text[:80]}")
            try:
                from ice.ui_server import get_ui
                get_ui().emit("whatsapp_incoming", data)
            except Exception:
                pass

        elif msg_type in ("error", "fatal"):
            logger.error(f"[Baileys] Sidecar error: {data.get('message', '')}")

        elif req_id:
            with _resp_lock:
                _responses[req_id] = data

    logger.warning("[Baileys] Sidecar reader loop ended.")
    _is_ready = False
    _ready_event.clear()


# ── Process management ────────────────────────────────────────────────────────

def _ensure_process() -> bool:
    """Start the Baileys sidecar if not running. Returns True if running/started."""
    global _process, _reader_thread, _is_ready

    with _proc_lock:
        if _process is not None and _process.poll() is None:
            return True

        if not _SIDECAR_SCRIPT.exists():
            logger.error(f"[Baileys] Sidecar not found at {_SIDECAR_SCRIPT}.")
            return False

        if not (_SIDECAR_DIR / "node_modules").exists():
            logger.warning("[Baileys] node_modules missing — installing via npm...")
            try:
                subprocess.run(
                    ["npm", "install"],
                    cwd=str(_SIDECAR_DIR),
                    capture_output=True,
                    timeout=120,
                    check=True,
                )
                logger.success("[Baileys] npm install complete.")
            except Exception as e:
                logger.error(f"[Baileys] npm install failed: {e}")
                return False

        node = _find_node()
        logger.info(f"[Baileys] Spawning sidecar: {node} {_SIDECAR_SCRIPT}")
        try:
            _process = subprocess.Popen(
                [node, str(_SIDECAR_SCRIPT)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,  # Leave stderr connected so QR displays in console!
                text=True,
                bufsize=1,
                cwd=str(_SIDECAR_DIR),
            )
        except Exception as e:
            logger.error(f"[Baileys] Failed to launch Node process: {e}")
            return False

        _is_ready = False
        _ready_event.clear()

        _reader_thread = threading.Thread(target=_reader_loop, daemon=True, name="baileys-reader")
        _reader_thread.start()

    return True


def _send_command(action: str, timeout: float = 30.0, **kwargs) -> dict:
    """Send a JSON command to the sidecar and wait synchronously for response."""
    if not _ensure_process():
        return {"success": False, "error": "Sidecar process not running"}

    req_id = str(uuid.uuid4())
    cmd = {"id": req_id, "action": action, **kwargs}

    with _proc_lock:
        if not _process or not _process.stdin or _process.poll() is not None:
            return {"success": False, "error": "Sidecar process is dead"}
        try:
            _process.stdin.write(json.dumps(cmd) + "\n")
            _process.stdin.flush()
        except Exception as e:
            return {"success": False, "error": str(e)}

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with _resp_lock:
            if req_id in _responses:
                return _responses.pop(req_id)
        time.sleep(0.04)

    return {"success": False, "error": f"Timeout waiting for Baileys response after {timeout}s"}


# ── Public Bridge API ─────────────────────────────────────────────────────────

def start() -> None:
    """Start the Baileys sidecar asynchronously. Safe to call multiple times."""
    _ensure_process()


def wait_for_ready(timeout: float = 60.0) -> bool:
    """Block until WhatsApp is connected or timeout expires."""
    _ensure_process()
    if _is_ready:
        return True
    return _ready_event.wait(timeout=timeout)


def is_connected() -> bool:
    """Check if WhatsApp is connected and authenticated."""
    return _is_ready


def ping() -> bool:
    """Query sidecar health."""
    resp = _send_command("ping", timeout=5.0)
    return resp.get("connected", False)


def get_status() -> dict:
    """Return comprehensive connection and sync status."""
    resp = _send_command("status", timeout=5.0)
    if resp.get("success"):
        return {
            "connected": resp.get("connected", False),
            "user": resp.get("user") or _user_info,
            "contacts_count": resp.get("contacts_count", 0),
            "chats_count": resp.get("chats_count", 0),
        }
    return {"connected": _is_ready, "user": _user_info, "contacts_count": 0, "chats_count": 0}


def send_message(contact: str, text: str, timeout: float = 35.0) -> dict:
    """Send text message to contact (phone number, contact name, or group JID)."""
    if not _is_ready and not wait_for_ready(timeout=10.0):
        return {"success": False, "error": "WhatsApp not connected. Scan QR code to log in."}
    return _send_command("send_message", timeout=timeout, contact=contact, text=text)


def send_message_safe(contact: str, text: str) -> bool:
    """Boolean wrapper for send_message."""
    try:
        res = send_message(contact, text)
        return bool(res.get("success", False))
    except Exception as e:
        logger.error(f"[Baileys] send_message_safe error: {e}")
        return False


def send_media(contact: str, media_path: str, caption: str = "", timeout: float = 60.0) -> dict:
    """Send media file (image, video, document, audio) to contact."""
    if not _is_ready and not wait_for_ready(timeout=10.0):
        return {"success": False, "error": "WhatsApp not connected"}
    return _send_command("send_media", timeout=timeout, contact=contact, media_path=media_path, caption=caption)


def send_media_safe(contact: str, media_path: str, caption: str = "") -> bool:
    """Boolean wrapper for send_media."""
    try:
        res = send_media(contact, media_path, caption)
        return bool(res.get("success", False))
    except Exception as e:
        logger.error(f"[Baileys] send_media_safe error: {e}")
        return False


def send_voice_note(contact: str, audio_path: str, duration_s: float = 5.0, timeout: float = 45.0) -> dict:
    """Send audio as WhatsApp voice note (PTT)."""
    if not _is_ready and not wait_for_ready(timeout=10.0):
        return {"success": False, "error": "WhatsApp not connected"}
    return _send_command("send_voice_note", timeout=timeout, contact=contact, audio_path=audio_path)


def send_voice_note_safe(contact: str, audio_path: str, duration_s: float = 5.0) -> bool:
    """Boolean wrapper for send_voice_note."""
    try:
        res = send_voice_note(contact, audio_path, duration_s)
        return bool(res.get("success", False))
    except Exception as e:
        logger.error(f"[Baileys] send_voice_note_safe error: {e}")
        return False


def react(contact: str, message_id: str, reaction: str = "👍") -> dict:
    """React to a message with an emoji."""
    if not _is_ready and not wait_for_ready(timeout=5.0):
        return {"success": False, "error": "WhatsApp not connected"}
    return _send_command("react", timeout=15.0, contact=contact, message_id=message_id, reaction=reaction)


def check_phone_registered(phone: str) -> dict:
    """Check if a phone number is registered on WhatsApp."""
    if not _is_ready and not wait_for_ready(timeout=5.0):
        return {"success": False, "error": "WhatsApp not connected"}
    return _send_command("check_number", timeout=15.0, phone=phone)


def search_contacts(query: str = "") -> list[dict]:
    """Search cached contacts and groups by name or phone."""
    resp = _send_command("search_contacts", timeout=10.0, query=query)
    if resp.get("success"):
        return resp.get("results", [])
    return []


def logout() -> bool:
    """Log out and reset auth keys."""
    resp = _send_command("logout", timeout=15.0)
    return bool(resp.get("success", False))


def set_qr_callback(fn: Callable[[str], None]) -> None:
    """Register UI callback for QR code updates."""
    global _qr_callback
    _qr_callback = fn


def stop() -> None:
    """Cleanly terminate the sidecar process."""
    global _process
    with _proc_lock:
        if _process:
            try:
                _process.terminate()
                _process.wait(timeout=3.0)
            except Exception:
                try:
                    _process.kill()
                except Exception:
                    pass
            _process = None


# ── Interactive CLI ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ICE AI — Baileys WhatsApp Utility")
    parser.add_argument("--login", action="store_true", help="Start sidecar and wait for QR scan login")
    parser.add_argument("--status", action="store_true", help="Check WhatsApp connection status")
    parser.add_argument("--send", nargs=2, metavar=("CONTACT", "MESSAGE"), help="Send a WhatsApp text message")
    parser.add_argument("--media", nargs=2, metavar=("CONTACT", "FILEPATH"), help="Send a media file to contact")
    parser.add_argument("--caption", default="", help="Caption for media send")
    parser.add_argument("--check", metavar="PHONE", help="Check if phone number is on WhatsApp")
    parser.add_argument("--search", metavar="QUERY", help="Search synced contacts/chats")
    parser.add_argument("--logout", action="store_true", help="Unlink WhatsApp session")
    args = parser.parse_args()

    print("══════════════════════════════════════════════════════════════")
    print("           ICE AI — WhatsApp Baileys Service                  ")
    print("══════════════════════════════════════════════════════════════")

    if args.status:
        start()
        print("Connecting to sidecar...")
        time.sleep(2.0)
        status = get_status()
        print(f"Connected:      {status['connected']}")
        if status['connected']:
            user = status.get('user', {})
            print(f"Account:        {user.get('id', 'Unknown')}")
            print(f"Push Name:      {user.get('name', 'N/A')}")
            print(f"Synced Contacts: {status.get('contacts_count', 0)}")
            print(f"Synced Chats:   {status.get('chats_count', 0)}")
        else:
            print("Status: Offline or waiting for QR scan.")
        stop()
        return

    if args.login:
        print("Starting Baileys sidecar. If not already logged in, a QR code will display below:")
        start()
        try:
            ready = wait_for_ready(timeout=180.0)
            if ready:
                print("\n✅ Successfully connected to WhatsApp!")
                status = get_status()
                user = status.get('user', {})
                print(f"Logged in as: {user.get('id', 'Unknown')}")
            else:
                print("\n❌ Timed out waiting for login QR scan.")
        except KeyboardInterrupt:
            print("\nAborted by user.")
        finally:
            stop()
        return

    if args.send:
        contact, message = args.send
        print(f"Sending message to '{contact}'...")
        start()
        wait_for_ready(timeout=15.0)
        res = send_message(contact, message)
        if res.get("success"):
            print(f"✅ Message sent successfully! ID: {res.get('message_id')}")
        else:
            print(f"❌ Failed to send: {res.get('error')}")
        stop()
        return

    if args.media:
        contact, path = args.media
        print(f"Sending media '{path}' to '{contact}'...")
        start()
        wait_for_ready(timeout=15.0)
        res = send_media(contact, path, caption=args.caption)
        if res.get("success"):
            print(f"✅ Media sent successfully! ID: {res.get('message_id')}")
        else:
            print(f"❌ Failed to send media: {res.get('error')}")
        stop()
        return

    if args.check:
        start()
        wait_for_ready(timeout=10.0)
        res = check_phone_registered(args.check)
        if res.get("success"):
            exists = res.get("exists")
            print(f"Phone {args.check}: {'Registered on WhatsApp (' + res.get('jid', '') + ')' if exists else 'NOT on WhatsApp'}")
        else:
            print(f"Check failed: {res.get('error')}")
        stop()
        return

    if args.search:
        start()
        wait_for_ready(timeout=10.0)
        results = search_contacts(args.search)
        print(f"Found {len(results)} matching contacts/chats:")
        for r in results:
            print(f" - [{r.get('type')}] {r.get('name')} ({r.get('jid')})")
        stop()
        return

    if args.logout:
        start()
        res = logout()
        print("Logged out successfully." if res else "Logout failed.")
        stop()
        return

    parser.print_help()


if __name__ == "__main__":
    main()
