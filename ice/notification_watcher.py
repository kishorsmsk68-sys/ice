"""
ice/notification_watcher.py
───────────────────────────
Background daemon that polls for new messages (Gmail, WhatsApp Web)
and injects notification events into the UI.
"""

from __future__ import annotations

import threading
import time
import queue
from loguru import logger
from typing import Any

class NotificationWatcher:
    def __init__(self, agent: Any):
        self.agent = agent
        self.running = False
        self._thread = None
        self._last_email_id = None
        self._seen_whatsapp_unreads = set()

    def start(self):
        if self.running:
            return
        self.running = True
        self._thread = threading.Thread(target=self._poll_loop, daemon=True, name="NotificationWatcher")
        self._thread.start()
        logger.info("[Watcher] Background notification polling started.")

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _poll_loop(self):
        # Initial delay so it doesn't poll instantly on startup
        time.sleep(10.0)
        
        while self.running:
            try:
                self._check_gmail()
                self._check_whatsapp()
            except Exception as e:
                logger.error(f"[Watcher] Polling error: {e}")
            
            # Poll every 30 seconds
            for _ in range(30):
                if not self.running:
                    break
                time.sleep(1.0)

    def _check_gmail(self):
        try:
            from ice.mcp.runtime import get_mcp_runtime
            runtime = get_mcp_runtime()
            # Fetch latest email via MCP
            result = runtime.call("gmail", "read_latest_message", {})
            if result.is_error or not result.structured_content:
                return
                
            email_data = result.structured_content
            # Structured content might be a dict depending on the MCP schema.
            # Assuming it returns something like {"id": "...", "snippet": "...", "from": "..."}
            # For robustness, just check string rep if not dict
            
            if isinstance(email_data, list) and len(email_data) > 0:
                email_data = email_data[0]
                
            if not isinstance(email_data, dict):
                return
                
            msg_id = email_data.get("id")
            if not msg_id or msg_id == self._last_email_id:
                return
                
            self._last_email_id = msg_id
            
            # Extract fields safely
            headers = email_data.get("headers", {}) or {}
            sender = email_data.get("from") or headers.get("From", "Unknown Sender")
            snippet = email_data.get("snippet", "")
            
            # Fire notification
            self._notify("Gmail", sender, snippet)
            
        except Exception as e:
            logger.debug(f"[Watcher] Gmail poll failed (expected if unauthenticated): {e}")

    def _check_whatsapp(self):
        # WhatsApp Web is disabled based on user preference for Desktop-only
        pass


    def _notify(self, source: str, sender: str, preview: str):
        logger.info(f"[Watcher] New {source} notification from {sender}")
        
        # Format voice announcement
        voice_msg = f"You have a new {source} message from {sender}."
        
        # We need to dispatch this to the UI queue
        app = self.agent._ui.app if hasattr(self.agent, "_ui") and hasattr(self.agent._ui, "app") else None
        if app and hasattr(app, "ui_queue"):
            try:
                # Send approval-like payload for the notification card
                payload = {
                    "action": f"New {source} from {sender}",
                    "reason": preview[:100] + ("..." if len(preview) > 100 else ""),
                    "decision": {"value": None},
                    "done": threading.Event()
                }
                app.ui_queue.put_nowait({"type": "notification", "data": payload})
                
                # Speak it
                from ice.speak import say
                say(voice_msg)
                
                # Wait for user decision (30s timeout)
                answered = payload["done"].wait(timeout=30.0)
                if answered:
                    decision = payload["decision"]["value"]
                    if decision is True:
                        # User clicked "Open"
                        say(f"Opening {source}...")
                        self.agent._runner.enqueue(f"open {source} and show messages from {sender}")
                    else:
                        # User clicked "Ignore"
                        pass
                        
            except queue.Full:
                pass
