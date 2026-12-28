"""
ice/notification_watcher.py
───────────────────────────
Background daemon that polls for new messages (Gmail, WhatsApp Web)
and injects notification events into the UI.
"""

from __future__ import annotations

import re
import threading
import time
import queue
from loguru import logger
from typing import Any

class NotificationWatcher:
    def __init__(self, agent: Any, callback: Any = None):
        self.agent = agent
        self.callback = callback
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
            sender_raw = email_data.get("from") or headers.get("From", "Unknown Sender")
            if "<" in sender_raw and ">" in sender_raw:
                sender_name = re.sub(r"<[^>]+>", "", sender_raw).strip(" \"'")
                sender = sender_name or sender_raw.strip()
            else:
                sender = sender_raw.strip()

            subject = email_data.get("subject") or headers.get("Subject", "")
            snippet = email_data.get("snippet", "") or subject or "new email"

            # Fire notification
            self._notify("Gmail", sender, snippet)

        except Exception as e:
            logger.debug(f"[Watcher] Gmail poll failed (expected if unauthenticated): {e}")

    def _check_whatsapp(self):
        # Native Windows check for WhatsApp Desktop unread notifications
        try:
            import win32gui
            titles = []
            def _enum(hwnd, _):
                if win32gui.IsWindowVisible(hwnd):
                    t = win32gui.GetWindowText(hwnd)
                    if t and "whatsapp" in t.lower():
                        titles.append(t)
            win32gui.EnumWindows(_enum, None)
            for title in titles:
                # Check for unread indicators like "(1) WhatsApp", "WhatsApp (3)", "(2) John Doe - WhatsApp"
                match = re.search(r"\((\d+)\)", title)
                if match:
                    count = match.group(1)
                    key = f"wa_unread_{count}_{title}"
                    if key not in self._seen_whatsapp_unreads:
                        self._seen_whatsapp_unreads.add(key)
                        # Extract sender name from the window title
                        # e.g. "John Doe (2) - WhatsApp" or "(2) John Doe - WhatsApp"
                        sender = "a contact"
                        leading_match = re.match(r"^\(\d+\)\s*(.+?)(?:\s*[-–]\s*WhatsApp)?$", title.strip(), re.IGNORECASE)
                        trailing_match = re.match(r"^(.+?)\s*\(\d+\)", title.strip())
                        if leading_match:
                            candidate = leading_match.group(1).strip(" -–")
                            if candidate and candidate.lower() not in {"whatsapp", ""}:
                                sender = candidate
                        elif trailing_match:
                            candidate = trailing_match.group(1).strip(" -–")
                            if candidate and candidate.lower() not in {"whatsapp", ""}:
                                sender = candidate
                        # Try to get a toast / notification snippet via Win32 UI Automation
                        snippet = f"You have {count} unread message(s)."
                        try:
                            toast_snip = self._extract_whatsapp_toast_snippet()
                            if toast_snip:
                                snippet = toast_snip
                        except Exception:
                            pass
                        self._notify("WhatsApp", sender, snippet)
        except Exception as e:
            logger.debug(f"[Watcher] WhatsApp Desktop poll note: {e}")

    def _extract_whatsapp_toast_snippet(self) -> str | None:
        """Try to read the latest WhatsApp toast notification text via UIA."""
        try:
            import comtypes.client
            import comtypes.gen.UIAutomationClient as uia_const
            uia = comtypes.client.CreateObject(
                "{ff48dba4-60ef-4201-aa87-54103eef594e}",
                interface=comtypes.gen.UIAutomationClient.IUIAutomation,
            )
            # Toast notifications live under the shell's notification area
            root = uia.GetRootElement()
            # A quick breadth-first search for toast popup elements
            condition = uia.CreatePropertyCondition(
                uia_const.UIA_ClassNamePropertyId, "Windows.UI.Core.CoreWindow"
            )
            el = root.FindFirst(uia_const.TreeScope_Descendants, condition)
            if el:
                text_cond = uia.CreatePropertyCondition(uia_const.UIA_ControlTypePropertyId, uia_const.UIA_TextControlTypeId)
                texts = el.FindAll(uia_const.TreeScope_Descendants, text_cond)
                parts = []
                for i in range(min(texts.Length, 5)):
                    name = texts.GetElement(i).CurrentName
                    if name:
                        parts.append(name)
                if parts:
                    return " ".join(parts)
        except Exception:
            pass
        return None

    def _notify(self, source: str, sender: str, preview: str):
        logger.info(f"[Watcher] New {source} notification from {sender}")

        # Proactive Butler speech:
        # "Sir, you have a new message from {sender}. Would you like me to read it or prepare a reply?"
        voice_msg = f"Sir, you have a new message from {sender}. Would you like me to read it or prepare a reply?"
        clarification_prompt = voice_msg

        # Speak without blocking
        try:
            from ice.speak import say_async
            say_async(voice_msg)
        except Exception:
            try:
                from ice.speak import say
                threading.Thread(target=say, args=(voice_msg,), daemon=True, name="Watcher-Speak").start()
            except Exception as speak_err:
                logger.warning(f"[Watcher] TTS error: {speak_err}")

        # Trigger notification callback if present
        if callable(getattr(self, "callback", None)):
            try:
                self.callback(source, sender, preview)
            except Exception as cb_err:
                logger.warning(f"[Watcher] Notification callback error: {cb_err}")
        elif hasattr(self.agent, "on_notification") and callable(self.agent.on_notification):
            try:
                self.agent.on_notification(source, sender, preview)
            except Exception as cb_err:
                logger.warning(f"[Watcher] Agent on_notification callback error: {cb_err}")

        # Inject into the agent's pending-clarification slot so the agent awaits user response
        agent = self.agent
        try:
            if hasattr(agent, "_pending_clarification") and agent._pending_clarification is None:
                agent._pending_clarification = {
                    "original": f"handle {source} message from {sender}",
                    "question": clarification_prompt,
                    "source": source,
                    "sender": sender,
                    "preview": preview,
                }
                # Also emit to the UI chat so user sees the question
                if hasattr(agent, "_ui"):
                    agent._ui.emit("chat", clarification_prompt)
                logger.info(f"[Watcher] Pending clarification set for {source} from {sender}.")
        except Exception as agent_err:
            logger.warning(f"[Watcher] Could not set pending_clarification: {agent_err}")

        # Also try the UI notification card if available (non-blocking)
        app = self.agent._ui.app if hasattr(self.agent, "_ui") and hasattr(self.agent._ui, "app") else None
        if app and hasattr(app, "ui_queue"):
            try:
                payload = {
                    "action": f"New {source} from {sender}",
                    "reason": (preview[:100] + "...") if len(preview) > 100 else preview,
                    "decision": {"value": None},
                    "done": threading.Event(),
                }
                app.ui_queue.put_nowait({"type": "notification", "data": payload})
            except queue.Full:
                pass
