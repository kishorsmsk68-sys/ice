"""
ice/tool_router.py
──────────────────
Tool Router (Phase 7).

Matches each ActionDecision to the best execution tool:
  - pyautogui:  Default native OS events (clicks, hotkeys, scroll)
  - playwright: Browser DOM interaction (when pixel click confidence is low)
  - clipboard:  Text input via paste (always most reliable for type actions)
  - webbrowser: URL opening
  - subprocess: Script / shell execution

The router checks confidence scores and world state to make the decision,
so the Executor Agent doesn't need to know about tools at all.
"""

from __future__ import annotations

from loguru import logger

from ice.confidence import THRESHOLD_DOM_FALLBACK
from ice.world_model import WorldState

# Browser app names — when these are active, DOM is available
_BROWSER_APPS = {"chrome", "msedge", "firefox", "brave", "edge", "chromium"}


class ToolRouter:
    """Routes an ActionDecision to the best execution backend."""

    def route(self, decision, world_state: WorldState) -> str:
        """
        Args:
            decision:    ActionDecision from ReasoningAgent
            world_state: Current world state

        Returns:
            Tool name string: "pyautogui" | "playwright" | "clipboard" | "webbrowser"
        """
        action = decision.action
        params = decision.params
        confidence = decision.confidence

        if action == "mcp_call" or action in (
            "reverse_engineer", "inspect_binary", "analyze_app", "decompile",
            "trace_feature", "inspect_artifact"
        ):
            return "mcp"

        if action.startswith("whatsapp_") or action == "whatsapp":
            return "whatsapp"

        # ── Type actions → always clipboard (most reliable) ───────────────────
        if action == "type":
            return "clipboard"

        # ── URL opening → webbrowser module ──────────────────────────────────
        if action in ("open_url", "goto_url"):
            return "webbrowser"

        # ── Hotkey/Scroll/Wait/Done → always native OS ────────────────────────
        if action in ("hotkey", "scroll", "wait", "done", "speak",
                      "open_app", "screenshot", "record_audio", "new_tab", "open_new_tab", "search_web"):
            return "pyautogui"

        # ── Named-control click/type → try UIA for Windows desktop apps ────────
        if action in ("click", "type"):
            has_label = bool(params.get("label") or params.get("name"))
            try:
                from ice.uia import should_use_uia
                if has_label and should_use_uia(world_state.active_app):
                    logger.debug("[ToolRouter] Named control + UIA app → uia")
                    return "uia"
            except ImportError:
                pass

        # ── DOM-native browser actions → always playwright ────────────────────
        if action in ("click_by_text", "click_by_selector", "click_by_role", "fill_by_label", "read_text"):
            return "playwright"

        # ── Click routing: DOM-first, then coordinate fallback ─────────────────
        if action in ("click", "double_click", "right_click"):
            in_browser = world_state.active_app in _BROWSER_APPS
            has_coords = (params.get("x") is not None and params.get("y") is not None)

            if in_browser and not has_coords:
                # No coordinates → must use DOM selector/text (playwright)
                logger.debug("[ToolRouter] Browser + no coords → playwright")
                return "playwright"

            if in_browser and has_coords:
                # Has coordinates → use pyautogui for reliability
                logger.debug("[ToolRouter] Browser + coords → pyautogui")
                return "pyautogui"

            return "pyautogui"

        # ── Script execution ──────────────────────────────────────────────────
        if action in ("run_blender_script", "run_python"):
            return "subprocess"

        # ── Default ───────────────────────────────────────────────────────────
        return "pyautogui"
