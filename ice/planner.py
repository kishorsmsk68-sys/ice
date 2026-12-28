"""
ice/planner.py
──────────────
Task decomposition and replanning engine for Ice AI (Phase 5).

Takes a high-level user command and breaks it into an ordered list of
concrete, executable sub-goals using the Tier-1 LLM.

Supports Continuous Replanning:
- If a sub-goal fails and recovery opts for "alternative_workflow", the planner
  can replace just the remaining steps with a new path.
- If recovery opts for "full_replan", it discards the plan and starts over
  using the current world state.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from loguru import logger

from ice.world_model import WorldState, TaskNode, TaskState

_PLANNER_SYSTEM = """You are a DAG-Based Hierarchical Planning Engine for Ice AI, an advanced Windows desktop agent.

Given a user's high-level instruction and the current world state, break the task into a Directed Acyclic Graph (DAG) of sub-goals.

Rules:
- Break complex tasks into atomic nodes with dependencies.
- You can run independent tasks in parallel (e.g., fetching an API while opening a UI).
- For EACH sub-goal, predict the EXPECTED OUTCOME that will prove the step succeeded.
- For Gmail, Google Calendar, Google Drive, Google Docs, Google Sheets, etc., ALWAYS use background API steps (is_background: true) instead of browser or desktop UI clicks.
- LOCAL FILESYSTEM RULE: If the user says local file, local folder, evaluation scratch folder, scratch folder, File Explorer, Notepad file, or a Windows path, use the local Windows filesystem/UIA workflow. NEVER route it to Google Drive unless the user explicitly says Google Drive or cloud storage.
- NEVER generate a step to "open" the application or website if you are using a background API. The API works silently in the background and does NOT require the UI to be open.
- Do NOT include meta steps like "verify" or "wait".
- Output MUST be a valid JSON array of objects.

CRITICAL GMAIL & GOOGLE WORKSPACE RULES:
- To read the latest email: use action="Call gmail read_latest_message API" with is_background=true
- To create a calendar event: use action="Call google_workspace calendar.create_event API" with is_background=true
- To read calendar events: use action="Call google_workspace calendar.list_events API" with is_background=true
- To search emails: use action="Call gmail search_messages API query=<your query>" with is_background=true
- To write a summary to a document or notepad: use action="Type email summary into <app>" with is_background=false
- NEVER use action="Connect to Gmail API" — always specify the exact tool.

CRITICAL MULTI-APP & BROWSER TAB RULES:
- When the user asks to open multiple websites in a browser (e.g. "open chatgpt, gemini, youtube, claude on chrome"):
  1. The FIRST site opens the browser window: action="Open Chrome to <url>", is_background=false, depends_on=[].
  2. Each SUBSEQUENT site MUST be opened as a sequential new tab: action="Open new tab to <url>", is_background=false, and MUST depend on the previous node: depends_on=[previous_node_id].
  3. NEVER launch multiple browser windows simultaneously in parallel background threads, as this spawns conflicting modal popups and default browser dialogs.

JSON Format:
[
  {
    "id": "fetch_latest_email",
    "action": "Call gmail read_latest_message API",
    "depends_on": [],
    "is_background": true,
    "expect_ocr": "",
    "expect_visual": "Gmail API returns latest email data"
  },
  {
    "id": "open_notepad",
    "action": "Open Notepad",
    "depends_on": [],
    "is_background": false,
    "expect_ocr": "notepad",
    "expect_visual": "Notepad window is open"
  },
  {
    "id": "write_summary",
    "action": "Type email summary into Notepad",
    "depends_on": ["fetch_latest_email", "open_notepad"],
    "is_background": false,
    "expect_ocr": "summary",
    "expect_visual": "Email summary text appears in Notepad"
  }
]
"""

_SIMPLE_PREFIXES = ("open ", "go to ", "navigate to ", "launch ", "start ", "search for ", "find ", "close ", "shut ", "quit ")


class Planner:
    """Handles task decomposition and dynamic replanning using a DAG structure."""
    
    def plan(self, command: str, world_state: Optional[WorldState] = None) -> dict[str, TaskNode]:
        """
        Decompose a high-level command into structured sub-goals.
        """
        lower = command.lower().strip()
        
        # Fast path for simple one-shot commands
        _multi_app_signals = (" and ", " then ", " also ", ", then", ", and", ", ")
        _is_multi_app = any(sig in lower for sig in _multi_app_signals)
        
        if not _is_multi_app and any(lower.startswith(p) for p in _SIMPLE_PREFIXES) and len(command.split()) <= 6:
            logger.info(f"[Planner] Simple command detected — generating quick structured plan.")
            step = {
                "id": "fast_path_action",
                "action": command,
                "depends_on": [],
                "is_background": True if command.startswith("open ") else False,
                "expect_ocr": (
                    ""
                    if command.split()[-1].strip(" .!?' ").lower() in {
                        "it", "that", "this", "there", "something", "them"
                    }
                    else command.split()[-1].strip(" .!?'")
                ),
                "expect_visual": f"Target for '{command}' is visible"
            }
            if lower.startswith(("open ", "launch ", "start ")) and "gmail" not in lower:
                target = command.split(" ", 1)[1].strip(" .")
                if target.replace(" ", "") in {"fileexplorer", "filemanager"}:
                    target = "File Explorer"
                step["expect_window"] = target
            return self._build_graph([step])

        from ice.reason import brain_complete

        context = world_state.summary() if world_state else "Unknown"
        prompt = (
            f"CURRENT WORLD STATE: {context}\n\n"
            f"USER INSTRUCTION: {command}\n\n"
            f"Output the JSON array of structured sub-goals now:"
        )

        try:
            raw = brain_complete(
                prompt,
                max_tokens=800,
                system_override=_PLANNER_SYSTEM,
            )
            
            cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.MULTILINE)
            cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE)
            cleaned = cleaned.strip()

            result = json.loads(cleaned)
            if isinstance(result, list) and all(isinstance(s, dict) for s in result) and result:
                logger.info(f"[Planner] Decomposed into {len(result)} DAG nodes.")
                return self._build_graph(result)
            raise ValueError(f"Unexpected planner output format: {result}")

        except Exception as e:
            logger.warning(f"[Planner] Decomposition failed ({e}). Using smart rule-based fallback.")
            return self._smart_fallback_plan(command)

    def _smart_fallback_plan(self, command: str) -> "dict[str, TaskNode]":
        """
        Rule-based fallback planner. Detects common intent patterns and
        builds a correct DAG without needing an LLM. This fires whenever
        the primary LLM planner fails (e.g., rate-limit empty response).
        """
        lower = command.lower()

        # ── Gmail + write to Notepad/document ─────────────────────────────────
        gmail_read = any(kw in lower for kw in (
            "mail", "email", "gmail", "inbox"
        )) and "whatsapp" not in lower
        write_notepad = any(kw in lower for kw in (
            "notepad", "note pad", "write", "type", "document", "doc", "summarize", "summary", "brief"
        ))

        if gmail_read and write_notepad:
            logger.info("[Planner] Smart fallback: Gmail read + write to Notepad pattern detected.")
            return self._build_graph([
                {
                    "id": "fetch_latest_email",
                    "action": "Call gmail read_latest_message API",
                    "depends_on": [],
                    "is_background": True,
                    "expect_ocr": "",
                    "expect_visual": "Gmail API returns latest email"
                },
                {
                    "id": "open_notepad",
                    "action": "Open Notepad",
                    "depends_on": [],
                    "is_background": False,
                    "expect_ocr": "notepad",
                    "expect_visual": "Notepad window is open",
                    "expect_window": "Notepad"
                },
                {
                    "id": "write_summary",
                    "action": "Type email summary into Notepad",
                    "depends_on": ["fetch_latest_email", "open_notepad"],
                    "is_background": False,
                    "expect_ocr": "summary",
                    "expect_visual": "Email summary text is visible in Notepad"
                }
            ])

        # ── Gmail read only ────────────────────────────────────────────────────
        if gmail_read:
            logger.info("[Planner] Smart fallback: Gmail read-only pattern detected.")
            return self._build_graph([{
                "id": "fetch_latest_email",
                "action": "Call gmail read_latest_message API",
                "depends_on": [],
                "is_background": True,
                "expect_ocr": "",
                "expect_visual": "Gmail API returns latest email"
            }])

        # ── Generic Multi-App fallback ─────────────────────────────────────────
        import re
        if any(sig in lower for sig in (" and ", " then ", " also ", ", then", ", and", ", ")):
            parts = [p.strip() for p in re.split(r",\s*and\s+|,\s*then\s+|,\s*|\s+and\s+|\s+then\s+|\s+also\s+", lower) if p.strip()]
            if len(parts) > 1:
                logger.info(f"[Planner] Smart fallback: multi-app split on regex")
                nodes = []
                for i, part in enumerate(parts):
                    # Ensure 'open' propagates if missing in subsequent parts (e.g. "open a and b")
                    if i > 0 and not any(part.startswith(p) for p in _SIMPLE_PREFIXES):
                        first_word = parts[0].split()[0]
                        part = f"{first_word} {part}"

                    # If multiple items are web/browser destinations, make them sequential tabs
                    is_browser_seq = any(w in lower for w in ("chrome", "browser", "edge", "tab", ".com", "youtube", "chatgpt", "gemini", "claude"))
                    depends = [nodes[-1]["id"]] if (is_browser_seq and nodes) else []
                    is_bg = False if is_browser_seq else (True if part.startswith("open ") else False)

                    nodes.append({
                        "id": f"fallback_action_{i}",
                        "action": part,
                        "depends_on": depends,
                        "is_background": is_bg,
                        "expect_visual": f"Target for '{part}' is visible"
                    })
                return self._build_graph(nodes)

        # ── Generic single-step fallback ───────────────────────────────────────
        logger.info("[Planner] Smart fallback: using generic single-step plan.")
        return self._build_graph([{
            "id": "fallback_action",
            "action": command,
            "depends_on": [],
            "is_background": False,
            "expect_ocr": "",
            "expect_visual": "Action completed"
        }])

    def _build_graph(self, steps: list[dict]) -> dict[str, TaskNode]:
        """Convert a list of JSON dicts into a validated, deadlock-free dict of TaskNodes."""
        from ice.dag_scheduler import DAGScheduler
        graph = {}
        for s in steps:
            node_id = s.get("id", f"node_{len(graph)}")
            graph[node_id] = TaskNode(
                id=node_id,
                action=s.get("action", "Unknown action"),
                depends_on=s.get("depends_on", []),
                is_background=s.get("is_background", False),
                metadata={k: v for k, v in s.items() if k not in ("id", "action", "depends_on", "is_background")}
            )
        return DAGScheduler.sanitize_cycles(graph)

    def replan_tail(
        self,
        command: str,
        world_state: WorldState,
        failed_node_id: str
    ) -> dict[str, TaskNode]:
        """
        Global Replan: Discard all PENDING and READY nodes, keep COMPLETED nodes, 
        and generate a new graph tail based on current state.
        """
        logger.info(f"[Planner] Global Replanning from failed node '{failed_node_id}'...")
        
        # We don't implement the complex tail merge yet; we just do a full replan
        # using the current state and return the new graph.
        return self.plan(command, world_state)
