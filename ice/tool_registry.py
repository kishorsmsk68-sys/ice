"""
ice/tool_registry.py
────────────────────
Central Tool Registry for Ice AI.

Provides a single, authoritative list of every tool available to the
LLM planner so it never hallucinates non-existent capabilities.

Tools are grouped into three categories:
    LOCAL  - OS-level actions via pyautogui / UIA / clipboard (always available)
    MCP    - Google cloud tools that require OAuth (Gmail, Workspace)
    SKILL  - App-specific sequences defined in ice/app_skills/

Usage:
    from ice.tool_registry import get_registry
    reg = get_registry()
    print(reg.describe())       # Human-readable summary
    tools = reg.available()     # List[ToolDef]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from loguru import logger


ToolCategory = Literal["LOCAL", "MCP", "SKILL"]


@dataclass(frozen=True)
class ToolDef:
    name: str
    description: str
    category: ToolCategory
    available: bool = True
    params: list[str] = field(default_factory=list)


# ── Static local tool definitions ─────────────────────────────────────────────
_LOCAL_TOOLS: list[ToolDef] = [
    ToolDef("click",         "Click at (x, y) on screen",                  "LOCAL", params=["x", "y", "button"]),
    ToolDef("double_click",  "Double-click at (x, y)",                     "LOCAL", params=["x", "y"]),
    ToolDef("right_click",   "Right-click at (x, y)",                      "LOCAL", params=["x", "y"]),
    ToolDef("type",          "Type a string via keyboard or clipboard",     "LOCAL", params=["text"]),
    ToolDef("hotkey",        "Press a key combination (e.g. ctrl+c)",      "LOCAL", params=["keys"]),
    ToolDef("scroll",        "Scroll the mouse wheel up or down",          "LOCAL", params=["direction", "amount"]),
    ToolDef("screenshot",    "Capture the current screen",                 "LOCAL"),
    ToolDef("wait",          "Wait for N seconds",                         "LOCAL", params=["seconds"]),
    ToolDef("open_url",      "Open a URL in the default browser",          "LOCAL", params=["url"]),
    ToolDef("open_app",      "Launch a Windows application by name",       "LOCAL", params=["name"]),
    ToolDef("speak",         "Say text aloud via TTS",                     "LOCAL", params=["text"]),
    ToolDef("done",          "Signal task completion (no-op action)",      "LOCAL"),
    # Browser DOM actions (requires playwright)
    ToolDef("click_by_text",     "Click element by visible text in browser",     "LOCAL", params=["text"]),
    ToolDef("click_by_selector", "Click element by CSS selector in browser",     "LOCAL", params=["selector"]),
    ToolDef("fill_by_label",     "Fill form field by label in browser",          "LOCAL", params=["label", "value"]),
    ToolDef("read_text",         "Read visible text from browser page",          "LOCAL"),
    # Script execution
    ToolDef("run_python",    "Execute a Python script snippet",            "LOCAL", params=["code"]),
]


class ToolRegistry:
    """Live registry of all tools available to the planner."""

    def __init__(self) -> None:
        self._tools: list[ToolDef] = list(_LOCAL_TOOLS)
        self._refresh_mcp()
        self._refresh_skills()

    def _refresh_mcp(self) -> None:
        """Add MCP tools based on live connection status."""
        try:
            from ice.mcp.runtime import get_mcp_status
            gmail_ok = get_mcp_status("gmail")
            workspace_ok = get_mcp_status("google_workspace")
        except Exception:
            gmail_ok = workspace_ok = False

        gmail_tools = [
            ToolDef("gmail.search_messages",    "Search Gmail messages by query",         "MCP", gmail_ok, ["query"]),
            ToolDef("gmail.read_latest_message", "Read the most recent Gmail message",    "MCP", gmail_ok),
            ToolDef("gmail.send_email",         "Send an email via Gmail",               "MCP", gmail_ok, ["to", "subject", "body"]),
            ToolDef("gmail.list_labels",        "List all Gmail labels",                 "MCP", gmail_ok),
            ToolDef("gmail.list_threads",       "List Gmail threads",                    "MCP", gmail_ok),
        ]
        workspace_tools = [
            ToolDef("workspace.create_doc",     "Create a Google Doc",                   "MCP", workspace_ok, ["title"]),
            ToolDef("workspace.list_files",     "List files in Google Drive",            "MCP", workspace_ok, ["query"]),
            ToolDef("workspace.create_event",   "Create a Calendar event",               "MCP", workspace_ok, ["title", "start", "end"]),
            ToolDef("workspace.list_events",    "List upcoming Calendar events",         "MCP", workspace_ok),
        ]
        self._tools.extend(gmail_tools)
        self._tools.extend(workspace_tools)

        n_ok = sum(1 for t in gmail_tools + workspace_tools if t.available)
        logger.info(f"[ToolRegistry] MCP: {n_ok}/{len(gmail_tools + workspace_tools)} tools available.")

    def _refresh_skills(self) -> None:
        """Discover app skills from ice/app_skills/."""
        try:
            from pathlib import Path
            skills_dir = Path(__file__).parent / "app_skills"
            if not skills_dir.exists():
                return
            for skill_file in skills_dir.glob("*.py"):
                if skill_file.name.startswith("_"):
                    continue
                name = skill_file.stem
                self._tools.append(
                    ToolDef(
                        name=f"skill.{name}",
                        description=f"App skill: {name.replace('_', ' ')}",
                        category="SKILL",
                        available=True,
                    )
                )
            logger.info(f"[ToolRegistry] Skills: {len([t for t in self._tools if t.category == 'SKILL'])} loaded.")
        except Exception as e:
            logger.warning(f"[ToolRegistry] Could not load skills: {e}")

    def available(self, category: ToolCategory | None = None) -> list[ToolDef]:
        """Return all currently available tools, optionally filtered by category."""
        return [
            t for t in self._tools
            if t.available and (category is None or t.category == category)
        ]

    def all(self) -> list[ToolDef]:
        """Return all tools including unavailable ones (for diagnostics)."""
        return list(self._tools)

    def get(self, name: str) -> ToolDef | None:
        """Look up a tool by exact name."""
        for t in self._tools:
            if t.name == name:
                return t
        return None

    def describe(self) -> str:
        """Return a human-readable summary for the LLM system prompt."""
        lines = ["Available tools:"]
        by_cat: dict[str, list[ToolDef]] = {}
        for t in self.available():
            by_cat.setdefault(t.category, []).append(t)
        for cat in ("LOCAL", "MCP", "SKILL"):
            tools = by_cat.get(cat, [])
            if not tools:
                continue
            lines.append(f"\n[{cat}]")
            for t in tools:
                param_str = f"({', '.join(t.params)})" if t.params else ""
                lines.append(f"  {t.name}{param_str}: {t.description}")
        return "\n".join(lines)


# ── Singleton ─────────────────────────────────────────────────────────────────

_registry: ToolRegistry | None = None


def get_registry() -> ToolRegistry:
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry
