"""Research-backed capability profiles for major Windows app surfaces.

The profiles keep routing decisions explicit. They do not claim that an app is
fully automated until its specialist has executable workflows and tests.
"""

from __future__ import annotations

from ice.app_skills.base import SkillSpec


SKILL_CATALOG: dict[str, SkillSpec] = {
    "local_files": SkillSpec(
        key="local_files",
        display_name="Local Files",
        control_surface="Root-confined filesystem operations",
        detection_terms=("local file", "local folder", "scratch folder", "evaluation scratch", "text file"),
        capabilities=("list", "open", "find", "read", "create", "rename", "copy"),
        protected_capabilities=("overwrite", "delete", "move_external"),
        evidence_sources=("absolute path existence", "file metadata", "file content"),
    ),
    "browser": SkillSpec(
        key="browser",
        display_name="Browser",
        control_surface="Playwright DOM",
        detection_terms=("chrome", "edge", "firefox", "brave", "chromium"),
        capabilities=("navigate", "tabs", "role_click", "label_fill", "read_text", "download"),
        protected_capabilities=("submit", "send", "purchase", "download_external"),
        evidence_sources=("URL", "title", "DOM role/name", "locator assertions", "download path"),
        research_sources=(
            "https://playwright.dev/docs/locators",
            "https://playwright.dev/docs/actionability",
        ),
        metadata={"locator_priority": ("role", "label", "placeholder", "text", "test_id", "css")},
    ),
    "explorer": SkillSpec(
        key="explorer",
        display_name="File Explorer",
        control_surface="Windows UI Automation + filesystem",
        detection_terms=("file explorer", "this pc", "explorer"),
        capabilities=("open_folder", "find_file", "copy", "rename", "save"),
        protected_capabilities=("delete", "move_external"),
        evidence_sources=("UIA control pattern", "absolute path existence", "file metadata"),
        research_sources=(
            "https://learn.microsoft.com/en-us/windows/win32/winauto/entry-uiautocore-overview",
            "https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-treeoverview",
        ),
    ),
    "notepad": SkillSpec(
        key="notepad",
        display_name="Notepad / text editor",
        control_surface="Windows UI Automation + clipboard",
        detection_terms=("notepad", "text editor"),
        capabilities=("open", "type", "read", "save"),
        protected_capabilities=("overwrite", "save_external"),
        evidence_sources=("document text", "path existence", "window title"),
        research_sources=(
            "https://learn.microsoft.com/en-us/windows/win32/winauto/entry-uiautocore-overview",
            "https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-usefortesting",
        ),
    ),
    "vscode": SkillSpec(
        key="vscode",
        display_name="Visual Studio Code",
        control_surface="UI Automation + keyboard semantics",
        detection_terms=("visual studio code", "vscode", "code"),
        capabilities=("open_file", "search", "edit", "save"),
        protected_capabilities=("run", "terminal", "delete", "overwrite"),
        evidence_sources=("active editor", "file path", "visible text", "terminal state"),
        research_sources=(
            "https://learn.microsoft.com/en-us/windows/win32/winauto/entry-uiautocore-overview",
            "https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-treeoverview",
        ),
    ),
    "office": SkillSpec(
        key="office",
        display_name="Microsoft Office",
        control_surface="UI Automation + document/package verification",
        detection_terms=("word", "excel", "powerpoint", "office"),
        capabilities=("open", "edit", "read", "save"),
        protected_capabilities=("send", "share", "external_link", "overwrite"),
        evidence_sources=("active document", "cell/text content", "saved path"),
        research_sources=(
            "https://learn.microsoft.com/en-us/windows/win32/winauto/entry-uiautocore-overview",
            "https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-usefortesting",
        ),
    ),
    "settings": SkillSpec(
        key="settings",
        display_name="Windows Settings",
        control_surface="Windows UI Automation + settings postconditions",
        detection_terms=("windows settings", "settings"),
        capabilities=("open", "navigate", "read_setting"),
        protected_capabilities=("network_change", "security_change", "install"),
        evidence_sources=("UIA selection", "visible setting value", "active page"),
        research_sources=(
            "https://learn.microsoft.com/en-us/windows/win32/winauto/entry-uiautocore-overview",
            "https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-treeoverview",
        ),
    ),
    "whatsapp": SkillSpec(
        key="whatsapp",
        display_name="WhatsApp Desktop",
        control_surface="Native UI Automation + keyboard semantics",
        detection_terms=("whatsapp",),
        capabilities=("search_contact", "open_chat", "draft_message"),
        protected_capabilities=("send_message",),
        evidence_sources=("window handle", "chat header", "OCR", "message state"),
        research_sources=(
            "https://learn.microsoft.com/en-us/windows/win32/winauto/entry-uiautocore-overview",
            "https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-usefortesting",
        ),
    ),
    "gmail": SkillSpec(
        key="gmail",
        display_name="Gmail",
        control_surface="MCP + Gmail API",
        detection_terms=("gmail", "email", "inbox"),
        capabilities=("search_messages", "read_message", "create_draft"),
        protected_capabilities=("send_message", "send_draft", "delete_message"),
        evidence_sources=("message ID", "thread ID", "draft ID", "sent state"),
        research_sources=("https://developers.google.com/workspace/gmail/api/quickstart/python",),
    ),
    "google_drive": SkillSpec(
        key="google_drive",
        display_name="Google Drive",
        control_surface="MCP + Drive API",
        detection_terms=("google drive", "drive file", "drive folder"),
        capabilities=("search_files", "get_file_metadata"),
        protected_capabilities=("create_folder", "rename_file", "trash_file", "share_file"),
        evidence_sources=("file ID", "modified time", "webViewLink", "capabilities"),
        research_sources=("https://developers.google.com/workspace/drive/api/guides/api-specific-auth",),
    ),
    "google_calendar": SkillSpec(
        key="google_calendar",
        display_name="Google Calendar",
        control_surface="MCP + Calendar API",
        detection_terms=("google calendar", "calendar event", "calendar"),
        capabilities=("list_events", "get_event"),
        protected_capabilities=("create_event", "update_event", "delete_event"),
        evidence_sources=("event ID", "calendar ID", "start/end time", "etag"),
        research_sources=("https://developers.google.com/workspace/calendar/api/quickstart/python",),
    ),
    "google_docs": SkillSpec(
        key="google_docs",
        display_name="Google Docs",
        control_surface="MCP + Docs API",
        detection_terms=("google docs", "docs document"),
        capabilities=("get_document",),
        protected_capabilities=("create_document", "append_text", "batch_update"),
        evidence_sources=("document ID", "revision ID", "document title", "batch replies"),
        research_sources=("https://developers.google.com/workspace/docs/api/reference/rest",),
    ),
    "google_sheets": SkillSpec(
        key="google_sheets",
        display_name="Google Sheets",
        control_surface="MCP + Sheets API",
        detection_terms=("google sheets", "spreadsheet", "sheet"),
        capabilities=("get_values",),
        protected_capabilities=("create_spreadsheet", "update_values", "append_values"),
        evidence_sources=("spreadsheet ID", "range", "updated range", "updated rows"),
        research_sources=("https://developers.google.com/workspace/sheets/api/scopes",),
    ),
    "google_slides": SkillSpec(
        key="google_slides",
        display_name="Google Slides",
        control_surface="MCP + Slides API",
        detection_terms=("google slides", "presentation", "slide deck"),
        capabilities=("get_presentation",),
        protected_capabilities=("create_presentation", "batch_update"),
        evidence_sources=("presentation ID", "page object ID", "batch replies"),
        research_sources=("https://developers.google.com/workspace/slides/api/quickstart/python",),
    ),
}


def get_skill(key: str) -> SkillSpec | None:
    return SKILL_CATALOG.get(key.lower().strip())


def detect_skill(active_app: str = "", command: str = "") -> SkillSpec | None:
    haystack = f"{active_app} {command}".lower()
    ranked = sorted(
        SKILL_CATALOG.values(), key=lambda spec: len(spec.detection_terms), reverse=False
    )
    for spec in ranked:
        if any(term in haystack for term in spec.detection_terms):
            return spec
    return None
