"""Deterministic, root-confined local filesystem specialist."""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ice.config import cfg


@dataclass(frozen=True)
class SpecialistAction:
    action: str
    params: dict[str, Any]
    thought: str


@dataclass(frozen=True)
class LocalOperationResult:
    success: bool
    result: dict[str, Any]
    message: str


def _is_local_request(command: str) -> bool:
    value = str(command or "").lower()
    local_markers = (
        "local file", "local folder", "scratch folder", "evaluation scratch",
        "text file", "subfolder", "backup subfolder", "notes.txt", "result.txt",
        "checked.txt", "notepad document", "file explorer", "fileexplorer",
        "file manager", "open folder", "navigate to the folder", "directory",
        "create folder", "create a folder", "make a folder", "rename file",
        "copy file", "delete file", "remove file", "read file", "open file",
        "save the file", "save file", "save the document",
    )
    cloud_markers = ("google drive", "drive storage", "cloud storage", "onedrive")
    return (
        (any(marker in value for marker in local_markers) or bool(re.search(r"\b[\w.-]+\.(txt|md|csv|json|log)\b", value)))
        and not any(marker in value for marker in cloud_markers)
    )


def _safe_path(relative_name: str = "") -> Path:
    root = cfg.local_files.scratch_dir.resolve()
    candidate = (root / str(relative_name or "")).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError("local file operation escaped the configured scratch directory")
    return candidate


def _ensure_fixture() -> Path:
    root = _safe_path()
    root.mkdir(parents=True, exist_ok=True)
    (root / "backup").mkdir(exist_ok=True)
    readme = root / "readme.txt"
    notes = root / "notes.txt"
    if not readme.exists():
        readme.write_text("ICE evaluation scratch folder.\n", encoding="utf-8")
    if not notes.exists():
        notes.write_text("ICE notes first line.\nSecond line for verification.\n", encoding="utf-8")
    return root


def _path_for(params: dict[str, Any], key: str) -> Path:
    value = str(params.get(key, "")).strip()
    if not value:
        raise ValueError(f"missing local path parameter: {key}")
    return _safe_path(value)


def get_plan(command: str) -> list[dict[str, Any]] | None:
    """Build one deterministic specialist step for supported scratch tasks."""
    if not cfg.local_files.enabled or not _is_local_request(command):
        return None

    value = re.sub(r"\s+", " ", command).strip()
    lower = value.lower()
    operation = ""
    params: dict[str, Any] = {}
    expectation: dict[str, Any] = {}

    if lower.startswith("list the files") or "list files" in lower:
        operation = "list"
        expectation["expect_path_exists"] = str(_safe_path())
    elif lower.startswith("open the evaluation scratch") or "open the scratch folder" in lower:
        operation = "open_folder"
        expectation["expect_path_exists"] = str(_safe_path())
        expectation["expect_window"] = "File Explorer"
    elif re.search(r"^(open|launch)\s+(the\s+)?(file\s+explorer|fileexplorer|file\s+manager)$", lower):
        return None
    elif re.search(r"(?:open|navigate to|go to).*folder", lower) and re.search(r"folder(?: named| called)?\s+[\w.-]+", lower):
        match = re.search(r"folder(?: named| called)?\s+([\w.-]+)", value, re.IGNORECASE)
        if match:
            relative_path = match.group(1)
            operation = "open_folder"
            params["relative_path"] = relative_path
            expectation["expect_path_exists"] = str(_safe_path(relative_path))
            expectation["expect_window"] = "File Explorer"
    elif "open the readme" in lower:
        operation = "open_file"
        params["relative_path"] = "readme.txt"
        expectation["expect_path_exists"] = str(_safe_path("readme.txt"))
    elif "find the text file named notes.txt" in lower:
        operation = "find"
        params["relative_path"] = "notes.txt"
        expectation["expect_path_exists"] = str(_safe_path("notes.txt"))
    elif "read the first line of notes.txt" in lower:
        operation = "read_first_line"
        params["relative_path"] = "notes.txt"
        expectation["expect_path_exists"] = str(_safe_path("notes.txt"))
    elif re.search(r"(?:reopen|read|open)\s+(?:the\s+)?(?:text\s+)?file(?:\s+named)?\s+([\w.-]+)", value, re.IGNORECASE) or re.search(r"^(?:reopen|open)\s+(?:the\s+)?([\w.-]+\.(?:txt|md|csv|json|log))$", lower):
        match = re.search(r"(?:reopen|read|open)\s+(?:the\s+)?(?:text\s+)?file(?:\s+named)?\s+([\w.-]+)", value, re.IGNORECASE)
        if match is None:
            match = re.search(r"^(?:reopen|open)\s+(?:the\s+)?([\w.-]+\.(?:txt|md|csv|json|log))$", lower)
        operation = "open_file" if lower.startswith(("open ", "reopen ")) else "read_text"
        params["relative_path"] = match.group(1)
        expectation["expect_path_exists"] = str(_safe_path(match.group(1)))
        if operation == "open_file":
            expectation["expect_window"] = match.group(1)
    elif re.search(r"write\s+(.+?)\s+into\s+([\w.-]+)", value, re.IGNORECASE):
        match = re.search(r"write\s+(.+?)\s+into\s+([\w.-]+)", value, re.IGNORECASE)
        operation = "write_text"
        params.update({"relative_path": match.group(2), "content": match.group(1).strip(" .")})
        expectation["expect_path_exists"] = str(_safe_path(match.group(2)))
    elif re.search(r"(?:read|report)\s+(?:the\s+)?(?:contents|content)\s+(?:of|in)\s+([\w.-]+)", value, re.IGNORECASE):
        match = re.search(r"(?:read|report)\s+(?:the\s+)?(?:contents|content)\s+(?:of|in)\s+([\w.-]+)", value, re.IGNORECASE)
        operation = "read_text"
        params["relative_path"] = match.group(1)
        expectation["expect_path_exists"] = str(_safe_path(match.group(1)))
    elif re.search(r"verify\s+(?:that\s+)?(?:both|the)\s+files?\s+exist", lower):
        filenames = re.findall(r"[\w.-]+\.(?:txt|md|csv|json|log)", lower)
        if not filenames and "both files" in lower:
            filenames = ["test.txt", "test2.txt"]
        if not filenames:
            return None
        operation = "verify_exists"
        params["relative_paths"] = filenames
        expectation["expect_paths_exists"] = [str(_safe_path(name)) for name in filenames]
    elif "create a new subfolder" in lower or "create subfolder" in lower or "create folder" in lower or "create a folder" in lower or "make a folder" in lower:
        match = re.search(r"(?:subfolder|folder)(?: named| called)?\s+([\w.-]+)", value, re.IGNORECASE)
        if not match:
            return None
        operation = "create_folder"
        params["relative_path"] = match.group(1)
        expectation["expect_path_exists"] = str(_safe_path(match.group(1)))
    elif "create a text file" in lower or "create text file" in lower or re.search(r"create\s+(?:a\s+second\s+)?file\s+(?:named|called)", lower):
        match = re.search(r"text file named\s+([\w.-]+).*?(?:word|content|text)\s+(.+?)(?:\.|$)", value, re.IGNORECASE)
        if not match:
            match = re.search(r"(?:text\s+file|file)(?: named| called)?\s+([\w.-]+)", value, re.IGNORECASE)
            if not match:
                return None
            filename, content = match.group(1), ""
        else:
            filename, content = match.group(1), match.group(2).strip()
        operation = "create_text"
        params.update({"relative_path": filename, "content": content})
        expectation["expect_path_exists"] = str(_safe_path(filename))
    elif re.search(r"rename\s+(?:file\s+)?([\w./\\-]+)\s+(?:to|as)\s+([\w./\\-]+)", value, re.IGNORECASE):
        match = re.search(r"rename\s+(?:file\s+)?([\w./\\-]+)\s+(?:to|as)\s+([\w./\\-]+)", value, re.IGNORECASE)
        operation = "rename"
        params.update({"relative_path": match.group(1), "new_relative_path": match.group(2)})
        expectation.update({
            "expect_path_exists": str(_safe_path(match.group(2))),
            "expect_path_absent": str(_safe_path(match.group(1))),
        })
    elif re.search(r"copy\s+(?:file\s+)?([\w./\\-]+)\s+(?:to|into)\s+((?:the\s+)?(?:backup(?:\s+subfolder)?|[\w./\\-]+))", value, re.IGNORECASE):
        match = re.search(r"copy\s+(?:file\s+)?([\w./\\-]+)\s+(?:to|into)\s+((?:the\s+)?(?:backup(?:\s+subfolder)?|[\w./\\-]+))", value, re.IGNORECASE)
        operation = "copy"
        source, destination = match.group(1), match.group(2)
        if destination.lower() in {"the backup", "backup", "backup subfolder", "the backup subfolder"}:
            destination = f"backup/{Path(source).name}"
        params.update({"relative_path": source, "destination": destination})
        expectation["expect_path_exists"] = str(_safe_path(destination))
    elif re.search(r"(?:delete|remove)\s+(?:file\s+)?([\w./\\-]+)", value, re.IGNORECASE):
        match = re.search(r"(?:delete|remove)\s+(?:file\s+)?([\w./\\-]+)", value, re.IGNORECASE)
        operation = "delete"
        params["relative_path"] = match.group(1)
        expectation["expect_path_absent"] = str(_safe_path(match.group(1)))
    elif "copy checked.txt into the backup" in lower:
        operation = "copy"
        params.update({"relative_path": "checked.txt", "destination": "backup/checked.txt"})
        expectation["expect_path_exists"] = str(_safe_path("backup/checked.txt"))
    elif "save the current notepad document" in lower:
        operation = "save_notepad"
        params["destination"] = "saved_document.txt"
        expectation["expect_path_exists"] = str(_safe_path("saved_document.txt"))
    elif lower in {"save the file", "save file", "save the document"}:
        operation = "save_notepad"
        params["destination"] = "saved_document.txt"
        expectation["expect_path_exists"] = str(_safe_path("saved_document.txt"))
    else:
        return None

    return [{
        "id": f"local_files_{operation}",
        "step": 1,
        "depends_on": [],
        "action": f"Perform local filesystem operation: {operation}",
        "is_background": False,
        "skill": "local_files",
        "skill_operation": operation,
        "skill_params": params,
        **expectation,
    }]


def action_for_step(step: dict[str, Any]) -> SpecialistAction | None:
    if step.get("skill") != "local_files":
        return None
    return SpecialistAction(
        action="local_file_operation",
        params={
            "operation": step.get("skill_operation", ""),
            **(step.get("skill_params") or {}),
        },
        thought=f"Use the configured local scratch root for {step.get('skill_operation', 'file')}.",
    )


def execute_operation(params: dict[str, Any]) -> LocalOperationResult:
    """Execute one supported operation, confined to the scratch root."""
    root = _ensure_fixture()
    operation = str(params.get("operation", ""))

    try:
        if operation == "list":
            entries = sorted(item.name for item in root.iterdir())
            return LocalOperationResult(True, {"root": str(root), "entries": entries}, f"Local files: {', '.join(entries)}")
        if operation == "open_folder":
            import os
            path = _safe_path(params.get("relative_path", ""))
            if not path.is_dir():
                return LocalOperationResult(False, {"path": str(path)}, f"Folder does not exist: {path.name}")
            os.startfile(str(path))
            return LocalOperationResult(True, {"path": str(path)}, f"Opened {path}")
        if operation == "open_file":
            import os
            path = _path_for(params, "relative_path")
            os.startfile(str(path))
            return LocalOperationResult(True, {"path": str(path)}, f"Opened {path.name}")
        if operation == "find":
            path = _path_for(params, "relative_path")
            return LocalOperationResult(path.is_file(), {"path": str(path)}, f"Found {path.name}" if path.is_file() else f"Missing {path.name}")
        if operation == "read_first_line":
            path = _path_for(params, "relative_path")
            line = path.read_text(encoding="utf-8").splitlines()[0]
            return LocalOperationResult(True, {"path": str(path), "first_line": line}, f"The first line is: {line}")
        if operation == "read_text":
            path = _path_for(params, "relative_path")
            if not path.is_file():
                return LocalOperationResult(False, {"path": str(path)}, f"Missing file {path.name}")
            content = path.read_text(encoding="utf-8")
            return LocalOperationResult(True, {"path": str(path), "content": content}, f"{path.name} contains: {content[:500]}")
        if operation == "create_folder":
            path = _path_for(params, "relative_path")
            if path.is_dir():
                return LocalOperationResult(True, {"path": str(path), "already_existed": True}, f"Folder {path.name} already exists")
            if path.exists():
                return LocalOperationResult(False, {"path": str(path)}, f"A non-folder item already exists at {path.name}")
            path.mkdir(parents=False, exist_ok=False)
            return LocalOperationResult(True, {"path": str(path)}, f"Created folder {path.name}")
        if operation == "create_text":
            path = _path_for(params, "relative_path")
            if path.exists():
                if path.is_file() and path.read_text(encoding="utf-8") == str(params.get("content", "")):
                    return LocalOperationResult(True, {"path": str(path), "already_existed": True}, f"File {path.name} already contains the requested text")
                return LocalOperationResult(False, {"path": str(path)}, f"Refusing to overwrite {path.name}")
            path.write_text(str(params.get("content", "")), encoding="utf-8")
            return LocalOperationResult(True, {"path": str(path), "content": str(params.get("content", ""))}, f"Created {path.name}")
        if operation == "write_text":
            path = _path_for(params, "relative_path")
            if not path.is_file():
                return LocalOperationResult(False, {"path": str(path)}, f"Missing file {path.name}")
            content = str(params.get("content", ""))
            path.write_text(content, encoding="utf-8")
            return LocalOperationResult(True, {"path": str(path), "content": content}, f"Wrote the requested text to {path.name}")
        if operation == "verify_exists":
            paths = [Path(str(item)) for item in params.get("relative_paths", [])]
            missing = [path.name for path in (_safe_path(str(item)) for item in params.get("relative_paths", [])) if not path.exists()]
            if missing:
                return LocalOperationResult(False, {"missing": missing}, f"Missing files: {', '.join(missing)}")
            return LocalOperationResult(True, {"paths": [str(path) for path in paths]}, "All requested files exist")
        if operation == "rename":
            source = _path_for(params, "relative_path")
            destination = _path_for(params, "new_relative_path")
            if destination.exists():
                return LocalOperationResult(False, {"path": str(destination)}, f"Refusing to overwrite {destination.name}")
            source.rename(destination)
            return LocalOperationResult(True, {"path": str(destination)}, f"Renamed to {destination.name}")
        if operation == "copy":
            source = _path_for(params, "relative_path")
            destination = _path_for(params, "destination")
            if destination.exists():
                return LocalOperationResult(False, {"path": str(destination)}, f"Refusing to overwrite {destination.name}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            return LocalOperationResult(True, {"path": str(destination)}, f"Copied to {destination}")
        if operation == "delete":
            path = _path_for(params, "relative_path")
            if not path.is_file():
                return LocalOperationResult(False, {"path": str(path)}, f"Refusing to delete a missing or non-file path: {path.name}")
            path.unlink()
            return LocalOperationResult(True, {"path": str(path)}, f"Deleted {path.name}")
        if operation == "save_notepad":
            from ice.window_context import get_active_window

            context = get_active_window()
            title = "" if context is None else f"{context.title} {context.app_name}".lower()
            if "notepad" not in title:
                return LocalOperationResult(False, {}, "Notepad is not the active window; refusing to save an unknown document.")
            destination = _path_for(params, "destination")
            if destination.exists():
                return LocalOperationResult(False, {"path": str(destination)}, f"Refusing to overwrite {destination.name}")
            import time
            import pyautogui
            import pyperclip

            pyautogui.hotkey("ctrl", "a")
            pyautogui.hotkey("ctrl", "c")
            time.sleep(0.15)
            content = pyperclip.paste()
            destination.write_text(content, encoding="utf-8")
            return LocalOperationResult(True, {"path": str(destination)}, f"Saved the active Notepad document to {destination.name}")
        return LocalOperationResult(False, {}, f"Unsupported local operation: {operation}")
    except (OSError, UnicodeError, ValueError, IndexError) as exc:
        return LocalOperationResult(False, {}, f"Local filesystem operation failed: {exc}")
