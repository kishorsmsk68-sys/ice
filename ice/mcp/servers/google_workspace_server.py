"""Google Drive, Calendar, Docs, Sheets, and Slides MCP server.

The server uses the same installed-app OAuth client as Gmail but stores its
expanded-scope token at ``GOOGLE_WORKSPACE_TOKEN_PATH``. It exposes namespaced
tools over MCP-style JSON-RPC and leaves side-effect approval to Ice's host.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from typing import Any

from ice.mcp.servers.google_auth import load_service


SCOPES = [
    "https://www.googleapis.com/auth/drive.file",
    "https://www.googleapis.com/auth/drive.metadata.readonly",
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/documents.readonly",
    "https://www.googleapis.com/auth/documents",
    "https://www.googleapis.com/auth/spreadsheets.readonly",
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/presentations.readonly",
    "https://www.googleapis.com/auth/presentations",
]


def _schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or []}


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"name": name, "description": description, "inputSchema": _schema(properties, required)}


def _tool_definitions() -> list[dict[str, Any]]:
    string = {"type": "string"}
    values = {"type": "array", "items": {"type": "array"}}
    return [
        _tool("drive.search_files", "Search Drive file metadata.", {"query": string, "page_size": {"type": "integer", "minimum": 1, "maximum": 100}}, ["query"]),
        _tool("drive.get_file_metadata", "Read Drive file metadata.", {"file_id": string}, ["file_id"]),
        _tool("drive.create_folder", "Create a Drive folder.", {"name": string, "parent_id": string}, ["name"]),
        _tool("drive.rename_file", "Rename a Drive file.", {"file_id": string, "name": string}, ["file_id", "name"]),
        _tool("drive.trash_file", "Move a Drive file to trash.", {"file_id": string}, ["file_id"]),
        _tool("calendar.list_events", "List events from a calendar.", {"calendar_id": {"type": "string", "default": "primary"}, "time_min": string, "time_max": string, "max_results": {"type": "integer", "minimum": 1, "maximum": 100}}),
        _tool("calendar.get_event", "Read one Calendar event.", {"calendar_id": {"type": "string", "default": "primary"}, "event_id": string}, ["event_id"]),
        _tool("calendar.create_event", "Create a Calendar event.", {"calendar_id": {"type": "string", "default": "primary"}, "summary": string, "start": string, "end": string, "description": string, "location": string, "attendees": {"type": "array", "items": string}}, ["summary", "start", "end"]),
        _tool("calendar.update_event", "Update a Calendar event.", {"calendar_id": {"type": "string", "default": "primary"}, "event_id": string, "summary": string, "start": string, "end": string, "description": string, "location": string}, ["event_id"]),
        _tool("calendar.delete_event", "Delete a Calendar event.", {"calendar_id": {"type": "string", "default": "primary"}, "event_id": string}, ["event_id"]),
        _tool("docs.get_document", "Read a Google Docs document.", {"document_id": string}, ["document_id"]),
        _tool("docs.create_document", "Create a Google Docs document.", {"title": string}, ["title"]),
        _tool("docs.append_text", "Append text to a Google Docs document.", {"document_id": string, "text": string}, ["document_id", "text"]),
        _tool("sheets.get_values", "Read a Google Sheets range.", {"spreadsheet_id": string, "range": string}, ["spreadsheet_id", "range"]),
        _tool("sheets.create_spreadsheet", "Create a Google spreadsheet.", {"title": string}, ["title"]),
        _tool("sheets.update_values", "Replace values in a Google Sheets range.", {"spreadsheet_id": string, "range": string, "values": values}, ["spreadsheet_id", "range", "values"]),
        _tool("sheets.append_values", "Append rows to a Google Sheets range.", {"spreadsheet_id": string, "range": string, "values": values}, ["spreadsheet_id", "range", "values"]),
        _tool("slides.get_presentation", "Read a Google Slides presentation.", {"presentation_id": string}, ["presentation_id"]),
        _tool("slides.create_presentation", "Create a Google Slides presentation.", {"title": string}, ["title"]),
        _tool("slides.batch_update", "Apply explicit batch updates to a presentation.", {"presentation_id": string, "requests": {"type": "array", "items": {"type": "object"}}}, ["presentation_id", "requests"]),
    ]


_services: dict[str, Any] = {}


def _service(name: str) -> Any:
    if name not in _services:
        api, version = {
            "drive": ("drive", "v3"),
            "calendar": ("calendar", "v3"),
            "docs": ("docs", "v1"),
            "sheets": ("sheets", "v4"),
            "slides": ("slides", "v1"),
        }[name]
        _services[name] = load_service(
            api,
            version,
            SCOPES,
            "GOOGLE_WORKSPACE_TOKEN_PATH",
        )
    return _services[name]


def _drive(arguments: dict[str, Any]) -> dict[str, Any]:
    service = _service("drive")
    name = arguments.get("_tool", "")
    if name == "drive.search_files":
        q = arguments.get("query") or arguments.get("q")
        if not q:
            return {"error": "Missing required argument: 'query'"}
        if not any(op in q for op in ("contains", "=", "!=", "<", ">", "has", "in")):
            drive_q = f"name contains '{q}' and trashed = false"
        else:
            drive_q = q
        result = service.files().list(
            q=drive_q,
            pageSize=min(int(arguments.get("page_size", 20)), 100),
            fields="nextPageToken,files(id,name,mimeType,modifiedTime,webViewLink,parents,trashed)",
        ).execute()
        return result
    if name == "drive.get_file_metadata":
        file_id = arguments.get("file_id") or arguments.get("id")
        if not file_id:
            return {"error": "Missing required argument: 'file_id'"}
        return service.files().get(
            fileId=file_id,
            fields="id,name,mimeType,modifiedTime,webViewLink,parents,trashed,capabilities",
        ).execute()
    if name == "drive.create_folder":
        folder_name = arguments.get("name") or arguments.get("title") or arguments.get("summary") or arguments.get("folder_name")
        if not folder_name:
            return {"error": "Missing required argument: 'name' (or 'title')"}
        body = {"name": str(folder_name), "mimeType": "application/vnd.google-apps.folder"}
        parent_id = arguments.get("parent_id") or arguments.get("parent") or arguments.get("parents")
        if parent_id:
            body["parents"] = [parent_id] if isinstance(parent_id, str) else list(parent_id)
        return service.files().create(body=body, fields="id,name,mimeType,parents,webViewLink").execute()
    if name == "drive.rename_file":
        file_id = arguments.get("file_id") or arguments.get("id")
        new_name = arguments.get("name") or arguments.get("title") or arguments.get("summary") or arguments.get("new_name")
        if not file_id:
            return {"error": "Missing required argument: 'file_id'"}
        if not new_name:
            return {"error": "Missing required argument: 'name' (or 'title')"}
        return service.files().update(fileId=file_id, body={"name": str(new_name)}, fields="id,name,modifiedTime,webViewLink").execute()
    if name == "drive.trash_file":
        file_id = arguments.get("file_id") or arguments.get("id")
        if not file_id:
            return {"error": "Missing required argument: 'file_id'"}
        return service.files().update(fileId=file_id, body={"trashed": True}, fields="id,name,trashed").execute()
    return {"error": f"Unknown Drive tool: {name}"}


def _calendar(arguments: dict[str, Any]) -> dict[str, Any]:
    service = _service("calendar")
    calendar_id = arguments.get("calendar_id", "primary")
    name = arguments["_tool"]
    if name == "calendar.list_events":
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        result = service.events().list(
            calendarId=calendar_id,
            timeMin=arguments.get("time_min", now),
            timeMax=arguments.get("time_max"),
            maxResults=min(int(arguments.get("max_results", 20)), 100),
            singleEvents=True,
            orderBy="startTime",
        ).execute()
        return result
    if name == "calendar.get_event":
        return service.events().get(calendarId=calendar_id, eventId=arguments["event_id"]).execute()
    if name == "calendar.create_event":
        summary = arguments.get("summary") or arguments.get("title")
        start = arguments.get("start") or arguments.get("date")
        end = arguments.get("end") or start

        # Unpack if start/end passed as dictionary (e.g. {'dateTime': ...} or {'date': ...})
        if isinstance(start, dict):
            start = start.get("dateTime") or start.get("date")
        if isinstance(end, dict):
            end = end.get("dateTime") or end.get("date")

        start = str(start).strip() if start else ""
        end = str(end).strip() if end else start

        if not summary:
            return {"error": "Missing required argument: 'summary' (or 'title')"}
        if not start or not (start.startswith("20") and len(start) >= 10):
            return {"error": f"Invalid date: '{start}'. Must be ISO 8601 format like '2026-08-03' or '2026-08-03T15:00:00Z'. If the user said 'tomorrow', you must calculate tomorrow's actual date (YYYY-MM-DD)."}

        # If end equals start and has time, default to 1 hour duration
        if end == start and "T" in start:
            try:
                from datetime import datetime, timedelta
                clean_s = start.replace("Z", "+00:00")
                dt_s = datetime.fromisoformat(clean_s)
                dt_e = dt_s + timedelta(hours=1)
                end = dt_e.isoformat()
            except Exception:
                end = start

        body = {
            "summary": summary,
            "start": {"dateTime": start} if "T" in start else {"date": start},
            "end": {"dateTime": end} if "T" in end else {"date": end},
        }
        for key in ("description", "location"):
            if arguments.get(key):
                body[key] = arguments[key]
        if arguments.get("attendees"):
            body["attendees"] = [{"email": email} for email in arguments["attendees"]]
        return service.events().insert(calendarId=calendar_id, body=body).execute()
    if name == "calendar.update_event":
        body = {key: arguments[key] for key in ("summary", "description", "location") if arguments.get(key) is not None}
        if arguments.get("start"):
            s = arguments["start"]
            if isinstance(s, dict):
                s = s.get("dateTime") or s.get("date")
            s = str(s).strip()
            body["start"] = {"dateTime": s} if "T" in s else {"date": s}
        if arguments.get("end"):
            e = arguments["end"]
            if isinstance(e, dict):
                e = e.get("dateTime") or e.get("date")
            e = str(e).strip()
            body["end"] = {"dateTime": e} if "T" in e else {"date": e}
        return service.events().patch(calendarId=calendar_id, eventId=arguments["event_id"], body=body).execute()
    if name == "calendar.delete_event":
        service.events().delete(calendarId=calendar_id, eventId=arguments["event_id"]).execute()
        return {"deleted": True, "event_id": arguments["event_id"]}
    return {"error": f"Unknown Calendar tool: {name}"}


def _docs(arguments: dict[str, Any]) -> dict[str, Any]:
    service = _service("docs")
    name = arguments.get("_tool", "")
    if name == "docs.get_document":
        doc_id = arguments.get("document_id") or arguments.get("id")
        if not doc_id:
            return {"error": "Missing required argument: 'document_id'"}
        return service.documents().get(documentId=doc_id, includeTabsContent=True).execute()
    if name == "docs.create_document":
        title = arguments.get("title") or arguments.get("name") or arguments.get("summary") or arguments.get("document_name")
        if not title:
            return {"error": "Missing required argument: 'title' (or 'name')"}
        return service.documents().create(body={"title": str(title)}).execute()
    if name == "docs.append_text":
        doc_id = arguments.get("document_id") or arguments.get("id")
        text = arguments.get("text") or arguments.get("content") or arguments.get("body")
        if not doc_id:
            return {"error": "Missing required argument: 'document_id'"}
        if text is None:
            return {"error": "Missing required argument: 'text'"}
        document = service.documents().get(documentId=doc_id).execute()
        content = document.get("body", {}).get("content", [])
        if not content:
            return {"error": "Document body has no content index"}
        end_index = content[-1].get("endIndex", 1) - 1
        return service.documents().batchUpdate(
            documentId=doc_id,
            body={"requests": [{"insertText": {"location": {"index": end_index}, "text": str(text)}}]},
        ).execute()
    return {"error": f"Unknown Docs tool: {name}"}


def _sheets(arguments: dict[str, Any]) -> dict[str, Any]:
    service = _service("sheets")
    name = arguments.get("_tool", "")
    if name == "sheets.get_values":
        sheet_id = arguments.get("spreadsheet_id") or arguments.get("id")
        range_val = arguments.get("range", "A1:Z100")
        if not sheet_id:
            return {"error": "Missing required argument: 'spreadsheet_id'"}
        return service.spreadsheets().values().get(
            spreadsheetId=sheet_id, range=range_val
        ).execute()
    if name == "sheets.create_spreadsheet":
        title = arguments.get("title") or arguments.get("name") or arguments.get("summary") or arguments.get("spreadsheet_name")
        if not title:
            return {"error": "Missing required argument: 'title' (or 'name')"}
        return service.spreadsheets().create(body={"properties": {"title": str(title)}}).execute()
    if name == "sheets.update_values":
        sheet_id = arguments.get("spreadsheet_id") or arguments.get("id")
        range_val = arguments.get("range")
        values = arguments.get("values")
        if not sheet_id:
            return {"error": "Missing required argument: 'spreadsheet_id'"}
        if not range_val:
            return {"error": "Missing required argument: 'range'"}
        if values is None:
            return {"error": "Missing required argument: 'values'"}
        return service.spreadsheets().values().update(
            spreadsheetId=sheet_id,
            range=range_val,
            valueInputOption="USER_ENTERED",
            body={"values": values},
        ).execute()
    if name == "sheets.append_values":
        sheet_id = arguments.get("spreadsheet_id") or arguments.get("id")
        range_val = arguments.get("range", "A1")
        values = arguments.get("values")
        if not sheet_id:
            return {"error": "Missing required argument: 'spreadsheet_id'"}
        if values is None:
            return {"error": "Missing required argument: 'values'"}
        return service.spreadsheets().values().append(
            spreadsheetId=sheet_id,
            range=range_val,
            valueInputOption="USER_ENTERED",
            insertDataOption="INSERT_ROWS",
            body={"values": values},
        ).execute()
    return {"error": f"Unknown Sheets tool: {name}"}


def _slides(arguments: dict[str, Any]) -> dict[str, Any]:
    service = _service("slides")
    name = arguments.get("_tool", "")
    if name == "slides.get_presentation":
        pres_id = arguments.get("presentation_id") or arguments.get("id")
        if not pres_id:
            return {"error": "Missing required argument: 'presentation_id'"}
        return service.presentations().get(presentationId=pres_id).execute()
    if name == "slides.create_presentation":
        title = arguments.get("title") or arguments.get("name") or arguments.get("summary") or arguments.get("presentation_name")
        if not title:
            return {"error": "Missing required argument: 'title' (or 'name')"}
        return service.presentations().create(body={"title": str(title)}).execute()
    if name == "slides.batch_update":
        pres_id = arguments.get("presentation_id") or arguments.get("id")
        requests = arguments.get("requests")
        if not pres_id:
            return {"error": "Missing required argument: 'presentation_id'"}
        if requests is None:
            return {"error": "Missing required argument: 'requests'"}
        return service.presentations().batchUpdate(
            presentationId=pres_id, body={"requests": requests}
        ).execute()
    return {"error": f"Unknown Slides tool: {name}"}


def _call_tool(arguments: dict[str, Any]) -> dict[str, Any]:
    try:
        name = arguments.get("_tool", "")
        if name.startswith("drive."):
            return _drive(arguments)
        if name.startswith("calendar."):
            return _calendar(arguments)
        if name.startswith("docs."):
            return _docs(arguments)
        if name.startswith("sheets."):
            return _sheets(arguments)
        if name.startswith("slides."):
            return _slides(arguments)
        return {"error": f"Unknown Google Workspace tool: {name}"}
    except Exception as exc:
        return {"error": str(exc)}


def _result(value: Any, is_error: bool = False) -> dict[str, Any]:
    if isinstance(value, dict) and "error" in value:
        is_error = True
    return {
        "content": [{"type": "text", "text": json.dumps(value, ensure_ascii=True, default=str)}],
        "structuredContent": value if isinstance(value, dict) else {"value": value},
        "isError": is_error,
    }


def main() -> None:
    for line in sys.stdin:
        request: dict[str, Any] = {}
        try:
            request = json.loads(line)
            method = request.get("method")
            request_id = request.get("id")
            if method == "notifications/initialized":
                continue
            if method == "initialize":
                reply = {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "ice-google-workspace", "version": "0.1.0"},
                }
            elif method == "tools/list":
                reply = {"tools": _tool_definitions()}
            elif method == "tools/call":
                params = request.get("params", {})
                arguments = dict(params.get("arguments", {}))
                arguments["_tool"] = params["name"]
                reply = _result(_call_tool(arguments))
            else:
                reply = {"error": {"code": -32601, "message": f"Unsupported MCP method: {method}"}}
            if request_id is not None:
                print(json.dumps({"jsonrpc": "2.0", "id": request_id, "result": reply}), flush=True)
        except Exception as exc:
            if request.get("id") is not None:
                print(
                    json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": _result({"error": str(exc)}, True)}),
                    flush=True,
                )
            else:
                print(f"[ice-google-workspace] {exc}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
