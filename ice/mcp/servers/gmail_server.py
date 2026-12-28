"""Local Gmail MCP server backed by Google's Gmail API.

The OAuth client file and token path are supplied through environment variables.
This module speaks MCP-style JSON-RPC over stdin/stdout and keeps diagnostics on
stderr so it can be launched by ``StdioMCPConnection``.
"""

from __future__ import annotations

import base64
import html
import json
import os
import re
import sys
from email.mime.text import MIMEText
from typing import Any

from ice.mcp.servers.google_auth import load_service


SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.send",
]


def _tool_definitions() -> list[dict[str, Any]]:
    string = {"type": "string"}
    return [
        {
            "name": "search_messages",
            "description": "Search Gmail using a Gmail query and return message metadata.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": string,
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 25},
                },
                "required": ["query"],
            },
        },
        {
            "name": "read_message",
            "description": "Read one Gmail message's headers, snippet, and plain-text body.",
            "inputSchema": {
                "type": "object",
                "properties": {"message_id": string},
                "required": ["message_id"],
            },
        },
        {
            "name": "read_latest_message",
            "description": "Read the newest matching Gmail message. Defaults to the inbox.",
            "inputSchema": {
                "type": "object",
                "properties": {"query": string},
                "required": [],
            },
        },
        {
            "name": "list_threads",
            "description": "List Gmail threads using a Gmail query.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": string,
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 25},
                },
                "required": [],
            },
        },
        {
            "name": "list_labels",
            "description": "List labels available in the Gmail account.",
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "create_draft",
            "description": "Create a Gmail draft. This does not send email.",
            "inputSchema": {
                "type": "object",
                "properties": {"to": string, "subject": string, "body": string, "cc": string},
                "required": ["to", "subject", "body"],
            },
        },
        {
            "name": "send_draft",
            "description": "Send an existing Gmail draft. Ice approval is required before this tool is called.",
            "inputSchema": {
                "type": "object",
                "properties": {"draft_id": string},
                "required": ["draft_id"],
            },
        },
        {
            "name": "send_message",
            "description": "Send a new Gmail message. Ice approval is required before this tool is called.",
            "inputSchema": {
                "type": "object",
                "properties": {"to": string, "subject": string, "body": string, "cc": string},
                "required": ["to", "subject", "body"],
            },
        },
    ]


def _load_service():
    """Load Gmail credentials lazily so importing Ice never requires Google SDKs."""
    return load_service("gmail", "v1", SCOPES, "GMAIL_TOKEN_PATH")


_HEADER_FIELDS = {
    "From", "To", "Cc", "Bcc", "Reply-To",
    "Subject", "Date", "Message-ID", "In-Reply-To", "References",
}


def _headers(message: dict[str, Any]) -> dict[str, str]:
    return {
        header["name"]: header.get("value", "")
        for header in message.get("payload", {}).get("headers", [])
        if header.get("name") in _HEADER_FIELDS
    }


def _decode_part_data(data: str) -> str:
    """Base64url-decode a Gmail part's data field into a UTF-8 string."""
    try:
        padded = data + "=" * (-len(data) % 4)
        return base64.urlsafe_b64decode(padded).decode("utf-8", errors="replace")
    except (ValueError, UnicodeError):
        return ""


def _strip_html(raw_html: str) -> str:
    """Very lightweight HTML → plain-text conversion."""
    # Remove <style> and <script> blocks entirely
    raw_html = re.sub(r"<(style|script)[^>]*>.*?</\1>", "", raw_html, flags=re.DOTALL | re.IGNORECASE)
    # Replace block-level elements with newlines
    raw_html = re.sub(r"<(br|p|div|tr|li|h[1-6])[^>]*/?>\s*", "\n", raw_html, flags=re.IGNORECASE)
    # Drop all remaining tags
    raw_html = re.sub(r"<[^>]+>", "", raw_html)
    # Decode HTML entities
    raw_html = html.unescape(raw_html)
    # Remove invisible tracking/filler characters (e.g. U+034F, U+200B–U+200D, U+FEFF)
    raw_html = re.sub(r"[\u034f\u00ad\u200b-\u200f\u2028\u2029\ufeff\u2060]", "", raw_html)
    # Collapse excessive whitespace while keeping paragraph breaks
    lines = [line.strip() for line in raw_html.splitlines()]
    collapsed: list[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1:
                collapsed.append("")
        else:
            blank_run = 0
            collapsed.append(line)
    return "\n".join(collapsed).strip()


def _extract_plain(payload: dict[str, Any]) -> str:
    """Recursively walk a Gmail message payload and collect text/plain content."""
    mime = payload.get("mimeType", "")
    data = payload.get("body", {}).get("data", "")

    if mime == "text/plain" and data:
        return _decode_part_data(data)

    # Recurse into all multipart/* children
    texts: list[str] = []
    for part in payload.get("parts", []):
        result = _extract_plain(part)
        if result:
            texts.append(result)
    return "\n\n".join(texts)


def _extract_html(payload: dict[str, Any]) -> str:
    """Recursively walk a Gmail message payload and collect text/html content."""
    mime = payload.get("mimeType", "")
    data = payload.get("body", {}).get("data", "")

    if mime == "text/html" and data:
        return _decode_part_data(data)

    for part in payload.get("parts", []):
        result = _extract_html(part)
        if result:
            return result
    return ""


def _clean_text(text: str) -> str:
    """Strip invisible tracking/filler chars and normalize whitespace."""
    text = re.sub(r"[\u034f\u00ad\u200b-\u200f\u2028\u2029\ufeff\u2060]", "", text)
    # Collapse runs of whitespace-only lines to at most one blank line
    lines = [line.strip() for line in text.splitlines()]
    collapsed: list[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1:
                collapsed.append("")
        else:
            blank_run = 0
            collapsed.append(line)
    return "\n".join(collapsed).strip()


def _decode_body(payload: dict[str, Any]) -> str:
    """Extract the best available plain-text body from a Gmail message payload.

    Strategy:
      1. Try to find any text/plain part (recursively through all multipart levels).
      2. If none, find text/html and strip tags to produce readable plain text.
      3. Apply invisible-character cleanup regardless of source.
    """
    plain = _extract_plain(payload)
    if plain.strip():
        return _clean_text(plain)

    html_raw = _extract_html(payload)
    if html_raw.strip():
        return _clean_text(_strip_html(html_raw))

    return ""


def _message_summary(message: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": message.get("id", ""),
        "thread_id": message.get("threadId", ""),
        "snippet": message.get("snippet", ""),
        "headers": _headers(message),
        "label_ids": message.get("labelIds", []),
    }


def _raw_message(arguments: dict[str, Any]) -> str:
    # Accept common LLM aliases for field names
    to = arguments.get("to") or arguments.get("recipient") or arguments.get("email")
    body = arguments.get("body") or arguments.get("message") or arguments.get("content") or ""
    subject = arguments.get("subject") or arguments.get("title") or "(no subject)"
    if not to:
        raise ValueError("Missing recipient: please provide 'to', 'recipient', or 'email' field.")
    message = MIMEText(str(body), _subtype="plain", _charset="utf-8")
    message["To"] = str(to)
    message["Subject"] = str(subject)
    if arguments.get("cc"):
        message["Cc"] = str(arguments["cc"])
    return base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")


def _call_tool(service, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    try:
        if name == "search_messages":
            query = arguments.get("query") or arguments.get("q", "in:inbox")
            result = service.users().messages().list(
                userId="me",
                q=query,
                maxResults=min(int(arguments.get("max_results", 10)), 25),
            ).execute()
            summaries = []
            for item in result.get("messages", []):
                message = (
                    service.users()
                    .messages()
                    .get(
                        userId="me",
                        id=item["id"],
                        format="metadata",
                        metadataHeaders=["From", "To", "Subject", "Date"],
                    )
                    .execute()
                )
                summaries.append(_message_summary(message))
            return {"messages": summaries, "result_size_estimate": result.get("resultSizeEstimate", 0)}
        if name == "read_message":
            msg_id = arguments.get("message_id") or arguments.get("id")
            if not msg_id:
                return {"error": "Missing required argument: 'message_id'"}
            message = (
                service.users()
                .messages()
                .get(userId="me", id=msg_id, format="full")
                .execute()
            )
            return {**_message_summary(message), "body": _decode_body(message.get("payload", {}))}
        if name == "read_latest_message":
            latest = service.users().messages().list(
                userId="me",
                q=arguments.get("query", "in:inbox"),
                maxResults=1,
            ).execute()
            messages = latest.get("messages", [])
            if not messages:
                return {"error": "No Gmail messages matched the latest-message query.", "messages": []}
            message = service.users().messages().get(
                userId="me",
                id=messages[0]["id"],
                format="full",
            ).execute()
            return {**_message_summary(message), "body": _decode_body(message.get("payload", {}))}
        if name == "list_threads":
            return (
                service.users()
                .threads()
                .list(
                    userId="me",
                    q=arguments.get("query", ""),
                    maxResults=min(int(arguments.get("max_results", 10)), 25),
                )
                .execute()
            )
        if name == "list_labels":
            return service.users().labels().list(userId="me").execute()
        if name == "create_draft":
            to = arguments.get("to") or arguments.get("recipient") or arguments.get("email")
            if not to:
                return {"error": "Missing recipient: please provide 'to', 'recipient', or 'email' field."}
            draft = (
                service.users()
                .drafts()
                .create(userId="me", body={"message": {"raw": _raw_message(arguments)}})
                .execute()
            )
            return {"draft_id": draft.get("id"), "message": _message_summary(draft.get("message", {}))}
        if name == "send_draft":
            draft_id = arguments.get("draft_id") or arguments.get("id")
            if not draft_id:
                return {"error": "Missing required argument: 'draft_id'"}
            sent = (
                service.users()
                .drafts()
                .send(userId="me", body={"id": draft_id})
                .execute()
            )
            return {"message_id": sent.get("id"), "thread_id": sent.get("threadId", "")}
        if name == "send_message":
            to = arguments.get("to") or arguments.get("recipient") or arguments.get("email")
            if not to:
                return {"error": "Missing recipient: please provide 'to', 'recipient', or 'email' field."}
            sent = service.users().messages().send(userId="me", body={"raw": _raw_message(arguments)}).execute()
            return {"message_id": sent.get("id"), "thread_id": sent.get("threadId", "")}
        return {"error": f"Unknown Gmail MCP tool: {name}"}
    except Exception as exc:
        return {"error": str(exc)}


def _result(value: Any, is_error: bool = False) -> dict[str, Any]:
    if isinstance(value, dict) and "error" in value:
        is_error = True
    return {
        "content": [
            {"type": "text", "text": json.dumps(value, ensure_ascii=True, default=str)}
        ],
        "structuredContent": value if isinstance(value, dict) else {"value": value},
        "isError": is_error,
    }


def main() -> None:
    service = None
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
                    "serverInfo": {"name": "ice-gmail", "version": "0.1.0"},
                }
            elif method == "tools/list":
                reply = {"tools": _tool_definitions()}
            elif method == "tools/call":
                if service is None:
                    try:
                        service = _load_service()
                    except Exception as s_exc:
                        reply = _result({"error": f"Failed to load Gmail service: {s_exc}"}, True)
                        if request_id is not None:
                            print(json.dumps({"jsonrpc": "2.0", "id": request_id, "result": reply}), flush=True)
                        continue
                params = request.get("params", {})
                reply = _result(_call_tool(service, params["name"], params.get("arguments", {})))
            else:
                reply = {"error": {"code": -32601, "message": f"Unsupported MCP method: {method}"}}
            if request_id is not None:
                print(json.dumps({"jsonrpc": "2.0", "id": request_id, "result": reply}), flush=True)
        except Exception as exc:
            if request.get("id") is not None:
                print(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": request["id"],
                            "result": _result({"error": str(exc)}, True),
                        }
                    ),
                    flush=True,
                )
            else:
                print(f"[ice-gmail] {exc}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
