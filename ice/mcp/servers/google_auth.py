"""Shared installed-app OAuth loader for Google Workspace MCP servers."""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def credentials_path() -> Path:
    # Gmail and Workspace use the same downloaded OAuth client JSON. Allow a
    # dedicated name for clarity, while keeping the existing Gmail setting
    # backward-compatible.
    value = (
        os.getenv("GOOGLE_CREDENTIALS_PATH", "").strip()
        or os.getenv("GMAIL_CREDENTIALS_PATH", "").strip()
    )
    if not value:
        raise RuntimeError(
            "GOOGLE_CREDENTIALS_PATH (or GMAIL_CREDENTIALS_PATH) is not configured"
        )
    path = Path(value).expanduser()
    if not path.is_file():
        raise RuntimeError(
            f"Google OAuth credentials file does not exist: {path}. "
            "Download the OAuth Desktop client JSON and set GOOGLE_CREDENTIALS_PATH."
        )
    return path


def load_credentials(scopes: list[str], token_env: str) -> Any:
    """Load or create a user OAuth token without writing secrets into the repo."""
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:
        raise RuntimeError(
            "Google MCP dependencies are missing. Install google-api-python-client "
            "google-auth-httplib2 google-auth-oauthlib."
        ) from exc

    credentials_file = credentials_path()
    default_token = credentials_file.with_name("token.json")
    token_path = Path(os.getenv(token_env, str(default_token))).expanduser()
    creds = None
    if token_path.is_file():
        creds = Credentials.from_authorized_user_file(str(token_path), scopes)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(credentials_file), scopes)
            with contextlib.redirect_stdout(sys.stderr):
                creds = flow.run_local_server(port=0, open_browser=True)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")
    return creds


def load_service(api: str, version: str, scopes: list[str], token_env: str) -> Any:
    try:
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise RuntimeError(
            "Google MCP dependencies are missing. Install google-api-python-client "
            "google-auth-httplib2 google-auth-oauthlib."
        ) from exc
    return build(api, version, credentials=load_credentials(scopes, token_env), cache_discovery=False)
