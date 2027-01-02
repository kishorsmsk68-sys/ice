"""Tests for Gemini privacy redaction in get_second_opinion and authorize_action."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from ice.kernel.models import ActionOrigin, KernelAction, RiskTier
from ice.kernel.router import RiskRouter
from ice.kernel.safety import authorize_action


_SECRETS = [
    "tell Alice my secret OTP 998877",  # raw spoken command
    "Meet me at 5pm",                   # message body
    "private photo caption",            # caption
    "Alice Smith",                      # recipient/contact
    "alice@example.com",                # email address
    r"C:\Users\acer\secret.pdf",        # file path
    "secret.pdf",                       # file name
    "my_bank_password",                 # typed text
    "Confidential Bank Balance $50000", # screen text
]


def test_gemini_request_body_omits_all_personal_and_screen_data():
    captured_payloads: list[dict] = []

    def fake_post(url, json=None, timeout=None):
        captured_payloads.append(json)
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": '{"match": false, "reason": "insufficient info"}'}]}}]
        }
        return resp

    fake_cfg = MagicMock()
    fake_cfg.gemini.is_configured = True
    fake_cfg.gemini.model = "gemini-3.5-flash-lite"
    fake_cfg.gemini.api_key = "fake-key"

    action = KernelAction(
        action_type="hotkey",
        params={
            "keys": ["ctrl", "c"],
            "message": "Meet me at 5pm",
            "caption": "private photo caption",
            "contact": "Alice Smith",
            "to": "alice@example.com",
            "file_path": r"C:\Users\acer\secret.pdf",
            "text": "my_bank_password",
            "url": "https://private.example.com/alice@example.com",
            "direction": "down",
        },
        origin=ActionOrigin.USER,
    )

    with patch("ice.config.cfg", fake_cfg), patch("httpx.post", side_effect=fake_post):
        ok = RiskRouter().get_second_opinion(
            "tell Alice my secret OTP 998877",
            action,
            screen_summary="Confidential Bank Balance $50000",
        )

    assert ok is False  # insufficient non-personal info -> asks user
    assert len(captured_payloads) == 1
    body_str = json.dumps(captured_payloads[0])

    # Only action_type and allowlisted non-personal details may appear
    assert "hotkey" in body_str
    assert "ctrl" in body_str
    assert "down" in body_str
    for secret in _SECRETS:
        assert secret not in body_str, f"LEAKED {secret!r} into Gemini request body!"


@pytest.mark.parametrize(
    "action",
    [
        KernelAction(
            action_type="whatsapp_send_message",
            params={"contact": "Alice Smith", "message": "Meet me at 5pm"},
            origin=ActionOrigin.USER,
        ),
        KernelAction(
            action_type="whatsapp_send_media",
            params={"contact": "Alice Smith", "media_path": r"C:\Users\acer\secret.pdf", "caption": "private photo caption"},
            origin=ActionOrigin.USER,
        ),
        KernelAction(
            action_type="send_email",
            params={"to": "alice@example.com", "body": "Meet me at 5pm"},
            origin=ActionOrigin.USER,
        ),
        KernelAction(
            action_type="mcp_call",
            params={"server": "gmail", "tool": "send_message", "arguments": {"to": "alice@example.com", "body": "Meet me at 5pm"}},
            origin=ActionOrigin.USER,
        ),
    ],
)
def test_message_and_file_sends_skip_gemini_and_show_details_locally(action):
    fake_cfg = MagicMock()
    fake_cfg.gemini.is_configured = True
    fake_cfg.gemini.model = "gemini-3.5-flash-lite"
    fake_cfg.gemini.api_key = "fake-key"

    shown_reasons: list[str] = []

    def confirm_cb(atype, params, reason):
        shown_reasons.append(reason)
        return False

    with patch("ice.config.cfg", fake_cfg), patch("httpx.post") as mock_post:
        allowed, verdict = authorize_action(
            "tell Alice my secret OTP 998877",
            action,
            screen_summary="Confidential Bank Balance $50000",
            confirm_cb=confirm_cb,
        )

    assert mock_post.called is False, f"Gemini MUST be skipped for {action.action_type}"
    assert allowed is False
    assert verdict.needs_confirm is True
    assert len(shown_reasons) == 1
    # Local confirmation prompt MUST show recipient and content to the user
    reason = shown_reasons[0]
    assert "Alice Smith" in reason or "alice@example.com" in reason
    assert any(snippet in reason for snippet in ("Meet me at 5pm", "private photo caption", "secret.pdf"))
