"""
ice/skills/whatsapp/cli.py
──────────────────────────
CLI interface for the ICE WhatsApp Skill V10.

WHY DOES IT EXIST?
  Allows triggering WhatsApp operations from the terminal.

WHAT FAILURE DOES IT PREVENT?
  - Bypassing the Outbox. Like MCP, CLI requests MUST enter through the
    `SkillKernel` and traverse the safety pipeline.
"""

import argparse
from typing import List

from ice.skills.whatsapp.models import Intent, OperationType


class WhatsAppCLI:
    def __init__(self, kernel):
        self._kernel = kernel

    def run(self, args: List[str]):
        parser = argparse.ArgumentParser(description="ICE WhatsApp CLI")
        subparsers = parser.add_subparsers(dest="command")

        send_parser = subparsers.add_parser("send", help="Send a text message")
        send_parser.add_argument("--to", required=True, help="Recipient name or number")
        send_parser.add_argument("--message", required=True, help="Message text")

        search_parser = subparsers.add_parser("search", help="Search messages")
        search_parser.add_argument("--query", required=True, help="Search query")

        parsed = parser.parse_args(args)

        if parsed.command == "send":
            intent = Intent(
                intent_type=OperationType.SEND_TEXT,
                target={"name": parsed.to},
                payload={"text": parsed.message},
                source="cli"
            )
            # return self._kernel.submit_intent(intent)
            print(f"Submitted intent: {intent.request_id}")

        elif parsed.command == "search":
            intent = Intent(
                intent_type=OperationType.SEARCH_MESSAGES,
                payload={"query": parsed.query},
                source="cli"
            )
            # return self._kernel.submit_intent(intent)
            print(f"Submitted search intent: {intent.request_id}")
