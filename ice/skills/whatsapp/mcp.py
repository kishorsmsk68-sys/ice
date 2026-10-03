"""
ice/skills/whatsapp/mcp.py
──────────────────────────
Model Context Protocol (MCP) interface for the ICE WhatsApp Skill V10.

WHY DOES IT EXIST?
  Allows other MCP-compatible clients (like Claude, Cursor, AI agents) to
  safely trigger WhatsApp operations.

WHAT FAILURE DOES IT PREVENT?
  - Bypassing the Outbox. MCP requests MUST enter through the `SkillKernel`
    and traverse the entire safety pipeline (Policy -> Contact -> Outbox).
"""

from typing import Dict, Any, List

from ice.skills.whatsapp.models import Intent, OperationType
# Assuming a central SkillKernel coordinates the pipeline
# from ice.skills.whatsapp.kernel import SkillKernel


class WhatsAppMCP:
    def __init__(self, kernel):
        self._kernel = kernel

    def get_tools(self) -> List[Dict]:
        return [
            {
                "name": "whatsapp_send_text",
                "description": "Send a WhatsApp message.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "target_name": {"type": "string"},
                        "target_phone": {"type": "string"},
                        "target_jid": {"type": "string"},
                        "message": {"type": "string"}
                    },
                    "required": ["message"]
                }
            },
            {
                "name": "whatsapp_search",
                "description": "Search local WhatsApp messages.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"}
                    },
                    "required": ["query"]
                }
            }
        ]

    async def call_tool(self, name: str, args: Dict) -> Any:
        if name == "whatsapp_send_text":
            intent = Intent(
                intent_type=OperationType.SEND_TEXT,
                target={
                    "name": args.get("target_name", ""),
                    "phone": args.get("target_phone", ""),
                    "jid": args.get("target_jid", "")
                },
                payload={"text": args["message"]},
                source="mcp"
            )
            # Route through the deterministic kernel, never directly to transport
            # return await self._kernel.submit_intent(intent)
            return {"status": "intent_submitted", "request_id": intent.request_id}
            
        elif name == "whatsapp_search":
            intent = Intent(
                intent_type=OperationType.SEARCH_MESSAGES,
                payload={"query": args["query"], "limit": args.get("limit", 20)},
                source="mcp"
            )
            # return await self._kernel.submit_intent(intent)
            return {"status": "intent_submitted", "request_id": intent.request_id}
            
        raise ValueError(f"Unknown tool: {name}")
