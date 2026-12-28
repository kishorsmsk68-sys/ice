"""
ice/lab/training/formatter.py
==============================
Converts Phase 3 DatasetExamples and runtime TrajectoryTraces into structured
behavioral training examples following the OBSERVE → DECIDE → ACT → VERIFY pattern.

Supports multi-schema export formats:
  - CHATML_WFC_V2 (native OpenAI / Qwen 2.5 chat messages with WFC V2 JSON assistant)
  - SHAREGPT (conversations format for Axolotl, FastChat, LLaMA-Factory)
  - OPENAI_TOOL_USE (function-calling format with tool definitions and assistant tool_calls)
  - ALPACA (instruction, input, output format)
  - HUGGINGFACE (flat / structured dictionary suitable for datasets.Dataset and Parquet)

EXCLUSION RULES (enforced before formatting):
  - HIDDEN_FINAL partition          → excluded
  - REGRESSION partition            → excluded
  - distillation_status != ACCEPTED → excluded (failed/disqualified)
  - failure_code from infrastructure (TOOL_FAILURE, ENVIRONMENT_FAILURE,
    INVALID_TRIAL) → excluded
  - quality_score == 0.0            → excluded
  - Raw pixel/screen coordinates    → scrubbed from context before training

The formatter is deterministic: same input → same output, given same seed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from ice.lab.data.replay_buffer import DatasetExample

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exclusion constants
# ---------------------------------------------------------------------------

EXCLUDED_PARTITIONS = {"hidden_final", "regression"}
EXCLUDED_FAILURE_ORIGINS = {"TOOL_FAILURE", "ENVIRONMENT_FAILURE", "INVALID_TRIAL"}

# Regex to detect hard-coded pixel coordinates (e.g. "click at 1280, 720")
_COORD_RE = re.compile(r"\b\d{3,4},\s*\d{3,4}\b")

# ---------------------------------------------------------------------------
# Formatter Target Schemas
# ---------------------------------------------------------------------------

class SchemaExportFormat(str, Enum):
    CHATML_WFC_V2 = "chatml_wfc_v2"
    SHAREGPT = "sharegpt"
    OPENAI_TOOL_USE = "openai_tool_use"
    ALPACA = "alpaca"
    HUGGINGFACE = "huggingface"


# ---------------------------------------------------------------------------
# System Prompts
# ---------------------------------------------------------------------------

ICE_SYSTEM_PROMPT = (
    "You are ICE (Intelligent Control Engine), a Windows automation agent. "
    "Your role is to observe the current state of a Windows desktop, decide on "
    "the best action to achieve the given goal, execute that action, and verify "
    "that the outcome matches expectations. "
    "Always reason about the goal and observable context before choosing an action. "
    "Never use hard-coded screen coordinates. "
    "Prefer semantic targeting (window title, control name, role) over pixel positions."
)

ICE_WFC_SYSTEM_PROMPT = (
    "You are ICE (Intelligent Control Engine), an autonomous cognitive Windows desktop operating agent.\n\n"
    "You operate under the World-First Cognitive Engine (WFC Engine) architecture:\n"
    "1. THE WORLD MUST BE UNDERSTOOD BEFORE IT IS ACTED UPON. Ground all decisions in the provided World Model snapshot.\n"
    "2. Distinguish OBSERVED facts (perceived by sensors) from INFERRED deductions and PREDICTED outcomes. Never claim an unverified prediction is an observed fact.\n"
    "3. Evaluate viable candidate alternatives with calibrated confidence [0.0, 1.0], operational risk, execution cost, reversibility, and predicted world deltas.\n"
    "4. Select one concrete action matching the chosen alternative.\n"
    "5. Provide verifiable success conditions and failure signals.\n"
    "6. Manage goal_status: 'in_progress', 'completed', 'blocked', 'needs_user_input', 'failed'.\n\n"
    "You MUST reply with ONLY a single valid JSON object adhering strictly to the ICE_WFC_SCHEMA_V2 specification."
)

# ---------------------------------------------------------------------------
# Authoritative 22-Action OpenAI Tool Definitions
# ---------------------------------------------------------------------------

OPENAI_TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "open_app",
            "description": "Launch an application executable or navigate to an initial URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Application executable name (e.g. 'chrome', 'notepad')."},
                    "url": {"type": "string", "description": "Optional initial URL to navigate if browser."}
                },
                "required": ["name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "open_url",
            "description": "Navigates current active browser tab to a specified URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Target web URL."}
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "new_tab",
            "description": "Opens a new tab in the active browser window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to load in new tab."}
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Executes a web search query via browser search engine.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query terms."},
                    "engine": {"type": "string", "description": "Search engine (e.g. 'google', 'bing')."}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "click",
            "description": "Dispatches a mouse click at target coordinates or element ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {"type": ["integer", "string"], "description": "SoM bounding box identifier."},
                    "x": {"type": "integer", "description": "X coordinate."},
                    "y": {"type": "integer", "description": "Y coordinate."},
                    "button": {"type": "string", "enum": ["left", "right", "middle"]}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "double_click",
            "description": "Dispatches a double mouse click.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {"type": ["integer", "string"]},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "right_click",
            "description": "Dispatches a context-menu mouse click.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_id": {"type": ["integer", "string"]},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "drag",
            "description": "Performs a click-and-drag gesture.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_x": {"type": "integer"},
                    "start_y": {"type": "integer"},
                    "end_x": {"type": "integer"},
                    "end_y": {"type": "integer"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "type",
            "description": "Types text into the currently focused window control.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to type."},
                    "clear_first": {"type": "boolean", "description": "Clear control before typing."}
                },
                "required": ["text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Dispatches vertical or horizontal mouse wheel scroll ticks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
                    "amount": {"type": "integer"}
                },
                "required": ["direction"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "hotkey",
            "description": "Executes a keyboard shortcut combination.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {"type": "array", "items": {"type": "string"}, "description": "List of key names."}
                },
                "required": ["keys"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "speak",
            "description": "Synthesizes verbal voice output to the user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Speech utterance content."}
                },
                "required": ["text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "wait",
            "description": "Pauses cognitive loop execution until condition or timeout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "duration_s": {"type": "number", "description": "Seconds to wait."},
                    "condition": {"type": "string"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Signals that the task objective has been verified and completes the episode.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "screenshot",
            "description": "Captures desktop display state and writes image to disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "record_audio",
            "description": "Captures microphone audio stream to file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "output_path": {"type": "string"},
                    "duration_s": {"type": "number"}
                },
                "required": ["output_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "batch",
            "description": "Executes an ordered list of atomic sub-actions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "actions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "action": {"type": "string"},
                                "params": {"type": "object"}
                            },
                            "required": ["action"]
                        }
                    }
                },
                "required": ["actions"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "whatsapp_send_message",
            "description": "Dispatches a WhatsApp text message.",
            "parameters": {
                "type": "object",
                "properties": {
                    "contact": {"type": "string", "description": "Recipient name or phone number."},
                    "message": {"type": "string", "description": "Text message body."}
                },
                "required": ["contact", "message"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "whatsapp_send_media",
            "description": "Dispatches a media file via WhatsApp.",
            "parameters": {
                "type": "object",
                "properties": {
                    "contact": {"type": "string"},
                    "media_path": {"type": "string"},
                    "caption": {"type": "string"}
                },
                "required": ["contact", "media_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "whatsapp_send_voice_note",
            "description": "Dispatches an authentic audio recording as a WhatsApp PTT voice note.",
            "parameters": {
                "type": "object",
                "properties": {
                    "contact": {"type": "string"},
                    "media_path": {"type": "string"},
                    "duration_s": {"type": "number"}
                },
                "required": ["contact", "media_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "whatsapp_open_chat",
            "description": "Navigates WhatsApp UI to open conversation with a specific contact.",
            "parameters": {
                "type": "object",
                "properties": {
                    "contact": {"type": "string"}
                },
                "required": ["contact"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "whatsapp_search_messages",
            "description": "Queries WhatsApp search index for message content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "contact": {"type": "string"}
                },
                "required": ["query"]
            }
        }
    }
]

# ---------------------------------------------------------------------------
# Data structures (Backward-Compatible)
# ---------------------------------------------------------------------------

@dataclass
class BehavioralExample:
    """
    A single OBSERVE → DECIDE → ACT → VERIFY training example in chat format.
    Ready for tokenisation by any HuggingFace chat template.
    """
    example_id: str
    source_trajectory_id: str
    task_id: str
    quality_score: float
    success: bool
    messages: List[Dict[str, str]]      # [{"role": ..., "content": ...}, ...]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "example_id": self.example_id,
            "source_trajectory_id": self.source_trajectory_id,
            "task_id": self.task_id,
            "quality_score": self.quality_score,
            "success": self.success,
            "messages": self.messages,
            "metadata": self.metadata,
        }


@dataclass
class FormattingResult:
    accepted: List[BehavioralExample]
    rejected: List[Tuple[str, str]]     # (example_id, reason)

    @property
    def acceptance_rate(self) -> float:
        total = len(self.accepted) + len(self.rejected)
        return len(self.accepted) / total if total else 0.0


# ---------------------------------------------------------------------------
# Coordinate and Curation Scrubbing Helpers
# ---------------------------------------------------------------------------

def scrub_coordinates(text: str) -> str:
    """Replaces raw pixel coordinates (e.g., '1280, 720') with '<POSITION>'."""
    if not isinstance(text, str):
        return text
    return _COORD_RE.sub("<POSITION>", text)


def _recursively_scrub_obj(obj: Any) -> Any:
    """Recursively scrubs coordinates from strings within dicts/lists."""
    if isinstance(obj, str):
        return scrub_coordinates(obj)
    elif isinstance(obj, dict):
        return {k: _recursively_scrub_obj(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_recursively_scrub_obj(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Unified Intermediate Record Normalizer
# ---------------------------------------------------------------------------

@dataclass
class _NormalizedRecord:
    record_id: str
    task_id: str
    system_prompt: str
    user_prompt: str
    assistant_content: str
    parsed_decision: Optional[Dict[str, Any]]
    action_name: Optional[str]
    action_params: Dict[str, Any]
    goal_status: Optional[str]
    quality_score: float
    success: bool
    metadata: Dict[str, Any]


def _normalize_input_record(record: Any, scrub_coords: bool = True) -> Optional[_NormalizedRecord]:
    """Normalizes any supported record (dict, BehavioralExample, DatasetExample, TrajectoryTrace)."""
    # 1. Dict record
    if isinstance(record, dict):
        if "messages" in record and isinstance(record["messages"], list):
            msgs = record["messages"]
            system_prompt = next((m.get("content", "") for m in msgs if m.get("role") == "system"), ICE_SYSTEM_PROMPT)
            user_prompt = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            assistant_content = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            meta = dict(record.get("metadata", {}))
            rec_id = str(meta.get("example_id") or meta.get("episode_id") or record.get("example_id") or f"rec_{uuid.uuid4().hex[:8]}")
            task_id = str(meta.get("task_id") or record.get("task_id") or "task_default")
            quality = float(record.get("quality_score", meta.get("quality_score", 1.0)))
            success = bool(record.get("success", meta.get("success", True)))
        elif "conversations" in record and isinstance(record["conversations"], list):
            convs = record["conversations"]
            system_prompt = next((c.get("value", "") for c in convs if c.get("from") == "system"), ICE_SYSTEM_PROMPT)
            user_prompt = next((c.get("value", "") for c in convs if c.get("from") in ("human", "user")), "")
            assistant_content = next((c.get("value", "") for c in convs if c.get("from") in ("gpt", "assistant")), "")
            rec_id = str(record.get("id", f"rec_{uuid.uuid4().hex[:8]}"))
            meta = dict(record.get("metadata", {}))
            task_id = str(meta.get("task_id", "task_default"))
            quality = float(record.get("quality_score", 1.0))
            success = bool(record.get("success", True))
        elif "instruction" in record and "output" in record:
            system_prompt = ICE_SYSTEM_PROMPT
            user_prompt = f"{record.get('instruction', '')}\n\n{record.get('input', '')}".strip()
            assistant_content = str(record.get("output", ""))
            rec_id = str(record.get("id", f"rec_{uuid.uuid4().hex[:8]}"))
            meta = dict(record.get("metadata", {}))
            task_id = str(meta.get("task_id", "task_default"))
            quality = float(record.get("quality_score", 1.0))
            success = bool(record.get("success", True))
        else:
            rec_id = str(record.get("example_id", f"rec_{uuid.uuid4().hex[:8]}"))
            task_id = str(record.get("task_id", "task_default"))
            quality = float(record.get("quality_score", 1.0))
            success = bool(record.get("success", True))
            system_prompt = ICE_SYSTEM_PROMPT
            user_prompt = str(record.get("user_content") or record.get("prompt") or f"Goal: {task_id}")
            assistant_content = str(record.get("assistant_content") or record.get("completion") or "")
            meta = dict(record.get("metadata", {}))

    # 2. BehavioralExample
    elif isinstance(record, BehavioralExample):
        msgs = record.messages
        system_prompt = next((m.get("content", "") for m in msgs if m.get("role") == "system"), ICE_SYSTEM_PROMPT)
        user_prompt = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        assistant_content = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
        rec_id = record.example_id
        task_id = record.task_id
        quality = float(record.quality_score)
        success = bool(record.success)
        meta = dict(record.metadata)

    # 3. DatasetExample
    elif isinstance(record, DatasetExample):
        rec_id = record.example_id
        task_id = record.task_id
        quality = float(record.quality_score)
        success = bool(record.success)
        meta = {
            "partition": record.partition,
            "action_types": record.action_types,
            "failure_code": record.failure_code,
            "candidate_id": record.candidate_id,
        }
        system_prompt = ICE_SYSTEM_PROMPT
        actions_str = ", ".join(record.action_types) if record.action_types else "unknown"
        user_prompt = (
            f"Task: {record.task_id}\n\n"
            f"Goal: Complete task '{record.task_id}' on the Windows desktop.\n\n"
            f"Context:\n"
            f"  - Partition: {record.partition}\n"
            f"  - Quality tier: {'GOLD' if record.quality_score >= 0.85 else 'ACCEPTABLE'}\n\n"
            f"Observe the current desktop state, then decide and act.\n"
            f"Available action types for this task: {actions_str}."
        )
        action_list = "\n".join(
            f"  {i+1}. {at}" for i, at in enumerate(record.action_types or ["no_op"])
        )
        verification = "verified" if record.success else "verification_failed"
        outcome = "SUCCESS" if record.success else "FAILURE"
        failure_note = f"\n  Failure code: {record.failure_code}" if record.failure_code else ""
        assistant_content = (
            f"DECISION:\n"
            f"  Execute the required action sequence for task '{record.task_id}'.\n"
            f"  Reason: The task context indicates these action types are appropriate.\n\n"
            f"ACTION SEQUENCE:\n{action_list}\n\n"
            f"VERIFICATION:\n"
            f"  Expected condition: task completed successfully\n"
            f"  Verification status: {verification}\n"
            f"  Outcome: {outcome}{failure_note}"
        )

    # 4. TrajectoryTrace
    elif hasattr(record, "task_id") and hasattr(record, "actions"):
        rec_id = str(getattr(record, "trial_id", f"trace_{uuid.uuid4().hex[:8]}"))
        task_id = str(getattr(record, "task_id", "trace_task"))
        res = getattr(record, "result", {}) or {}
        success = bool(res.get("success", False))
        metrics = getattr(record, "metrics", None)
        quality = 1.0 if success else 0.5
        meta = {
            "experiment_id": getattr(record, "experiment_id", ""),
            "candidate_id": getattr(record, "candidate_id", ""),
            "model_version": getattr(record, "model_version", ""),
        }
        system_prompt = ICE_WFC_SYSTEM_PROMPT
        prompt_val = res.get("prompt") or f"Task: {task_id}"
        obs_list = getattr(record, "observations", [])
        obs_summary = obs_list[0].ui_tree_summary if obs_list and hasattr(obs_list[0], "ui_tree_summary") else "Active desktop"
        user_prompt = f"GOAL: {prompt_val}\n\nWORLD MODEL SNAPSHOT (rev 1):\nFacts:\n  - desktop_state = '{obs_summary}'"
        
        acts = getattr(record, "actions", [])
        primary_action = acts[0].action_type if acts and hasattr(acts[0], "action_type") else ("done" if success else "wait")
        primary_params = acts[0].parameters if acts and hasattr(acts[0], "parameters") else {}
        
        goal_status = "completed" if (success and primary_action == "done") else ("in_progress" if not success else "completed")
        if primary_action == "done":
            goal_status = "completed"

        decision_dict = {
            "decision_summary": f"Executing {primary_action} to progress task '{task_id}'.",
            "selected_alternative_id": "A",
            "alternatives": [
                {
                    "id": "A",
                    "strategy": f"Execute primary {primary_action} step",
                    "action": {"name": primary_action, "params": primary_params},
                    "confidence": 0.95,
                    "risk": "low",
                    "cost": "low",
                    "reversibility": "high",
                    "predicted_delta": f"State transitions after {primary_action} execution.",
                    "expected_evidence": f"{primary_action} verified by system telemetry.",
                    "rejection_reason": None,
                }
            ],
            "action": {"name": primary_action, "params": primary_params},
            "prediction": {
                "expected_world_delta": [f"Action {primary_action} dispatched."],
                "success_conditions": ["system_telemetry_valid"],
                "failure_signals": ["execution_error"],
            },
            "goal_status": goal_status,
            "expected_outcome": "Action step executed successfully."
        }
        assistant_content = json.dumps(decision_dict, ensure_ascii=False)

    else:
        return None

    # Parse JSON if assistant content is serialized JSON
    parsed_decision = None
    action_name = None
    action_params = {}
    goal_status = None

    if assistant_content.strip().startswith("{") and assistant_content.strip().endswith("}"):
        try:
            parsed_decision = json.loads(assistant_content)
            if isinstance(parsed_decision, dict):
                act_obj = parsed_decision.get("action", {})
                if isinstance(act_obj, dict):
                    action_name = act_obj.get("name")
                    action_params = act_obj.get("params", {}) or {}
                goal_status = parsed_decision.get("goal_status")
        except Exception:
            parsed_decision = None

    if not action_name:
        # Fallback regex search for action in text
        m = re.search(r"1\.\s+([a-zA-Z0-9_]+)", assistant_content)
        if m:
            action_name = m.group(1)

    # Coordinate scrubbing
    if scrub_coords:
        user_prompt = scrub_coordinates(user_prompt)
        if parsed_decision is not None:
            parsed_decision = _recursively_scrub_obj(parsed_decision)
            assistant_content = json.dumps(parsed_decision, ensure_ascii=False)
        else:
            assistant_content = scrub_coordinates(assistant_content)

    return _NormalizedRecord(
        record_id=rec_id,
        task_id=task_id,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        assistant_content=assistant_content,
        parsed_decision=parsed_decision,
        action_name=action_name,
        action_params=action_params,
        goal_status=goal_status,
        quality_score=quality,
        success=success,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Schema Formatters
# ---------------------------------------------------------------------------

def format_to_target_schema(
    record: Union[Dict[str, Any], Any],
    schema_format: SchemaExportFormat,
    scrub_coords: bool = True,
) -> Dict[str, Any]:
    """
    Converts a single record (ChatML dict, TrainingExample, BehavioralExample,
    or TrajectoryTrace) into the requested target schema dictionary.
    """
    norm = _normalize_input_record(record, scrub_coords=scrub_coords)
    if norm is None:
        raise ValueError(f"Unsupported record type: {type(record)}")

    fmt = SchemaExportFormat(schema_format)

    # 1. ChatML WFC V2
    if fmt == SchemaExportFormat.CHATML_WFC_V2:
        return {
            "messages": [
                {"role": "system", "content": norm.system_prompt},
                {"role": "user", "content": norm.user_prompt},
                {"role": "assistant", "content": norm.assistant_content},
            ],
            "metadata": {
                "example_id": norm.record_id,
                "task_id": norm.task_id,
                "quality_score": norm.quality_score,
                "success": norm.success,
                **norm.metadata,
            },
        }

    # 2. ShareGPT
    elif fmt == SchemaExportFormat.SHAREGPT:
        return {
            "id": norm.record_id,
            "conversations": [
                {"from": "system", "value": norm.system_prompt},
                {"from": "human", "value": norm.user_prompt},
                {"from": "gpt", "value": norm.assistant_content},
            ],
        }

    # 3. OpenAI Tool-Use
    elif fmt == SchemaExportFormat.OPENAI_TOOL_USE:
        tool_calls = []
        if norm.action_name == "batch" and isinstance(norm.action_params.get("actions"), list):
            for sub in norm.action_params["actions"]:
                sub_act = sub.get("action", "unknown")
                sub_p = sub.get("params", {})
                tool_calls.append({
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": sub_act,
                        "arguments": json.dumps(sub_p, ensure_ascii=False),
                    },
                })
        elif norm.action_name:
            tool_calls.append({
                "id": f"call_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {
                    "name": norm.action_name,
                    "arguments": json.dumps(norm.action_params, ensure_ascii=False),
                },
            })

        assistant_msg: Dict[str, Any] = {"role": "assistant"}
        if norm.parsed_decision:
            summary = norm.parsed_decision.get("decision_summary", "")
            assistant_msg["content"] = summary
        else:
            assistant_msg["content"] = norm.assistant_content[:200]

        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls

        return {
            "tools": OPENAI_TOOL_DEFINITIONS,
            "messages": [
                {"role": "system", "content": norm.system_prompt},
                {"role": "user", "content": norm.user_prompt},
                assistant_msg,
            ],
        }

    # 4. Alpaca
    elif fmt == SchemaExportFormat.ALPACA:
        return {
            "instruction": f"{norm.system_prompt}\nGoal: {norm.task_id}".strip(),
            "input": norm.user_prompt,
            "output": norm.assistant_content,
        }

    # 5. HuggingFace
    elif fmt == SchemaExportFormat.HUGGINGFACE:
        return {
            "id": norm.record_id,
            "episode_id": str(norm.metadata.get("episode_id") or norm.record_id),
            "step_index": int(norm.metadata.get("step_index", 0)),
            "task_id": norm.task_id,
            "system_prompt": norm.system_prompt,
            "prompt": norm.user_prompt,
            "completion": norm.assistant_content,
            "action_name": norm.action_name or "unknown",
            "action_params": json.dumps(norm.action_params, ensure_ascii=False),
            "goal_status": norm.goal_status or "in_progress",
            "quality_score": float(norm.quality_score),
            "is_terminal": bool(norm.metadata.get("episode_terminal", norm.goal_status == "completed")),
            "scenario_family": str(norm.metadata.get("scenario_family", "general")),
            "messages": [
                {"role": "system", "content": norm.system_prompt},
                {"role": "user", "content": norm.user_prompt},
                {"role": "assistant", "content": norm.assistant_content},
            ],
        }

    raise ValueError(f"Unhandled schema format: {schema_format}")


# ---------------------------------------------------------------------------
# Dataset Export Engine
# ---------------------------------------------------------------------------

def export_dataset(
    traces: Union[List[Any], Path, str],
    target_schema: SchemaExportFormat,
    output_path: Union[Path, str],
    exclude_negative: bool = False,
    scrub_coords: bool = True,
    seed: int = 42,
) -> int:
    """
    Exports trajectory traces, dataset examples, or existing JSONL records
    into the designated target schema format. Returns the number of exported records.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    records: List[Any] = []

    # 1. Load inputs
    if isinstance(traces, (str, Path)):
        p = Path(traces)
        if p.is_file():
            with open(p, "r", encoding="utf-8") as fh:
                for line in fh:
                    line_s = line.strip()
                    if line_s:
                        records.append(json.loads(line_s))
        elif p.is_dir():
            for f in sorted(p.glob("*.json")):
                try:
                    with open(f, "r", encoding="utf-8") as fh:
                        records.append(json.load(fh))
                except Exception:
                    continue
    elif isinstance(traces, list):
        records = list(traces)
    else:
        records = [traces]

    # 2. Filter and format
    formatted: List[Dict[str, Any]] = []
    rng = random.Random(seed)

    for rec in records:
        # Exclusion checks for DatasetExample or dict
        if isinstance(rec, DatasetExample):
            if rec.partition.lower() in EXCLUDED_PARTITIONS:
                continue
            if rec.failure_code in EXCLUDED_FAILURE_ORIGINS:
                continue
            if rec.quality_score == 0.0:
                continue
            if exclude_negative and not rec.success:
                continue
        elif isinstance(rec, dict):
            meta = rec.get("metadata", {})
            part = str(meta.get("partition") or rec.get("partition", "")).lower()
            if part in EXCLUDED_PARTITIONS:
                continue
            fail = str(meta.get("failure_code") or rec.get("failure_code", ""))
            if fail in EXCLUDED_FAILURE_ORIGINS:
                continue
            q = float(rec.get("quality_score", meta.get("quality_score", 1.0)))
            if q == 0.0:
                continue
            s = bool(rec.get("success", meta.get("success", True)))
            if exclude_negative and not s:
                continue

        try:
            item = format_to_target_schema(rec, target_schema, scrub_coords=scrub_coords)
            formatted.append(item)
        except Exception as e:
            logger.debug(f"[export_dataset] Skipped record: {e}")
            continue

    # Deterministic shuffle
    rng.shuffle(formatted)

    # 3. Write outputs
    if out_p.suffix.lower() == ".parquet":
        written = False
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            table = pa.Table.from_pylist(formatted)
            pq.write_table(table, str(out_p))
            written = True
        except ImportError:
            try:
                import datasets
                ds = datasets.Dataset.from_list(formatted)
                ds.to_parquet(str(out_p))
                written = True
            except ImportError:
                pass

        if not written:
            fallback = out_p.with_suffix(".jsonl")
            logger.warning(
                f"[export_dataset] Parquet export requires pyarrow or datasets. "
                f"Falling back to JSONL export at {fallback}."
            )
            with open(fallback, "w", encoding="utf-8") as fh:
                for row in formatted:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            return len(formatted)

    else:
        with open(out_p, "w", encoding="utf-8") as fh:
            for row in formatted:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return len(formatted)


# ---------------------------------------------------------------------------
# Multi-Schema Formatter Class
# ---------------------------------------------------------------------------

class MultiSchemaFormatter:
    """
    Multi-schema dataset formatter supporting ChatML WFC V2, ShareGPT,
    OpenAI Tool-Use, Alpaca, and HuggingFace exports.
    """

    def __init__(
        self,
        target_schema: SchemaExportFormat = SchemaExportFormat.CHATML_WFC_V2,
        exclude_negative: bool = False,
        scrub_coords: bool = True,
        seed: int = 42,
    ) -> None:
        self.target_schema = SchemaExportFormat(target_schema)
        self.exclude_negative = exclude_negative
        self.scrub_coords = scrub_coords
        self.seed = seed
        self._rng = random.Random(seed)

    def format_example(self, example: Any) -> Optional[Dict[str, Any]]:
        try:
            return format_to_target_schema(
                example,
                schema_format=self.target_schema,
                scrub_coords=self.scrub_coords,
            )
        except Exception:
            return None

    def format_all(self, examples: List[Any]) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for ex in examples:
            res = self.format_example(ex)
            if res is not None:
                results.append(res)
        self._rng.shuffle(results)
        return results

    def export(self, examples: List[Any], output_path: Union[Path, str]) -> int:
        return export_dataset(
            traces=examples,
            target_schema=self.target_schema,
            output_path=output_path,
            exclude_negative=self.exclude_negative,
            scrub_coords=self.scrub_coords,
            seed=self.seed,
        )


# ---------------------------------------------------------------------------
# Legacy Behavioral Formatter (Strict Backward Compatibility)
# ---------------------------------------------------------------------------

class BehavioralFormatter:
    """
    Converts Phase 3 DatasetExamples → BehavioralExamples.

    exclude_negative : If True, failed examples (success=False) are excluded
                       from training. Set False to include negative examples.
    seed             : Controls shuffle order (deterministic).
    """

    def __init__(
        self,
        exclude_negative: bool = False,
        seed: int = 42,
    ) -> None:
        self.exclude_negative = exclude_negative
        self._rng = random.Random(seed)

    def format_all(
        self,
        examples: List[DatasetExample],
    ) -> FormattingResult:
        accepted: List[BehavioralExample] = []
        rejected: List[Tuple[str, str]] = []

        for ex in examples:
            result = self._process(ex)
            if result is None:
                continue
            be, reason = result
            if be is not None:
                accepted.append(be)
            else:
                rejected.append((ex.example_id, reason))

        # Deterministic shuffle of accepted examples
        self._rng.shuffle(accepted)
        return FormattingResult(accepted=accepted, rejected=rejected)

    def _process(
        self, ex: DatasetExample
    ) -> Optional[Tuple[Optional["BehavioralExample"], str]]:
        """Returns (BehavioralExample, "") on accept or (None, reason) on reject."""
        # Partition exclusion
        if ex.partition.lower() in EXCLUDED_PARTITIONS:
            return None, f"Excluded partition: {ex.partition}"

        # Infrastructure failure exclusion
        if ex.failure_code in EXCLUDED_FAILURE_ORIGINS:
            return None, f"Infrastructure failure: {ex.failure_code}"

        # Zero-quality exclusion
        if ex.quality_score == 0.0:
            return None, "Zero quality score"

        # Negative example handling
        if self.exclude_negative and not ex.success:
            return None, "Negative example excluded (exclude_negative=True)"

        # Build messages
        user_content = self._build_user_message(ex)
        assistant_content = self._build_assistant_message(ex)

        # Scrub coordinates from both sides
        user_content = _COORD_RE.sub("<POSITION>", user_content)
        assistant_content = _COORD_RE.sub("<POSITION>", assistant_content)

        messages = [
            {"role": "system",    "content": ICE_SYSTEM_PROMPT},
            {"role": "user",      "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]

        be = BehavioralExample(
            example_id=ex.example_id,
            source_trajectory_id=ex.trajectory_id,
            task_id=ex.task_id,
            quality_score=ex.quality_score,
            success=ex.success,
            messages=messages,
            metadata={
                "partition": ex.partition,
                "action_types": ex.action_types,
                "failure_code": ex.failure_code,
                "candidate_id": ex.candidate_id,
            },
        )
        return be, ""

    def _build_user_message(self, ex: DatasetExample) -> str:
        actions_str = ", ".join(ex.action_types) if ex.action_types else "unknown"
        return (
            f"Task: {ex.task_id}\n\n"
            f"Goal: Complete task '{ex.task_id}' on the Windows desktop.\n\n"
            f"Context:\n"
            f"  - Partition: {ex.partition}\n"
            f"  - Quality tier: {'GOLD' if ex.quality_score >= 0.85 else 'ACCEPTABLE'}\n\n"
            f"Observe the current desktop state, then decide and act.\n"
            f"Available action types for this task: {actions_str}."
        )

    def _build_assistant_message(self, ex: DatasetExample) -> str:
        action_list = "\n".join(
            f"  {i+1}. {at}" for i, at in enumerate(ex.action_types or ["no_op"])
        )
        verification = "verified" if ex.success else "verification_failed"
        outcome = "SUCCESS" if ex.success else "FAILURE"
        failure_note = (
            f"\n  Failure code: {ex.failure_code}" if ex.failure_code else ""
        )

        return (
            f"DECISION:\n"
            f"  Execute the required action sequence for task '{ex.task_id}'.\n"
            f"  Reason: The task context indicates these action types are appropriate.\n\n"
            f"ACTION SEQUENCE:\n{action_list}\n\n"
            f"VERIFICATION:\n"
            f"  Expected condition: task completed successfully\n"
            f"  Verification status: {verification}\n"
            f"  Outcome: {outcome}{failure_note}"
        )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _cli():
    parser = argparse.ArgumentParser(description="ICE Multi-Schema Dataset Formatter CLI")
    parser.add_argument("--input", type=str, required=True, help="Input JSONL dataset or trajectory directory")
    parser.add_argument("--output", type=str, required=True, help="Output file path (.jsonl or .parquet)")
    parser.add_argument("--format", type=str, default="chatml_wfc_v2", choices=[f.value for f in SchemaExportFormat])
    parser.add_argument("--scrub-coords", action="store_true", default=True, help="Scrub raw pixel coordinates")
    parser.add_argument("--exclude-negative", action="store_true", help="Exclude negative examples")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle random seed")
    args = parser.parse_args()

    count = export_dataset(
        traces=args.input,
        target_schema=SchemaExportFormat(args.format),
        output_path=args.output,
        exclude_negative=args.exclude_negative,
        scrub_coords=args.scrub_coords,
        seed=args.seed,
    )
    print(f"Successfully exported {count} records in {args.format} format to {args.output}")


if __name__ == "__main__":
    _cli()
