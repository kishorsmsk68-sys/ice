"""Deterministic and local ONNX/ML model reasoning for offline execution."""

from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path
from typing import Any
from loguru import logger

_local_model = None
_local_model_attempted = False


def _get_local_model():
    """Attempt to load a trained local routing model from models/ directory."""
    global _local_model, _local_model_attempted
    if _local_model is not None or _local_model_attempted:
        return _local_model
    _local_model_attempted = True

    from ice.config import cfg
    models_dir = cfg.models_dir

    # Option 1: Pickle pipeline from train_local_router.py
    pkl_path = models_dir / "local_router.pkl"
    if pkl_path.exists():
        try:
            import pickle
            with open(pkl_path, "rb") as f:
                _local_model = pickle.load(f)
            logger.success("[OfflineReasoning] Loaded local ML router pipeline.")
            return _local_model
        except Exception as e:
            logger.warning(f"[OfflineReasoning] Could not load {pkl_path}: {e}")

    # Option 2: ONNX Runtime model
    for onnx_name in ("local_router.onnx", "qwen_router.onnx", "classifier.onnx"):
        onnx_path = models_dir / onnx_name
        if onnx_path.exists():
            try:
                import onnxruntime as ort
                _local_model = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                logger.success(f"[OfflineReasoning] Loaded local ONNX model: {onnx_name}")
                return _local_model
            except Exception as e:
                logger.warning(f"[OfflineReasoning] Could not load ONNX model {onnx_name}: {e}")

    return None


def _instruction(prompt: str) -> str:
    """Extract the user/step instruction from the assembled reasoning prompt."""
    text = str(prompt or "").strip()
    match = re.search(r"USER INSTRUCTION:\s*(.*?)(?:\n\nSCREEN INFO:|\Z)", text, re.DOTALL)
    value = match.group(1).strip() if match else text
    if value.startswith("{"):
        try:
            data = json.loads(value)
            for key in ("instruction", "command", "goal", "action"):
                if data.get(key):
                    return str(data[key]).strip()
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
    return value


def offline_action(prompt: str) -> dict[str, Any] | None:
    """Return an action for deterministic or local ML/ONNX offline cases."""
    instruction = _instruction(prompt)
    value = instruction.lower().strip().rstrip(".!?")

    # 1. URL pattern
    url = re.search(r"https?://[^\s]+", instruction, re.IGNORECASE)
    if url:
        return {
            "thought": "Offline fallback: opening the explicitly supplied URL.",
            "action": "open_url",
            "params": {"url": url.group(0).rstrip(".,")},
        }

    # 2. Known local apps
    app_match = re.match(r"(?:please\s+)?(?:open|launch|start)\s+(?:the\s+)?(.+)$", value)
    if app_match:
        name = app_match.group(1).strip()
        name = re.sub(r"\s+(?:application|app)$", "", name).strip()
        known_apps = {
            "calculator": "calc.exe",
            "notepad": "notepad.exe",
            "file explorer": "explorer.exe",
            "explorer": "explorer.exe",
            "paint": "mspaint.exe",
            "task manager": "taskmgr.exe",
        }
        if name in known_apps:
            return {
                "thought": f"Offline fallback: opening the known local application {name}.",
                "action": "open_app",
                "params": {"name": known_apps[name]},
            }

    # 3. Button clicking
    button_match = re.match(r"(?:please\s+)?click\s+(?:the\s+)?(.+?)(?:\s+button)?$", value)
    if button_match:
        label = button_match.group(1).strip()
        if label and len(label) <= 80:
            return {
                "thought": "Offline fallback: using the named UIA button role.",
                "action": "click_by_role",
                "params": {"role": "button", "name": label},
            }

    # 4. Scrolling
    if value.startswith("scroll "):
        direction = "up" if "up" in value else "down"
        return {
            "thought": "Offline fallback: scrolling in the requested direction.",
            "action": "scroll",
            "params": {"direction": direction, "amount": 3},
        }

    # 5. Volume control
    vol_target_match = re.search(
        r'(?:(?:set|turn|put|change|adjust|increase|decrease|raise|lower)\s+(?:(?:up|down)\s+)?(?:the\s+)?(?:system\s+)?(?:volume|sound)|(?:system\s+)?(?:volume|sound))\s*(?:up\s+to|down\s+to|to|at)?\s*(\d{1,3})\s*(?:%|percent)?',
        value,
    )
    if vol_target_match:
        target_pct = max(0.0, min(1.0, int(vol_target_match.group(1)) / 100.0))
        return {
            "thought": f"Offline fallback: setting system volume to {int(target_pct * 100)}%.",
            "action": "set_volume",
            "params": {"level": target_pct},
        }
    if "volume up" in value or "increase volume" in value:
        return {
            "thought": "Offline fallback: increasing system volume.",
            "action": "hotkey",
            "params": {"keys": ["volumeup", "volumeup", "volumeup"]},
        }
    if "volume down" in value or "decrease volume" in value or "lower volume" in value:
        return {
            "thought": "Offline fallback: decreasing system volume.",
            "action": "hotkey",
            "params": {"keys": ["volumedown", "volumedown", "volumedown"]},
        }
    if "mute" in value or "unmute" in value:
        return {
            "thought": "Offline fallback: toggling mute.",
            "action": "hotkey",
            "params": {"keys": ["volumemute"]},
        }

    # 5. Local ML model prediction if available
    model = _get_local_model()
    if model is not None and hasattr(model, "predict"):
        try:
            pred = model.predict([f"Input: {instruction} | Failure: none"])[0]
            if pred and isinstance(pred, str):
                logger.info(f"[OfflineReasoning] Local model predicted: {pred}")
        except Exception as e:
            logger.debug(f"[OfflineReasoning] Local model prediction error: {e}")

    return None


def parse_action_tokens(raw: str) -> dict[str, Any] | None:
    """
    Octopus v2 Functional Action Token fast-path parser.
    Parses compact action tokens such as:
      <n_call>action_name(params)<n_call>
      <call:action_name(params)>
    Returns standardized action dict {'thought': ..., 'action': ..., 'params': ...}
    or None if raw does not match functional action token syntax.
    """
    if not raw or not isinstance(raw, str):
        return None

    raw_clean = raw.strip()

    # Pattern 1: <n_call>func(args)<n_call>
    m1 = re.search(r"<n_call>([a-zA-Z_][a-zA-Z0-9_]*)\s*\((.*?)\)\s*<n_call>", raw_clean, re.DOTALL)
    # Pattern 2: <call:func(args)>
    m2 = re.search(r"<call:([a-zA-Z_][a-zA-Z0-9_]*)\s*\((.*?)\)>", raw_clean, re.DOTALL)

    match = m1 or m2
    if not match:
        return None

    action_name = match.group(1).strip()
    args_str = match.group(2).strip()

    params: dict[str, Any] = {}

    if args_str:
        # Parse arguments safely via AST
        try:
            expr = ast.parse(f"dummy({args_str})", mode="eval")
            call_node = expr.body
            if isinstance(call_node, ast.Call):
                # Extract keyword args
                for kw in call_node.keywords:
                    try:
                        val = ast.literal_eval(kw.value)
                        params[kw.arg] = val
                    except Exception:
                        pass

                # Extract positional args
                pos_vals = []
                for a in call_node.args:
                    try:
                        pos_vals.append(ast.literal_eval(a))
                    except Exception:
                        pass

                # Map positional arguments to standard parameter names based on action_name
                if pos_vals:
                    if action_name == "click":
                        if len(pos_vals) == 1:
                            params["element_id"] = pos_vals[0]
                        elif len(pos_vals) >= 2:
                            params["x"] = pos_vals[0]
                            params["y"] = pos_vals[1]
                            if len(pos_vals) >= 3:
                                params["button"] = pos_vals[2]
                    elif action_name in ("double_click", "triple_click", "right_click", "hover"):
                        if len(pos_vals) == 1:
                            params["element_id"] = pos_vals[0]
                        elif len(pos_vals) >= 2:
                            params["x"] = pos_vals[0]
                            params["y"] = pos_vals[1]
                    elif action_name in ("mouse_down", "mouse_up"):
                        if len(pos_vals) == 1:
                            if isinstance(pos_vals[0], str) and pos_vals[0] in ("left", "right", "middle"):
                                params["button"] = pos_vals[0]
                            else:
                                params["element_id"] = pos_vals[0]
                        elif len(pos_vals) >= 2:
                            params["x"] = pos_vals[0]
                            params["y"] = pos_vals[1]
                    elif action_name == "type":
                        if len(pos_vals) >= 1:
                            params["text"] = pos_vals[0]
                        if len(pos_vals) >= 2:
                            params["enter"] = bool(pos_vals[1])
                    elif action_name == "drag":
                        if len(pos_vals) >= 4:
                            params["x"] = pos_vals[0]
                            params["y"] = pos_vals[1]
                            params["dx"] = pos_vals[2]
                            params["dy"] = pos_vals[3]
                    elif action_name == "scroll":
                        if len(pos_vals) >= 1:
                            if isinstance(pos_vals[0], (int, float)):
                                params["amount"] = pos_vals[0]
                            else:
                                params["direction"] = pos_vals[0]
                        if len(pos_vals) >= 2:
                            params["amount"] = pos_vals[1]
                    elif action_name == "hotkey":
                        if len(pos_vals) == 1 and isinstance(pos_vals[0], (list, tuple)):
                            params["keys"] = list(pos_vals[0])
                        else:
                            params["keys"] = [str(k) for k in pos_vals]
                    elif action_name in ("open_url", "search_web"):
                        if len(pos_vals) >= 1:
                            params["url" if action_name == "open_url" else "query"] = pos_vals[0]
                    elif action_name in ("open_app", "launch_app"):
                        if len(pos_vals) >= 1:
                            params["name"] = pos_vals[0]
                    elif action_name == "terminal_run":
                        if len(pos_vals) >= 1:
                            params["command"] = pos_vals[0]
                    elif action_name in ("speak", "wait", "set_volume"):
                        key = "text" if action_name == "speak" else ("seconds" if action_name == "wait" else "level")
                        if len(pos_vals) >= 1:
                            params[key] = pos_vals[0]
                    elif action_name in ("key_down", "key_up"):
                        if len(pos_vals) >= 1:
                            params["key"] = pos_vals[0]
        except Exception as e:
            logger.debug(f"[OctopusParser] AST parse note: {e}")

    return {
        "thought": f"Octopus v2 fast-path: {action_name}",
        "action": action_name,
        "params": params,
    }

