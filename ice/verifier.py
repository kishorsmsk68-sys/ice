"""
ice/verifier.py
───────────────
Semantic Verification Engine.
After an action is performed, compares the new screenshot against the
planner's expected outcome (OCR or Visual) to strictly verify success.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict
from PIL import Image
from loguru import logger

from ice.config import cfg
from ice.capture import to_base64
from ice.ocr import extract_text


_VERIFIER_SYSTEM = """You are a Screenshot Verification Engine. Your ONLY job is to determine if an action succeeded.

You will receive:
1. The action that was executed.
2. The expected visual outcome.
3. A screenshot taken AFTER the action.

CRITICAL: You MUST respond with ONLY this JSON and nothing else:
{"success": true, "reason": "what you see that confirms or denies success"}

- "success" must be a boolean (true or false), NOT a string.
- "reason" must be a short description of what you see on screen.
- Do NOT output any other keys like "thought", "action", or "params".
- If you see the expected outcome on screen, set success=true.
- If the screen still shows something unrelated, set success=false.
"""


def _call_verifier_vlm(screenshot: Image.Image, action_str: str, expect_vis: str) -> dict:
    """
    Call the vision VLM with the verifier-specific system prompt.
    Returns parsed dict with 'success' and 'reason' keys.
    """
    import httpx
    import time

    img_b64 = to_base64(screenshot, fmt="JPEG")
    user_text = (
        f"ACTION TAKEN: {action_str}\n"
        f"EXPECTED VISUAL OUTCOME: {expect_vis}\n\n"
        f"Look at the screenshot and determine if the expected outcome occurred. "
        f"Reply with ONLY JSON: {{\"success\": true/false, \"reason\": \"what you see\"}}"
    )

    # Try OpenRouter first
    openrouter_key = getattr(cfg.openrouter, "api_key", None)
    if openrouter_key:
        try:
            payload = {
                "model": getattr(cfg.openrouter, "model", "qwen/qwen2.5-vl-72b-instruct"),
                "messages": [
                    {"role": "system", "content": _VERIFIER_SYSTEM},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                            {"type": "text", "text": user_text},
                        ],
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 200,
            }
            headers = {
                "Authorization": f"Bearer {openrouter_key}",
                "Content-Type": "application/json",
            }
            resp = httpx.post(
                f"{cfg.openrouter.base_url}/chat/completions",
                json=payload, headers=headers, timeout=15
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"].strip()
            logger.debug(f"[Verifier] OpenRouter raw: {raw}")
            return _parse_vlm_response(raw)
        except Exception as e:
            logger.debug(f"[Verifier] OpenRouter failed: {e}, trying Groq...")

    # Fallback: Gemini Vision (Groq no longer offers vision models)
    gemini_key = getattr(cfg.gemini, "api_key", None)
    gemini_model = getattr(cfg.gemini, "model", "gemini-2.0-flash")
    if gemini_key:
        try:
            payload = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {
                                "inline_data": {
                                    "mime_type": "image/jpeg",
                                    "data": img_b64,
                                }
                            },
                            {"text": f"{_VERIFIER_SYSTEM}\n\n{user_text}"},
                        ],
                    }
                ],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 200},
            }
            resp = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={gemini_key}",
                json=payload,
                timeout=20,
            )
            resp.raise_for_status()
            raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            logger.debug(f"[Verifier] Gemini fallback raw: {raw}")
            return _parse_vlm_response(raw)
        except Exception as e:
            logger.debug(f"[Verifier] Gemini fallback failed: {e}")

    raise RuntimeError("All VLM providers failed for verification.")


def _parse_vlm_response(raw: str) -> dict:
    """
    Robustly parse the VLM response into {success, reason}.
    Handles markdown fences, non-standard keys, and fallback inference.
    """
    # Strip markdown fences
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip(), flags=re.MULTILINE)
    cleaned = cleaned.strip()

    # Find the first JSON object in the response
    json_match = re.search(r'\{.*?\}', cleaned, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group())
        except json.JSONDecodeError:
            result = {}
    else:
        result = {}

    # Standard case: has 'success' key
    if "success" in result:
        reason = result.get("reason") or result.get("thought") or "No reason provided"
        success_val = result["success"]
        if isinstance(success_val, str):
            success_bool = success_val.lower() == "true"
        else:
            success_bool = bool(success_val)
        return {"success": success_bool, "reason": reason}

    # Fallback: VLM returned reasoning agent format — infer from 'thought'
    thought = result.get("thought", "").lower()
    if thought:
        # Positive signals
        positive = any(w in thought for w in [
            "succeeded", "successful", "occurred", "visible", "correct", 
            "appears", "loaded", "opened", "found", "see the", "shows the",
            "reasonable to assume", "action succeeded"
        ])
        # Negative signals
        negative = any(w in thought for w in [
            "not visible", "did not occur", "failed", "not see", "does not show",
            "cannot see", "no indication", "still shows", "not appear"
        ])
        inferred = positive and not negative
        logger.warning(f"[Verifier] No 'success' key — inferred {inferred} from thought: '{thought[:100]}'")
        return {"success": inferred, "reason": result.get("thought", "Inferred from model response")}

    # Last resort: assume failure
    return {"success": False, "reason": f"Could not parse VLM response: {raw[:200]}"}


def verify_action(screenshot: Image.Image, step_data: Dict[str, Any], action_dict: dict[str, Any]) -> bool:
    """
    Verify if the recent action accomplished the expected outcome.
    """
    action_str = f"{action_dict.get('action')}({action_dict.get('params', {})})"
    expect_ocr = step_data.get("expect_ocr", "")
    expect_vis = step_data.get("expect_visual", "")

    logger.info(f"[Verifier] Verifying: {action_str}")
    logger.info(f"[Verifier] Expecting OCR: '{expect_ocr}' | Visual: '{expect_vis}'")

    # 1. Fast-Path: OCR Check (cheap and reliable)
    if expect_ocr and len(expect_ocr) > 2:
        try:
            screen_text = extract_text(screenshot).lower()
            if expect_ocr.lower() in screen_text:
                logger.info(f"[Verifier] ✓ Fast-Path OCR: Found '{expect_ocr}' on screen.")
                return True
        except Exception as e:
            logger.debug(f"[Verifier] OCR fast-path failed: {e}")

    # 2. VLM Semantic Check — uses its own dedicated prompt
    if not expect_vis:
        logger.debug("[Verifier] No visual expectation set — assuming success.")
        return True

    try:
        result = _call_verifier_vlm(screenshot, action_str, expect_vis)
        success = result["success"]
        reason = result["reason"]

        if success:
            logger.info(f"[Verifier] ✓ VLM Success: {reason}")
        else:
            logger.warning(f"[Verifier] ✗ VLM Failure: {reason}")

        return success
    except Exception as e:
        logger.error(f"[Verifier] VLM check failed ({e}). Failing verification for safety.")
        # Fail closed on error to prevent unsafe execution chains
        return False
