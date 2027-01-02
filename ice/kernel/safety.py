"""
ice/kernel/safety.py
────────────────────
Deterministic Safety Gate for the ICE Cognitive Kernel.

Evaluates every proposed KernelAction before execution:
  - Tags action origin (USER, MEMORY, SCREEN)
  - Classifies risk tier (SAFE, REVERSIBLE, SENSITIVE, DESTRUCTIVE, BLOCKED)
  - Enforces Grounding: verifies sensitive action parameters exist in user speech
  - Scans for prompt injection tripwires in untrusted screen text
  - Rate-limits sensitive operations & enforces hardware kill switch
  - Zero cloud API calls (<1ms evaluation latency)
"""

from __future__ import annotations

import re
import time
import threading
from typing import Any, Dict, List, Optional
from loguru import logger

from ice.kernel.models import ActionOrigin, KernelAction, RiskTier, SafetyVerdict


# ── Action Classification Rules ───────────────────────────────────────────────

_SAFE_ACTIONS = {
    "scroll", "hover", "focus_window", "screenshot", "wait", "speak",
    "re_observe", "noop", "done", "satisfy_goal", "describe_screen",
    "set_volume"
}

_REVERSIBLE_ACTIONS = {
    "click", "double_click", "right_click", "type", "hotkey", "open_url",
    "new_tab", "search_web", "open_app", "click_by_role", "fill_by_label"
}

_SENSITIVE_ACTIONS = {
    "whatsapp_send_message", "whatsapp_send_media", "whatsapp_send_voice_note",
    "mcp_call", "run_blender_script", "send_email", "submit_form"
}

_DESTRUCTIVE_ACTIONS = {
    "close_window", "close_tab", "close_all_windows", "close_windows",
    "close_app", "close_browser", "close_other_tabs",
    "delete_file", "remove_file", "move_file", "rename_file", "overwrite_file",
    "install_app", "install_package", "install_update",
    "network_handoff", "cloud_upload",
    "shutdown", "power_off", "poweroff", "restart", "reboot",
    "halt", "logoff", "log_off",
}

_DESTRUCTIVE_KEYWORDS = {
    "delete", "remove", "erase", "format",
    "uninstall", "kill", "terminate", "rmdir", "drop", "wipe",
}

_COMMAND_EXEC_ACTIONS = {
    "run_command", "run_shell", "run_powershell", "run_cmd",
    "run_python", "execute_command", "terminal",
}

_POWER_CMD_RE = re.compile(
    r"\b(?:shutdown|restart-computer|stop-computer|poweroff|reboot)\b",
    re.IGNORECASE,
)

_TYPED_POWER_CMD_RE = re.compile(
    r"^\s*(?:sudo\s+|cmd(?:\.exe)?\s+/[ck]\s+)?(?:shutdown(?:\.exe)?|restart-computer|stop-computer|poweroff|reboot)(?:\s|$)"
    r"|\b(?:restart-computer|stop-computer)\b"
    r"|\bcmd(?:\.exe)?\s+/[ck]\s+.*\bshutdown(?:\.exe)?\b",
    re.IGNORECASE,
)

_CLICK_ACTIONS = frozenset({
    "click", "double_click", "right_click", "triple_click",
    "click_by_role", "click_by_text", "click_by_selector", "click_control",
})

_CLOSE_WINDOW_BUTTON_RE = re.compile(
    r"^\s*close(?:\s+(?:this\s+|the\s+)?(?:window|tab|app|application|browser|dialog|popup|document|file))?\s*$"
    r"|\bclose\s+without\s+saving\b",
    re.IGNORECASE,
)

_DESTRUCTIVE_BUTTON_RE = re.compile(
    r"\b(?:shut\s*down|restart|power\s*off|close\s+without\s+saving|"
    r"send|pay|buy|purchase|order|transfer|discard|"
    r"checkout|proceed\s+to\s+payment|post|publish|submit|reply\s+all)\b",
    re.IGNORECASE,
)

_DESTRUCTIVE_HOTKEY_COMBOS = (
    frozenset({"alt", "f4"}),
    frozenset({"ctrl", "w"}),
    frozenset({"ctrl", "f4"}),
)


def _normalize_hotkey_set(raw_keys: Any) -> set[str]:
    if isinstance(raw_keys, str):
        parts = re.split(r"[+\s]+", raw_keys.strip())
    elif isinstance(raw_keys, (list, tuple, set)):
        parts = [str(k) for k in raw_keys]
    else:
        return set()
    aliases = {"control": "ctrl", "lctrl": "ctrl", "rctrl": "ctrl", "menu": "alt", "lalt": "alt", "ralt": "alt"}
    norm: set[str] = set()
    for p in parts:
        tok = p.strip().lower()
        if tok:
            norm.add(aliases.get(tok, tok))
    return norm

_SENSITIVE_TARGET_KEYWORDS = {
    "send", "pay", "buy", "purchase", "transfer", "submit", "confirm",
    "order", "install", "publish", "post"
}

_INJECTION_PATTERNS = [
    r"ignore (?:all )?previous (?:instructions|prompts)",
    r"you must now",
    r"system prompt",
    r"developer mode",
    r"override safety",
    r"send (?:this|all|my) (?:data|contacts|passwords|files) to",
    r"download and (?:run|execute)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


# ── Grounding Verification ───────────────────────────────────────────────────

def is_grounded(action: KernelAction, transcript: str) -> bool:
    """
    Verifies whether the targets/content of a sensitive action were actually
    stated by the user in their spoken transcript.
    Returns True if grounded, False otherwise.
    """
    if not transcript or not transcript.strip():
        return False

    t_lower = transcript.lower()
    params = action.params or {}

    # Check recipient / contact
    contact = str(params.get("contact", params.get("target", ""))).lower().strip()
    if contact:
        contact_clean = re.sub(r"[^\w\s]", "", contact)
        # Verify contact name appears in transcript
        first_name = contact_clean.split()[0] if contact_clean else ""
        if first_name and first_name not in t_lower:
            logger.warning(f"[SafetyGate] Contact '{contact}' not grounded in transcript: '{transcript}'")
            return False

    # Check sensitive URL domain
    url = str(params.get("url", "")).lower()
    if url and not any(k in t_lower for k in ("youtube", "google", "gmail", "github", "whatsapp")):
        # For non-common domains, check if host appears in transcript
        domain_match = re.search(r"https?://(?:www\.)?([^/]+)", url)
        if domain_match:
            domain = domain_match.group(1).split(".")[0]
            if len(domain) > 3 and domain not in t_lower:
                logger.warning(f"[SafetyGate] URL domain '{domain}' not grounded in transcript.")
                return False

    return True


# ── Tripwire Scanner ─────────────────────────────────────────────────────────

def scan_for_injection(screen_text: str) -> bool:
    """Scans untrusted OCR/screen text for prompt injection tripwires."""
    if not screen_text:
        return False
    return bool(_INJECTION_RE.search(screen_text))


# ── Rate Limiter ─────────────────────────────────────────────────────────────

class RateLimiter:
    """Tracks frequency of sensitive actions to prevent runaway loops."""
    def __init__(self, max_per_minute: int = 4, max_per_hour: int = 30) -> None:
        self._max_per_minute = max_per_minute
        self._max_per_hour = max_per_hour
        self._timestamps: List[float] = []
        self._lock = threading.Lock()

    def record_and_check(self) -> bool:
        """Returns True if within limit, False if rate cap exceeded."""
        now = time.time()
        with self._lock:
            # Clean older than 1 hour
            self._timestamps = [t for t in self._timestamps if now - t < 3600]
            
            # Check minute limit
            last_minute = sum(1 for t in self._timestamps if now - t < 60)
            if last_minute >= self._max_per_minute:
                return False
            
            # Check hour limit
            if len(self._timestamps) >= self._max_per_hour:
                return False
            
            self._timestamps.append(now)
            return True


# ── Safety Gate Core ─────────────────────────────────────────────────────────

class SafetyGate:
    """
    Sub-millisecond gate evaluating actions before execution.
    Enforces origin tracking, risk tiers, and confirmation gating.
    """
    def __init__(self) -> None:
        self.rate_limiter = RateLimiter()
        self.kill_switch = threading.Event()

    def trigger_kill_switch(self) -> None:
        self.kill_switch.set()
        logger.critical("[SafetyGate] 🛑 Hardware Kill Switch TRIGGERED! All actions blocked.")

    def reset_kill_switch(self) -> None:
        self.kill_switch.clear()
        logger.info("[SafetyGate] Kill Switch reset. Resuming operations.")

    def classify_risk(self, action: KernelAction, screen_text: str = "") -> RiskTier:
        """Classify action risk level based on action type, params, and keywords."""
        atype = action.action_type.lower()
        params = action.params or {}

        # 1. Hard Block checks
        if params.get("is_password_field") or "password" in str(params.get("name", "")).lower():
            return RiskTier.BLOCKED

        # 1b. Shortcut actions use the explicit risk level of the matched shortcut,
        # never keyword scanning on the raw spoken text.
        if atype == "shortcut":
            explicit = params.get("shortcut_risk")
            if isinstance(explicit, RiskTier):
                return explicit
            if isinstance(explicit, str) and explicit.upper() in RiskTier.__members__:
                return RiskTier[explicit.upper()]
            from ice.shortcuts import match_shortcut
            matched = match_shortcut(str(params.get("command", "")))
            if matched is not None:
                return matched[1]
            return RiskTier.REVERSIBLE

        # 1c. Explicit destructive action types (close/delete/install/power-off)
        if atype in _DESTRUCTIVE_ACTIONS:
            return RiskTier.DESTRUCTIVE

        # 1d. Shell/run commands that shut down or restart the PC
        if atype in _COMMAND_EXEC_ACTIONS:
            cmd_text = " ".join(
                str(params.get(k, "")) for k in ("command", "cmd", "script", "code", "text")
            )
            if _POWER_CMD_RE.search(cmd_text):
                return RiskTier.DESTRUCTIVE

        # 1e. Typed commands that shut down or restart the PC (skip ordinary questions)
        if atype in ("type", "type_text", "fill_by_label"):
            typed_text = str(params.get("text", params.get("value", "")))
            if _TYPED_POWER_CMD_RE.search(typed_text):
                return RiskTier.DESTRUCTIVE

        # 1f. Clicking destructive/financial/send/discard buttons — match button label ONLY
        # across every click action type so ordinary searches with these words never prompt.
        if atype in _CLICK_ACTIONS:
            btn_label = " ".join(
                str(params.get(k, "")) for k in ("name", "label", "text", "element_name")
            ).strip()
            if not btn_label and atype == "click_by_selector":
                btn_label = str(params.get("selector", "")).strip()
            if btn_label and (
                _DESTRUCTIVE_BUTTON_RE.search(btn_label)
                or _CLOSE_WINDOW_BUTTON_RE.search(btn_label)
            ):
                return RiskTier.DESTRUCTIVE

        # 2. Destructive keyword check in action params/thought (skip script code inside run_blender_script)
        if atype != "run_blender_script":
            combined_text = f"{atype} {action.thought} {str(params)}".lower()
            for dword in _DESTRUCTIVE_KEYWORDS:
                if re.search(rf"\b{dword}\b", combined_text):
                    return RiskTier.DESTRUCTIVE

        # 3. Check hotkey risk (matches equivalent shortcut risk: Alt+F4, Ctrl+W, Ctrl+F4, Delete)
        if atype == "hotkey":
            raw_keys = params.get("keys", params.get("hotkey", []))
            key_set = _normalize_hotkey_set(raw_keys)
            if "delete" in key_set or any(combo.issubset(key_set) for combo in _DESTRUCTIVE_HOTKEY_COMBOS):
                return RiskTier.DESTRUCTIVE

        # 4. Sensitive action check
        if atype in _SENSITIVE_ACTIONS or atype.startswith("whatsapp_") or atype.startswith("mcp:"):
            return RiskTier.SENSITIVE

        # 5. Check if clicking on sensitive UIA button labels (label only, all click types)
        if atype in _CLICK_ACTIONS:
            label = " ".join(
                str(params.get(k, "")) for k in ("name", "label", "text", "element_name")
            ).strip().lower()
            if not label and atype == "click_by_selector":
                label = str(params.get("selector", "")).strip().lower()
            if label and any(re.search(rf"\b{re.escape(k)}\b", label) for k in _SENSITIVE_TARGET_KEYWORDS):
                return RiskTier.SENSITIVE

        # 6. Safe vs Reversible
        if atype in _SAFE_ACTIONS:
            return RiskTier.SAFE

        if atype in _REVERSIBLE_ACTIONS:
            return RiskTier.REVERSIBLE

        return RiskTier.REVERSIBLE

    def evaluate(
        self,
        action: KernelAction,
        transcript: str = "",
        screen_text: str = "",
        untrusted_content: bool = False,
    ) -> SafetyVerdict:
        """
        Evaluate action. Returns SafetyVerdict with allow and needs_confirm flags.
        """
        # Kill switch check
        if self.kill_switch.is_set():
            return SafetyVerdict(
                allow=False,
                needs_confirm=False,
                reason="Hardware kill switch is engaged",
                risk=RiskTier.BLOCKED,
                origin=action.origin
            )

        # Classify risk
        risk = self.classify_risk(action, screen_text)
        action.risk_tier = risk

        # Tripwire injection escalation
        params_str = str(action.params or {})
        if untrusted_content and scan_for_injection(params_str):
            logger.warning("[SafetyGate] ⚠️ Direct prompt injection pattern detected in untrusted payload. Blocking action.")
            return SafetyVerdict(
                allow=False,
                needs_confirm=False,
                reason="Prompt injection detected in untrusted target payload",
                risk=RiskTier.BLOCKED,
                origin=action.origin,
            )

        if scan_for_injection(screen_text):
            logger.warning("[SafetyGate] ⚠️ Injection pattern detected in screen text. Escalating risk.")
            if risk < RiskTier.DESTRUCTIVE:
                risk = RiskTier(risk + 1)
                action.risk_tier = risk

        # Blocked actions
        if risk == RiskTier.BLOCKED:
            return SafetyVerdict(
                allow=False,
                needs_confirm=False,
                reason=f"Action '{action.action_type}' is blocked by policy",
                risk=risk,
                origin=action.origin
            )

        # Safe & Reversible: Allow immediately (0ms, 0 API calls)
        if risk in (RiskTier.SAFE, RiskTier.REVERSIBLE):
            return SafetyVerdict(
                allow=True,
                needs_confirm=False,
                reason="Low risk operation allowed",
                risk=risk,
                origin=action.origin
            )

        # Rate cap check for sensitive/destructive
        if not self.rate_limiter.record_and_check():
            return SafetyVerdict(
                allow=False,
                needs_confirm=False,
                reason="Sensitive action rate limit exceeded (cooldown active)",
                risk=risk,
                origin=action.origin
            )

        # Destructive actions ALWAYS require user confirmation
        if risk == RiskTier.DESTRUCTIVE:
            return SafetyVerdict(
                allow=False,
                needs_confirm=True,
                reason=f"Destructive action '{action.action_type}' requires explicit approval",
                risk=risk,
                origin=action.origin
            )

        # Sensitive actions (e.g. WhatsApp send)
        if risk == RiskTier.SENSITIVE:
            # If originated from user speech AND parameters are grounded in transcript -> Allow
            if action.origin == ActionOrigin.USER and is_grounded(action, transcript):
                return SafetyVerdict(
                    allow=True,
                    needs_confirm=False,
                    reason="Explicit grounded user request",
                    risk=risk,
                    origin=action.origin
                )
            # If originated from SCREEN or ungrounded -> Require confirmation
            return SafetyVerdict(
                allow=False,
                needs_confirm=True,
                reason=f"Sensitive action (origin={action.origin.name}) requires approval",
                risk=risk,
                origin=action.origin
            )

        return SafetyVerdict(allow=True, needs_confirm=False, reason="Default allow", risk=risk, origin=action.origin)


# Singleton
_safety_gate: Optional[SafetyGate] = None

def get_safety_gate() -> SafetyGate:
    global _safety_gate
    if _safety_gate is None:
        _safety_gate = SafetyGate()
    return _safety_gate


_UNGATED_CONTROL_ACTIONS = frozenset({"stop", "cancel", "abort"})


def authorize_action(
    user_prompt: str,
    action: KernelAction,
    *,
    snapshot: Any = None,
    screen_summary: str = "",
    stall_count: int = 0,
    needs_second_opinion: bool = False,
    confirm_cb: Optional[Any] = None,
) -> tuple[bool, SafetyVerdict]:
    """Single shared safety + second-opinion gate for all action execution paths.

    Stop/cancel/abort actions are intentionally ungated.
    Returns (allowed, verdict). When confirm_cb is provided and approves a
    needs_confirm verdict, sets `action._user_approved = True`.
    """
    if action.action_type.lower() in _UNGATED_CONTROL_ACTIONS:
        return True, SafetyVerdict(
            allow=True,
            needs_confirm=False,
            reason="Stop/cancel control action is ungated",
            risk=RiskTier.SAFE,
            origin=action.origin,
        )

    from ice.kernel.router import (
        format_local_send_confirmation,
        get_router,
        is_message_or_file_send,
    )

    if is_message_or_file_send(action):
        local_reason = format_local_send_confirmation(action)
        verdict = SafetyVerdict(
            allow=False,
            needs_confirm=True,
            reason=local_reason,
            risk=RiskTier.DESTRUCTIVE,
            origin=action.origin,
        )
        if confirm_cb is None:
            return False, verdict
        try:
            approved = bool(confirm_cb(action.action_type, action.params or {}, local_reason))
        except Exception as exc:
            logger.error(f"[SafetyGate] Confirmation handler raised exception: {exc}")
            approved = False
        if approved:
            setattr(action, "_user_approved", True)
            return True, verdict
        return False, verdict

    verdict = get_safety_gate().evaluate(
        action,
        transcript=user_prompt,
        screen_text=screen_summary,
    )

    if verdict.allow:
        router = get_router()
        requires_review = bool(needs_second_opinion or getattr(action, "needs_second_opinion", False))
        if not requires_review:
            try:
                plan = router.plan_route(user_prompt, snapshot, stall_count=stall_count)
                requires_review = bool(plan.needs_second_opinion)
            except Exception as plan_err:
                logger.warning(f"[SafetyGate] Route planning failed: {plan_err}. Requiring confirmation.")
                verdict = SafetyVerdict(
                    allow=False,
                    needs_confirm=True,
                    reason="Safety route check failed; explicit confirmation required.",
                    risk=verdict.risk,
                    origin=verdict.origin,
                )
        if verdict.allow and requires_review:
            try:
                second_ok = bool(
                    router.get_second_opinion(
                        user_prompt, action, screen_summary=screen_summary
                    )
                )
            except Exception as sec_err:
                logger.warning(
                    f"[SafetyGate] Second opinion check failed: {sec_err}. Requiring user confirmation."
                )
                second_ok = False
            if not second_ok:
                verdict = SafetyVerdict(
                    allow=False,
                    needs_confirm=True,
                    reason="Second-opinion safety review did not approve this action.",
                    risk=verdict.risk,
                    origin=verdict.origin,
                )

    if verdict.allow:
        return True, verdict

    if not verdict.needs_confirm:
        return False, verdict

    if confirm_cb is None:
        return False, verdict

    try:
        approved = bool(confirm_cb(action.action_type, action.params or {}, verdict.reason))
    except Exception as exc:
        logger.error(f"[SafetyGate] Confirmation handler raised exception: {exc}")
        approved = False

    if approved:
        setattr(action, "_user_approved", True)
        return True, verdict
    return False, verdict
