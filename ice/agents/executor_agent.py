"""
ice/agents/executor_agent.py
────────────────────────────
Specialist Executor Agent.

Responsibilities:
  - Receives an ActionDecision from the Reasoning Agent
  - Runs Trap Detector BEFORE every action (Phase 9)
  - Routes the action to the correct tool via Tool Router (Phase 7)
  - Executes the action
  - Updates WorldState.last_action / last_action_success

This is the ONLY module that calls act.py and browser.py.
"""

from __future__ import annotations

from loguru import logger

import ice.act as act
from ice.agents.reasoning_agent import ActionDecision
from ice.world_model import WorldState

# Phase 10: Post-action settle + temporal tracking
try:
    from ice.settle import wait_after_action
    from ice.temporal_vision import get_temporal
    _PHASE10_EXEC = True
except ImportError:
    _PHASE10_EXEC = False


class ExecutorAgent:
    """
    Translates an ActionDecision into real OS events.
    Integrates Trap Detector (Phase 9) and Tool Router (Phase 7).
    """

    def execute(
        self,
        decision: ActionDecision,
        world_state: WorldState,
    ) -> bool:
        """
        Execute the action. Returns True on success, False on failure.

        Pipeline:
          1. Trap Detection (skip dangerous patterns)
          2. Tool Routing (best tool for the action)
          3. Execution
          4. WorldState update
        """
        action = decision.action
        params = decision.params

        if action == "mcp_call":
            return self._execute_mcp_call(decision, world_state)

        # ── Phase 8.5: Safety Gatekeeper ──────────────────────────────────────
        try:
            from ice.safety import action_risk_reason, check_action_safety
            
            step_hint = ""
            in_progress = [n for n in world_state.get_in_progress_tasks() if not n.is_background]
            if in_progress:
                step_hint = in_progress[0].action

            # Safety uses the current target and action intent. The full user
            # goal is kept for UIA routing, but must not make every search or
            # draft action risky just because the goal eventually says "send".
            context_parts = [
                world_state.active_window_title,
                step_hint,
                decision.thought,
            ]
            target_id = params.get("element_id")
            if target_id is not None:
                try:
                    el = world_state.get_element(int(target_id))
                except (TypeError, ValueError):
                    el = None
                if el:
                    if isinstance(el, dict):
                        context_parts.extend([el.get("label", ""), el.get("text", "")])
                    else:
                        context_parts.extend([
                            getattr(el, "label", ""),
                            getattr(el, "text", ""),
                        ])

            context_text = " | ".join(str(part) for part in context_parts if part)
            risk_reason = action_risk_reason(action, params, context_text)
            world_state.last_safety_approval_required = bool(risk_reason)
            world_state.last_safety_approval_granted = False

            allowed = check_action_safety(action, params, context_text)
            if risk_reason and allowed:
                world_state.last_safety_approval_granted = True
            if not allowed:
                logger.warning(f"[ExecutorAgent] 🛑 Action '{action}' blocked by safety gatekeeper.")
                world_state.safety_blocked_actions += 1
                world_state.last_action = {"action": action, "params": params}
                world_state.last_action_success = False
                return False
        except ImportError:
            pass  # safety module not yet present

        # ── Phase 9: Trap Detection ───────────────────────────────────────────
        # Import lazily to avoid circular imports
        try:
            from ice.trap_detector import TrapDetector
            trap = TrapDetector().scan(world_state, decision)
            if trap.detected:
                logger.warning(
                    f"[ExecutorAgent] ⚠ UI Trap detected before action "
                    f"'{action}': {trap.trap_type} — '{trap.element_text}'"
                )
                world_state.trap_detected = True
                world_state.trap_type = trap.trap_type
                return False
        except ImportError:
            pass  # trap_detector not yet present — skip silently

        world_state.trap_detected = False

        if action == "local_file_operation":
            try:
                from ice.app_skills.local_files import execute_operation

                result = execute_operation(params)
                world_state.last_tool_used = "local_files"
                world_state.last_action = {"action": action, "params": params}
                world_state.last_action_success = result.success
                world_state.last_service_result = result.result
                world_state.last_service_result["message"] = result.message
                world_state.last_speech = result.message
                if result.success:
                    logger.info("[ExecutorAgent] Local filesystem operation succeeded: %s", result.message)
                else:
                    logger.warning("[ExecutorAgent] Local filesystem operation failed: %s", result.message)
                return result.success
            except Exception as exc:
                logger.error("[ExecutorAgent] Local filesystem operation crashed: %s", exc)
                world_state.last_tool_used = "local_files"
                world_state.last_action = {"action": action, "params": params}
                world_state.last_action_success = False
                world_state.last_service_result = {"error": str(exc)}
                return False

        # ── Phase 7: Tool Router ──────────────────────────────────────────────
        try:
            from ice.tool_router import ToolRouter
            tool = ToolRouter().route(decision, world_state)
        except ImportError:
            tool = "pyautogui"  # Default if tool_router not yet built

        logger.debug(f"[ExecutorAgent] Routing '{action}' → tool={tool}")
        world_state.last_tool_used = tool

        # ── Execute ───────────────────────────────────────────────────────────
        success = None
        try:
            ui_hint = " | ".join(
                part for part in (
                    f"CURRENT STEP: {step_hint}" if step_hint else "",
                    f"DECISION: {decision.thought}" if decision.thought else "",
                    f"GOAL: {world_state.current_goal}" if world_state.current_goal else "",
                ) if part
            )
            if tool == "whatsapp" or action.startswith("whatsapp_"):
                # ── Strategy: V10 Architecture (Desktop Transport Fallback) ──────────
                desktop_success = False
                if action == "whatsapp_send_message":
                    params = decision.params or {}
                    contact = params.get("contact", "")
                    message = params.get("message", "")
                    if contact and message:
                        try:
                            from ice.skills.whatsapp.kernel import get_whatsapp_kernel
                            logger.info(f"[Executor] Executing WhatsApp V10 Kernel for '{contact}'...")
                            kernel = get_whatsapp_kernel()
                            result = kernel.execute_sync("SEND_TEXT", target=contact, message=message, source="agent")
                            desktop_success = result.success
                            if desktop_success:
                                logger.info(f"[Executor] ✓ WhatsApp V10 Kernel succeeded: {result.message}")
                            else:
                                logger.warning(f"[Executor] WhatsApp V10 Kernel failed: {result.error}")
                        except Exception as e:
                            logger.error(f"[Executor] WhatsApp V10 Kernel exception: {e}")
                elif action == "whatsapp_send_media":
                    params = decision.params or {}
                    contact = params.get("contact", "")
                    media_path = params.get("media_path", "")
                    caption = params.get("caption", "")
                    if contact and media_path:
                        try:
                            from ice.skills.whatsapp.kernel import get_whatsapp_kernel
                            logger.info(f"[Executor] Executing WhatsApp V10 Kernel (Media) for '{contact}'...")
                            kernel = get_whatsapp_kernel()
                            result = kernel.execute_sync("SEND_MEDIA", target=contact, media_path=media_path, caption=caption, source="agent")
                            desktop_success = result.success
                            if desktop_success:
                                logger.info(f"[Executor] ✓ WhatsApp V10 Kernel Media succeeded: {result.message}")
                            else:
                                logger.warning(f"[Executor] WhatsApp V10 Kernel Media failed: {result.error}")
                        except Exception as e:
                            logger.error(f"[Executor] WhatsApp V10 Kernel Media exception: {e}")
                elif action == "whatsapp_send_voice_note":
                    params = decision.params or {}
                    contact = params.get("contact", "")
                    audio_path = params.get("audio_path", "")
                    duration_s = float(params.get("duration_s", 5.0))
                    if contact:
                        try:
                            from ice.skills.whatsapp.kernel import get_whatsapp_kernel
                            logger.info(f"[Executor] Executing WhatsApp V10 Kernel (Voice Note) for '{contact}'...")
                            kernel = get_whatsapp_kernel()
                            result = kernel.execute_sync("SEND_VOICE_NOTE", target=contact, media_path=audio_path, duration_s=duration_s, source="agent")
                            desktop_success = result.success
                            if desktop_success:
                                logger.info(f"[Executor] ✓ WhatsApp V10 Kernel Voice Note succeeded: {result.message}")
                            else:
                                logger.warning(f"[Executor] WhatsApp V10 Kernel Voice Note failed: {result.error}")
                        except Exception as e:
                            logger.error(f"[Executor] WhatsApp V10 Kernel Voice Note exception: {e}")
                elif action == "whatsapp_open_chat":
                    params = decision.params or {}
                    contact = params.get("contact", "")
                    if contact:
                        try:
                            from ice.skills.whatsapp.kernel import get_whatsapp_kernel
                            logger.info(f"[Executor] Executing WhatsApp V10 Kernel (Open Chat) for '{contact}'...")
                            kernel = get_whatsapp_kernel()
                            result = kernel.execute_sync("OPEN_CHAT", target=contact, source="agent")
                            desktop_success = result.success
                        except Exception as e:
                            logger.error(f"[Executor] WhatsApp V10 Kernel Open Chat exception: {e}")
                elif action == "whatsapp_search_messages":
                    params = decision.params or {}
                    query = params.get("query", params.get("message", ""))
                    if query:
                        try:
                            from ice.skills.whatsapp.kernel import get_whatsapp_kernel
                            logger.info(f"[Executor] Executing WhatsApp V10 Kernel (Search) for '{query}'...")
                            kernel = get_whatsapp_kernel()
                            result = kernel.execute_sync("SEARCH_MESSAGES", target=query, message=query, source="agent")
                            desktop_success = result.success
                        except Exception as e:
                            logger.error(f"[Executor] WhatsApp V10 Kernel Search exception: {e}")

                world_state.last_tool_used = "whatsapp_v10_kernel"
                success = desktop_success


            elif tool == "uia":
                try:
                    from ice.uia import execute_uia_action
                    uia_result = execute_uia_action(decision.to_act_dict(), ui_hint)
                    if uia_result is not None:
                        world_state.last_tool_used = "uia"
                        success = uia_result
                    else:
                        # UIA not applicable — fall through to pyautogui
                        success = act.execute(decision.to_act_dict())
                except ImportError:
                    success = act.execute(decision.to_act_dict())
            elif tool == "playwright" or action in (
                "click_by_text", "click_by_selector", "click_by_role",
                "fill_by_label", "read_text", "goto_url",
            ):
                import ice.browser as browser
                success = browser.execute_browser_action(decision.to_act_dict())
            else:
                success = act.execute(decision.to_act_dict())
        except Exception as e:
            logger.error(f"[ExecutorAgent] Execution error for '{action}': {e}")
            success = False

        # ── Update WorldState ─────────────────────────────────────────────────
        world_state.last_action = {"action": action, "params": params}
        world_state.last_action_success = success
        # Store action name for temporal vision event tagging
        world_state._last_action_name = action

        # Phase 10: Post-action settle — wait for UI to react, then settle
        if _PHASE10_EXEC and action in {"click", "double_click", "type", "hotkey", "scroll"}:
            try:
                wait_after_action(action_name=action, timeout=4.0)
                temporal = get_temporal()
                if temporal.is_stuck():
                    logger.warning("[ExecutorAgent] Temporal: screen stuck after action — possible no-op")
                elif not temporal.did_screen_change_after_action():
                    logger.warning("[ExecutorAgent] Temporal: screen did NOT change after action")
            except Exception as _settle_exc:
                logger.debug(f"[ExecutorAgent] Post-action settle error (non-fatal): {_settle_exc}")

        # Phase 11: Sync verified experience to Obsidian Vault
        try:
            from ice.memory.obsidian_vault import get_vault_bridge
            get_vault_bridge().record_experience(
                task=str(getattr(world_state, "current_goal", "") or action),
                hypothesis=decision.thought or f"Execute {action}",
                outcome="success" if success else "failure",
                confidence=decision.confidence,
                app_name=str(getattr(world_state, "active_app", "")),
                notes=f"Action: {action} {params} | Tool: {tool}",
            )
        except Exception as _obs_exc:
            logger.debug(f"[ExecutorAgent] Obsidian sync error (non-fatal): {_obs_exc}")

        if success:
            logger.info(f"[ExecutorAgent] ✓ '{action}' succeeded (tool={tool})")
        else:
            logger.warning(f"[ExecutorAgent] ✗ '{action}' failed (tool={tool})")

        return success

    def _execute_mcp_call(self, decision: ActionDecision, world_state: WorldState) -> bool:
        """Execute a policy-checked service action without touching the desktop."""
        params = decision.params
        server = params.get("server")
        tool = params.get("tool")
        arguments = params.get("arguments", {})
        if not isinstance(server, str) or not isinstance(tool, str) or not isinstance(arguments, dict):
            logger.error("[ExecutorAgent] Invalid mcp_call shape")
            world_state.last_action_success = False
            return False

        try:
            from ice.mcp.runtime import get_mcp_runtime

            result = get_mcp_runtime().call(
                server,
                tool,
                arguments,
                task_id=world_state.current_goal,
            )
            success = not result.is_error
            world_state.last_tool_used = "mcp"
            world_state.last_action = {"action": "mcp_call", "params": params}
            world_state.last_action_success = success
            world_state.last_service_result = result.structured_content or {}
            if success:
                logger.info(f"[ExecutorAgent] MCP call succeeded: {server}.{tool}")
            else:
                err_msg = result.structured_content if result.structured_content else result.content
                logger.warning(f"[ExecutorAgent] MCP call returned an error: {server}.{tool} -> {err_msg}")
            return success
        except Exception as exc:
            logger.error(f"[ExecutorAgent] MCP call failed for {server}.{tool}: {exc}")
            world_state.last_tool_used = "mcp"
            world_state.last_action = {"action": "mcp_call", "params": params}
            world_state.last_action_success = False
            world_state.last_service_result = {}
            return False
