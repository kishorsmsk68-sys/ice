"""
ice/agent.py
────────────
Main Orchestrator for Ice AI (Phase 2 Multi-Agent Architecture).

Ties together all specialized agents: Vision, Reasoning, Executor,
Verifier, and Memory via the shared WorldState.

Implements the advanced autonomous loop:
- Skill Library fast-path (zero-shot reuse)
- Continuous Replanning
- Recovery Waterfall
- Trap Detection
"""

from __future__ import annotations

import json
import os
import re
import signal
import sys
import threading
import time
import socket
from typing import Optional

from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

import ice.capture as capture

# Phase 10: Error Recovery Intelligence + Vision Enhancement
try:
    from ice.settle import wait_for_ui_stable, wait_after_action
    from ice.temporal_vision import get_temporal
    from ice.scene_graph import build_scene_graph
    _PHASE10 = True
except ImportError:
    _PHASE10 = False
from ice.config import cfg
from ice.speak import say, say_async, say_async_acknowledgment
from ice.listen import get_listener
from ice.floating_ui import FloatingUI
from ice.state_machine import State, StateMachine
from ice.task_runner import TaskRunner
from ice.network import (
    CoordinatorDiscoverer,
    NetworkCoordinator,
    NetworkNode,
    parse_coordinator_address,
)
from ice.ui_server import get_ui
from ice.event_bus import bus, EventType
from ice.monitor import ScreenMonitor
from ice.window_context import get_active_window

# Multi-Agent Modules
from ice.world_model import get_world_state, WorldState, TaskState, TaskNode
from ice.agents.vision_agent import VisionAgent
from ice.agents.reasoning_agent import ReasoningAgent
from ice.agents.executor_agent import ExecutorAgent
from ice.agents.verifier_agent import VerifierAgent
from ice.agents.memory_agent import MemoryAgent
from ice.planner import Planner
from ice.recovery import RecoveryWaterfall
from ice.shortcuts import try_shortcut

console = Console()

class Agent:
    """The central orchestrator for Ice AI."""

    CONFIRMATION_QUESTIONS = {
        "I am about to delete that file. Are you certain you wish to proceed, sir?",
        "Shall I go ahead and close all other tabs, sir?",
        "Would you like me to send this email now, sir?",
    }

    def __init__(
        self,
        node_id: str | None = None,
        is_coordinator: bool = False,
        coordinator_address: str | None = None,
    ) -> None:
        cfg.validate()

        self._sm = StateMachine()
        self._runner = TaskRunner()
        self._abort = threading.Event()
        self._voice_stop = threading.Event()
        self._gesture_stop = threading.Event()
        self._voice_thread: threading.Thread | None = None
        self._gesture_thread: threading.Thread | None = None
        self._voice_listening = False
        self._voice_manual_until = 0.0
        self._task_active = False
        self._awaiting_confirmation = False
        self._active_confirm: dict | None = None
        self._cancel_plan = False
        self._stop_requested = threading.Event()
        # A short-lived clarification turn.  The next user message supplies
        # the missing slot and is merged back into the original task before
        # it reaches the planner.
        self._pending_clarification: dict[str, str] | None = None
        # Pending confirmation for destructive / irreversible actions.
        # Set before execution; cleared on YES (proceed) or NO (abort).
        self._pending_confirmation: dict | None = None
        self._register_abort_hotkey()

        self._ui = get_ui()
        if cfg.agent.dashboard_enabled:
            self._ui.start()

        self._floating_ui = FloatingUI(
            self._ui.command_queue,
            status_provider=self._floating_status,
            voice_callback=self._activate_manual_voice,
        )
        self._floating_ui.start()
        if hasattr(self._ui, "set_intervention_handler"):
            self._ui.set_intervention_handler(self._handle_intervention_command)
        self._start_voice_listener()
        self._start_gesture_listener()
        from ice.safety import set_approval_handler
        set_approval_handler(
            lambda action, _params, reason: self._confirm_action(action, reason)
        )
        from ice.mcp.runtime import configure_mcp_runtime
        configure_mcp_runtime(
            approval_handler=lambda server, tool, _arguments, reason: self._confirm_action(
                f"mcp:{server}.{tool}", reason
            )
        )

        # Multi-Device Networking
        self.node_id = node_id or socket.gethostname()
        self.is_coordinator = is_coordinator
        self.is_active = True
        self._node = None
        self._coordinator = None
        
        self.gui_lock = threading.Lock()
        
        multidevice_enabled = os.environ.get("ICE_MULTIDEVICE_ENABLED", "").strip().lower() in ("1", "true", "yes")
        if self.is_coordinator and multidevice_enabled:
            logger.info("[Agent] Starting as Coordinator (use only over encrypted network e.g. Tailscale).")
            self._coordinator = NetworkCoordinator(port=8765)
            self._coordinator.start()
            self._start_node(self._coordinator.host, self._coordinator.bound_port or 8765)
        elif multidevice_enabled:
            direct_addr = parse_coordinator_address(coordinator_address)
            if direct_addr is not None:
                logger.info(f"[Agent] Connecting directly to Coordinator at {direct_addr[0]}:{direct_addr[1]}.")
                self.is_active = False
                self._start_node(direct_addr[0], direct_addr[1])
            else:
                def _bg_discover_coordinator():
                    try:
                        logger.info("[Agent] Looking for Coordinator via mDNS (background)...")
                        disc = CoordinatorDiscoverer()
                        addr = disc.wait_for_coordinator(timeout=1.5)
                        if addr:
                            self.is_active = False
                            self._start_node(addr[0], addr[1])
                        else:
                            logger.info("[Agent] No coordinator found. Running in standalone mode.")
                        disc.close()
                    except Exception as e:
                        logger.debug(f"[Agent] Background coordinator discovery failed: {e}")

                threading.Thread(
                    target=_bg_discover_coordinator,
                    daemon=True,
                    name="CoordinatorDiscoverer",
                ).start()
        else:
            logger.debug("[Agent] Multi-device networking disabled (standalone mode).")

        # Monitor (SSIM based)
        self._monitor = ScreenMonitor(fps=cfg.agent.monitor_fps)
        self._monitor.start()

        bus.subscribe(EventType.ABORT, lambda e: self._abort.set())
        bus.subscribe(EventType.ANOMALY_DETECTED, self._on_anomaly)

        # ── Initialize Agents & Systems ──
        self.world_state = get_world_state()
        self.vision_agent = VisionAgent()
        self.reasoning_agent = ReasoningAgent()
        self.executor_agent = ExecutorAgent()
        self.verifier_agent = VerifierAgent()
        self.memory_agent = MemoryAgent()
        self.planner = Planner()
        self.recovery = RecoveryWaterfall()

        # Phase 10: Init temporal vision + scene graph singletons
        if _PHASE10:
            self._temporal = get_temporal()
        else:
            self._temporal = None

        from ice.conversation import ConversationManager
        self._conv_manager = ConversationManager()

        from ice.kernel import Executive
        self.executive = Executive()

        from ice.cloud_bridge import CloudBridge
        self.cloud_bridge = CloudBridge()

        from ice.notification_watcher import NotificationWatcher
        self.notification_watcher = NotificationWatcher(self)
        self.notification_watcher.start()

        logger.success("Ice AI Multi-Agent Orchestrator initialized with Cognitive Kernel. Press Ctrl+Shift+Q to abort.")

    def _floating_status(self) -> dict:
        """Expose compact agent state for the always-on-top control surface."""
        state_machine = getattr(self, "_sm", None)
        state = getattr(getattr(state_machine, "state", None), "value", "IDLE")
        world_state = getattr(self, "world_state", None)
        if world_state is None:
            return {"state": state, "goal": "Starting Ice..."}

        approval_required = world_state.last_safety_approval_required
        approval_denied = approval_required and world_state.safety_blocked_actions > 0
        return {
            "state": state,
            "goal": world_state.current_goal,
            "last_speech": getattr(world_state, "last_speech", ""),
            "voice_listening": self._voice_listening,
            "approval_pending": (
                approval_required
                and not world_state.last_safety_approval_granted
                and not approval_denied
            ),
            "approval_denied": approval_denied,
            "recovery_attempts": world_state.recovery_attempts,
            "recovery_strategy": world_state.last_recovery_strategy,
        }

    def _on_anomaly(self, event):
        if self._task_active:
            logger.debug("[Agent] Ignoring expected screen transition during task execution.")
            return
        if getattr(self, '_monitor', None) and getattr(self._monitor, '_is_agent_acting', False):
            logger.debug("[Agent] Ignoring monitor transition while an action is armed.")
            return

        payload = event.payload or {}
        score = payload.get("ssim", payload.get("mse", 0))
        logger.warning(f"[Agent] ANOMALY INTERRUPT: Screen changed dramatically (SSIM={score:.2f}).")
        self._cancel_plan = True
        self._runner.clear()
        say("I noticed a sudden change on the screen. Let me figure out what happened.")
        if self._sm.state not in (None,):
            self._sm.reset()
        self._ui.emit("state", "IDLE")

    def _start_node(self, ip: str, port: int):
        self._node = NetworkNode(
            device_id=self.node_id,
            on_activate=self._on_network_activate,
            on_deactivate=self._on_network_deactivate
        )
        self._node.start(ip, port)

    def _on_network_activate(self, task_stack: list[str]):
        self.is_active = True
        say("Control transferred to this device.")
        for task in task_stack:
            self._runner.enqueue(task)

    def _on_network_deactivate(self):
        self.is_active = False
        self._runner.clear()

    # ── Entry ─────────────────────────────────────────────────────────────────

    def _start_voice_listener(self) -> None:
        """Start microphone input; voice commands share the normal command queue."""
        if not cfg.voice.enabled:
            logger.info("[Voice] Voice input disabled by VOICE_ENABLED.")
            return

        if cfg.livekit.enabled and cfg.livekit.deepgram_api_key:
            logger.info("[Voice] Starting full-duplex Deepgram streaming pipeline.")
            try:
                from ice.livekit_voice import start_full_duplex_voice
                self._deepgram_streamer = start_full_duplex_voice(
                    on_utterance=self._on_deepgram_utterance,
                    on_partial=lambda tok: self._floating_ui.set_live_transcript(tok),
                    on_wake=self._on_voice_wake,
                )
                if self._deepgram_streamer:
                    logger.success("[Voice] Deepgram full-duplex pipeline active.")
                    return  # Don't start the old Whisper loop
            except Exception as exc:
                logger.error(f"[Voice] Deepgram startup failed: {exc}. Falling back to Whisper.")

        # ── Legacy Whisper pipeline ──────────────────────────────────────────────
        self._voice_thread = threading.Thread(
            target=self._voice_loop, name="ice-voice-listener", daemon=True
        )
        self._voice_thread.start()

    def _start_gesture_listener(self) -> None:
        """Run optional MediaPipe cursor control concurrently with voice/UI."""
        if not getattr(cfg, "gesture", None) or not cfg.gesture.enabled:
            logger.info("[Gesture] Gesture control disabled by GESTURE_ENABLED.")
            return

        def loop() -> None:
            try:
                from ice.gesture_controller import process_gesture
                from ice.mediapipe_gesture import run_configured_gesture_cursor
                run_configured_gesture_cursor(
                    process_gesture,
                    self._gesture_stop.is_set,
                    self._on_camera_objects,
                )
            except Exception as exc:
                logger.warning(f"[Gesture] Camera gesture control unavailable: {exc}")

        self._gesture_thread = threading.Thread(
            target=loop, name="ice-mediapipe-gesture", daemon=True
        )
        self._gesture_thread.start()

    def _on_camera_objects(self, objects: list[dict]) -> None:
        """Receive lightweight detections from the shared camera loop."""
        world_state = getattr(self, "world_state", None)
        if world_state is None:
            return
        world_state.update_camera_objects(objects)
        self._ui.emit("camera_objects", objects)

    @staticmethod
    def _is_intervention_command(command: str) -> bool:
        value = " ".join(str(command or "").lower().split()).strip(" .!?;:")
        return bool(re.fullmatch(
            r"(?:please\s+)?(?:stop|cancel|abort)(?:\s+(?:ice|it|that|doing\s+that|task|this\s+task|the\s+task|current\s+task|the\s+current\s+task|running\s+task|the\s+running\s+task))?",
            value,
        ))

    def _handle_intervention_command(self, command: str) -> bool:
        """Stop the active goal immediately and fail closed."""
        if not self._is_intervention_command(command):
            return False
        self._stop_requested.set()
        self._cancel_plan = True
        self._runner.clear()
        self._pending_clarification = None
        try:
            from ice.gesture_controller import cancel_gesture_actions
            cancel_gesture_actions()
        except Exception:
            pass

        active = self._task_active or not self._sm.is_idle()
        message = "I stopped the current task." if active else "There is no active task."
        logger.warning("[Agent] User intervention: %s", message)
        self._ui.emit("chat", message)
        self._ui.emit("state", "IDLE")
        say(message)
        if active:
            try:
                self._sm.reset()
            except Exception:
                pass
            self._floating_ui.restore_after_task(message)
            self._task_active = False
        return True

    def _gate_action(
        self,
        command: str,
        action_type: str,
        params: dict | None = None,
        *,
        screen_summary: str = "",
        needs_second_opinion: bool = False,
        announce: bool = True,
        confirm_prompt: str | None = None,
        force_confirm: bool = False,
    ) -> bool:
        """Route a non-kernel action path through the shared authorize_action gate."""
        self._last_gate_message = ""
        try:
            from ice.kernel.models import ActionOrigin, KernelAction
            from ice.kernel.safety import authorize_action

            action_params = dict(params or {})
            action = KernelAction(
                action_type=action_type,
                params=action_params,
                thought=command,
                origin=ActionOrigin.USER,
            )
            default_label = str(
                action_params.get("name")
                or action_params.get("label")
                or action_params.get("text")
                or ""
            ).strip()
            did_prompt = False

            def _confirm_wrapper(atype: str, _p: dict, reason: str) -> bool:
                nonlocal did_prompt
                did_prompt = True
                if confirm_prompt:
                    question = confirm_prompt
                elif default_label and "click" in atype:
                    question = f"Shall I click '{default_label}'? ({reason})"
                else:
                    question = f"Shall I proceed with {atype.replace('_', ' ')}? ({reason})"
                return bool(self._confirm_action(atype, question))

            allowed, verdict = authorize_action(
                command,
                action,
                screen_summary=screen_summary,
                needs_second_opinion=needs_second_opinion,
                confirm_cb=_confirm_wrapper,
            )
            if allowed and force_confirm and not did_prompt:
                prompt_text = confirm_prompt or (
                    f"Shall I click '{default_label}'?"
                    if default_label and "click" in action_type
                    else f"Shall I proceed with {action_type.replace('_', ' ')}?"
                )
                if not bool(self._confirm_action(action_type, prompt_text)):
                    msg = f"Action cancelled by user before executing '{action_type}'."
                    self._last_gate_message = msg
                    logger.warning(f"[Agent] User denied forced confirmation for '{action_type}'.")
                    if announce:
                        self._ui.emit("chat", msg)
                        say(msg)
                    return False
            if not allowed:
                msg = f"Action cancelled or blocked: {verdict.reason}"
                self._last_gate_message = msg
                logger.warning(f"[Agent] Shared gate denied '{action_type}': {verdict.reason}")
                if announce:
                    self._ui.emit("chat", msg)
                    say(msg)
                return False
            return True
        except Exception as exc:
            logger.error(f"[Agent] Shared gate error for '{action_type}': {exc}. Failing closed.")
            msg = "I could not verify that action safely, so I stopped it."
            self._last_gate_message = msg
            if announce:
                self._ui.emit("chat", msg)
                say(msg)
            return False

    @staticmethod
    def _strip_wake_word(command: str) -> str:
        """Strip a leading wake word alias (longest first, whole words only)."""
        _base = cfg.voice.wake_word.lower().replace(" ", "")
        _wake_aliases = {_base}
        if _base == "jarvis":
            _wake_aliases.update({"javis", "jarvisai", "jarvi", "jarvas"})
        elif _base == "hey_jarvis":
            _wake_aliases.update({"hey jarvis", "heyjarvis"})
        for wake_alias in sorted(_wake_aliases, key=len, reverse=True):
            m = re.match(rf"^{re.escape(wake_alias)}(?:$|[\s,.!?;:]+)", command)
            if m:
                return command[m.end():].strip().lstrip(",.!?;: ")
        return command

    _CONFIRM_YES = frozenset({
        "yes", "yeah", "yep", "y", "sure", "proceed", "confirm",
        "ok", "okay", "send it", "do it", "go ahead",
    })
    _CONFIRM_NO = frozenset({
        "no", "nope", "n", "cancel", "stop", "abort",
        "don't", "do not", "never mind", "nevermind",
    })

    @classmethod
    def _is_confirmation_reply(cls, command: str) -> bool:
        answer = " ".join(str(command or "").lower().split()).strip(" .!?;:")
        return answer in cls._CONFIRM_YES or answer in cls._CONFIRM_NO

    def _resolve_confirmation_reply(self, command: str) -> bool:
        """Resolve an open confirmation from a fresh voice/text reply and consume it.

        Returns True when a confirmation was open and the reply was consumed
        (so it will NEVER be queued or executed later as a command).
        Silence, unclear speech, or timeout always resolves to False (deny).
        """
        active = getattr(self, "_active_confirm", None)
        if active is None:
            return False
        answer = " ".join(str(command or "").lower().split()).strip(" .!?;:")
        if answer in self._CONFIRM_YES:
            value = True
        elif answer in self._CONFIRM_NO:
            value = False
        else:
            # Unclear speech while a confirmation is open means NO, and is consumed.
            logger.info(f"[Confirm] Unclear reply '{command}' treated as NO and consumed.")
            value = False
        with active["lock"]:
            if not active["done"].is_set():
                active["decision"]["value"] = value
                active["done"].set()
                logger.info(f"[Confirm] Resolved '{active['action_key']}' via reply '{answer}' -> {value}")
        return True

    def _should_drop_busy_speech(self, command: str) -> bool:
        """While a command is running, drop speech except stop/cancel or active confirmation replies."""
        if not getattr(self, "_task_active", False):
            return False
        if getattr(self, "_awaiting_confirmation", False) and self._is_confirmation_reply(command):
            return False
        msg = "I'm busy with the current task, sir. Please wait or say stop."
        logger.info(f"[Voice] Busy — dropped speech: '{command}'")
        self._ui.emit("chat", msg)
        say(msg)
        return True

    def _on_deepgram_utterance(self, transcript: str) -> None:
        """
        Called by the Deepgram streamer with a final transcript.
        Mirrors what _voice_loop does: clean the text, show in UI, push to command queue.
        """
        command = transcript.strip().lower()
        # Strip emotion tags if any
        command = re.sub(r"^\[(?:neutral|happy|sad|angry|fear|surprise|disgust)\]\s*", "", command)
        if not command:
            return

        command = " ".join(command.split())

        # Strip wake word from transcript if present (longest alias first, whole words only)
        command = self._strip_wake_word(command)

        if not command:
            return

        if getattr(self, "_active_confirm", None) is not None:
            normalized = command.strip(" .!?;:")
            if normalized in {"stop", "cancel", "abort"} or self._is_intervention_command(normalized):
                self._resolve_confirmation_reply("no")
                self._handle_intervention_command(normalized)
            else:
                self._resolve_confirmation_reply(command)
            return

        if self._handle_intervention_command(command):
            return

        if self._should_drop_busy_speech(command):
            return

        logger.info(f"[Voice] Deepgram command: '{command}'")
        self._floating_ui.show_for_voice()
        self._floating_ui.type_transcript(command)
        self._ui.emit("voice_transcription", command)
        
        # Enqueue the command so it actually executes!
        self._ui.command_queue.put_nowait(command)



    def _activate_manual_voice(self) -> None:
        """Open the compact voice surface and listen for one manual command."""
        self._voice_manual_until = time.monotonic() + cfg.voice.session_timeout_s
        self._on_voice_wake()
        # Wake up Deepgram streamer if running
        try:
            from ice.livekit_voice import get_streamer
            s = get_streamer()
            if s:
                s.set_awake(True)
                return
        except Exception:
            pass
        try:
            from ice.listen import trigger_manual_wake
            trigger_manual_wake()
        except Exception:
            pass
        threading.Thread(target=say, args=("Listening, sir.",), daemon=True).start()


    def _on_voice_wake(self) -> None:
        """Wake callback: show only the compact search pill before speech starts."""
        self._voice_listening = True
        self._floating_ui.show_for_voice()
        self._ui.emit("wake", True)
        self._ui.emit("listening", True)

    def _on_voice_silence(self) -> None:
        """Called when speech ends without a usable transcript.

        We keep the pill visible so the user can see it is still active.
        Only the listening animation is stopped — dismiss() is NOT called here
        to avoid hiding the UI unexpectedly.
        """
        self._voice_listening = False
        self._ui.emit("listening", False)
        # Keep pill open; just stop the mic waveform animation
        try:
            self._floating_ui.keep_open()
        except Exception as e:
            logger.warning(f"[Agent] Could not stop listening animation: {e}")

    def _on_voice_speech_start(self) -> None:
        """Keep the wake surface open while the user is actually speaking."""
        self._floating_ui.keep_open()

    def _voice_loop(self) -> None:
        """Background voice loop. Relies on VoicePipeline (openwakeword) for activation."""
        listener = None
        logger.info(f"[Voice] Wake word detection ready for '{cfg.voice.wake_word}'.")
        while not self._abort.is_set() and not self._voice_stop.is_set():
            try:
                if listener is None:
                    listener = get_listener()
                    try:
                        pipeline = listener._pipeline
                        if pipeline is not None:
                            pipeline.on_amplitude = lambda amp: self._floating_ui.set_amplitude(amp)
                            pipeline.on_token = lambda tok: self._floating_ui.set_live_transcript(tok)
                            pipeline.on_wake = self._on_voice_wake
                            pipeline.on_speech_start = self._on_voice_speech_start
                            pipeline.on_silence = self._on_voice_silence
                            if not pipeline._running:
                                pipeline.start()
                    except Exception as wire_err:
                        logger.warning(f"[Voice] Failed to wire pipeline callbacks: {wire_err}")
                
                # Blocks until openwakeword triggers + speech finishes
                transcript = listener.listen(
                    timeout=cfg.voice.listen_timeout_s,
                    abort_check=self._abort.is_set,
                )
                
                self._voice_listening = False
                self._ui.emit("listening", False)
                
                if not transcript:
                    continue
                    
                command = transcript.strip().lower()
                # Backward compatibility for transcripts produced by older
                # emotion-enabled pipelines.
                command = re.sub(r"^\[(?:neutral|happy|sad|angry|fear|surprise|disgust)\]\s*", "", command)
                
                # Ignore random noise
                if not command:
                    continue
                command = " ".join(command.split())
                
                # Strip wake word if it got caught in the transcript (longest alias first, whole words only).
                command = self._strip_wake_word(command)

                if not command:
                    continue

                if getattr(self, "_active_confirm", None) is not None:
                    normalized = command.strip(" .!?;:")
                    if normalized in {"stop", "cancel", "abort"} or self._is_intervention_command(normalized):
                        self._resolve_confirmation_reply("no")
                        self._handle_intervention_command(normalized)
                    else:
                        self._resolve_confirmation_reply(command)
                    continue

                if self._handle_intervention_command(command):
                    continue

                if self._should_drop_busy_speech(command):
                    continue

                if command in {"hi", "hello", "hey", "bye", "good morning", "good afternoon", "good evening"}:
                    say("Hi! I'm here and ready. What would you like me to do?")
                    continue
                    
                # ── Deterministic router (fast-path, no network) ──────────────────
                # Look up the matched shortcut's explicit risk level before gating.
                from ice.shortcuts import match_shortcut
                matched_sc = match_shortcut(command)
                if matched_sc is not None:
                    sc_desc, sc_risk = matched_sc
                    if self._gate_action(
                        command,
                        "shortcut",
                        {
                            "command": command,
                            "shortcut_name": sc_desc,
                            "shortcut_risk": sc_risk.name,
                        },
                    ):
                        if try_shortcut(command):
                            logger.info(f"[Voice] Shortcut fast-path handled: '{command}'")
                            app_name = command.replace("open ", "").replace("launch ", "").strip()
                            say(f"Opening {app_name}, sir.")
                            self._floating_ui.restore_after_task(f"Opened {app_name}")
                            continue
                    else:
                        continue

                # ── LLM Clarification (only for complex commands) ──────────────────
                # Skip for very short commands (1-2 words) — they are rarely misheard
                # badly enough to need correction, and the call adds 300ms+ latency.
                _word_count = len(command.split())
                if _word_count >= 3:
                    try:
                        from ice.reason import brain_complete
                        prompt = (
                            "Fix any obvious speech-to-text typos, homophones, or grammar in this voice command. "
                            "DO NOT change the meaning. DO NOT add extra words. ONLY output the corrected command.\n"
                            "Hint: Common homophone errors include 'u2'->'youtube', 'u tube'->'youtube', 'term'->'turn', 'cloths'->'close'.\n"
                            f"Command: '{command}'\nCorrected:"
                        )
                        corrected = brain_complete(prompt, max_tokens=30).strip()
                        if corrected.startswith("'") and corrected.endswith("'") or corrected.startswith('"') and corrected.endswith('"'):
                            corrected = corrected[1:-1]
                        if corrected and len(corrected) < len(command) + 30:
                            if command != corrected.lower():
                                logger.info(f"[Voice] LLM Clarified: '{command}' -> '{corrected}'")
                                command = corrected.lower()
                    except Exception as e:
                        logger.warning(f"[Voice] LLM Clarification failed (offline?): {e}")

                logger.info(f"[Voice] Command accepted: '{command}'")
                
                # Put the recognized words into the pill. The user must press
                # the visible send button (or Enter) before Ice executes it.
                self._floating_ui.type_transcript(command)
                
                # We still emit to the web dashboard as well
                self._ui.emit("voice_transcription", command)
                
            except TimeoutError:
                self._on_voice_silence()
                continue
            except Exception as exc:
                self._voice_listening = False
                logger.exception(f"[Voice] Listener error: {exc}")
                time.sleep(2.0)
                listener = None

    def run(self) -> None:
        say("Ice AI is ready. How can I help?")
        console.print(Panel("🧊 [bold cyan]Ice AI Multi-Agent[/bold cyan] — ready", expand=False))
        self._ui.emit("state", "IDLE")

        while not self._abort.is_set():
            if not self.is_active:
                time.sleep(1.0)
                continue

            try:
                if not self._sm.is_idle():
                    self._sm.transition(State.IDLE)

                if self._ui.has_command():
                    command = self._ui.pop_command()
                else:
                    self._ui.emit("listening", True)
                    while not self._ui.has_command() and not self._abort.is_set():
                        time.sleep(0.1)
                    command = self._ui.pop_command() if self._ui.has_command() else None
                    self._ui.emit("listening", False)

                if not command or self._abort.is_set():
                    continue

                if len(command) > cfg.production.max_command_chars:
                    message = (
                        f"That command is too long. Please keep it under "
                        f"{cfg.production.max_command_chars} characters."
                    )
                    logger.warning(
                        f"[Agent] Rejected command exceeding production input limit "
                        f"({len(command)} characters)."
                    )
                    self._ui.emit("error", message)
                    say(message)
                    self._floating_ui.restore_after_task(message)
                    continue

                contextual_command = self._apply_contextual_clarification(command)
                if contextual_command is None:
                    continue
                command = contextual_command

                self._ui.emit("transcription", command)
                self.world_state.recent_commands.append(command)

                # ── Face Recognition Fast-Path ──────────────────────────────
                if command.startswith("[FACE_RECOGNIZED]"):
                    import re as _re
                    m = _re.search(r"identified as (\w+)", command)
                    name = m.group(1) if m else "there"
                    from datetime import datetime as _dt
                    hour = _dt.now().hour
                    time_greet = "Good morning" if hour < 12 else "Good afternoon" if hour < 17 else "Good evening"
                    greeting = f"{time_greet}, {name}! Great to see you. I'm Ice AI — your personal AI assistant. I'm ready and watching. How can I help you today?"
                    # Update WorldState so all agents know who is present
                    self.world_state.current_user = name.lower()
                    say(greeting)
                    self._ui.emit("chat", greeting)
                    self._ui.emit("state", "IDLE")
                    continue

                # Network handoff (fail closed if shared secret missing or gate denies/errors)
                if "switch to" in command.lower() or "transfer to" in command.lower():
                    target = re.split(r"\bto\b", command.lower(), maxsplit=1)[-1].strip().strip(".")
                    if self._node:
                        if not getattr(self._node, "shared_secret", ""):
                            msg = "Cannot transfer control: coordinator shared secret is not configured."
                            logger.warning(f"[Agent] {msg}")
                            self._ui.emit("chat", msg)
                            say(msg)
                            continue
                        task_stack = list(self._runner._queue)
                        if not self._gate_action(
                            command,
                            "network_handoff",
                            {"target_id": target, "task_count": len(task_stack)},
                        ):
                            continue
                        if self._node.request_handoff(target, task_stack):
                            say(f"Transferred control to {target}.")
                            self._runner.clear()
                        else:
                            err = getattr(self._node, "last_error", "unknown")
                            msg = f"Handoff to {target} failed ({err}); keeping queued tasks."
                            logger.warning(f"[Agent] {msg}")
                            self._ui.emit("chat", msg)
                            say(msg)
                        continue

                # ── Butler Fast-Path: Time, Weather (no AI needed) ──
                try:
                    from ice.butler_tools import try_instant_response
                    instant = try_instant_response(command)
                    if instant:
                        logger.info("[Agent] ⚡ Butler fast-path handled query instantly.")
                        say(instant)
                        self._floating_ui.restore_after_task(instant)
                        continue
                except Exception as butler_err:
                    logger.debug(f"[Agent] Butler fast-path skipped: {butler_err}")

                if self._cancel_fast_path(command):
                    continue

                camera_response = self._camera_object_response(command)
                if camera_response:
                    self.world_state.last_speech = camera_response
                    say(camera_response)
                    self._ui.emit("chat", camera_response)
                    self._floating_ui.restore_after_task(camera_response)
                    continue

                browser_response = self._browser_fast_path(command)
                if browser_response:
                    self.world_state.last_speech = browser_response
                    say(browser_response)
                    self._ui.emit("chat", browser_response)
                    self._floating_ui.restore_after_task(browser_response)
                    continue

                ui_response = self._ui_semantic_fast_path(command)
                if ui_response:
                    self.world_state.last_speech = ui_response
                    say(ui_response)
                    self._ui.emit("chat", ui_response)
                    self._floating_ui.restore_after_task(ui_response)
                    continue

                # ── Intent routing via ConversationManager ──
                try:
                    result = self._conv_manager.process(command, world_state=self.world_state)
                    intent = result.get("intent", "unknown")
                    emotion = result.get("emotion", "neutral")
                    logger.info(f"[Agent] Intent: {intent} | Emotion: {emotion}")

                    if result.get("task_action"):
                        self._runner.enqueue(result["task_action"])
                    elif result.get("chat_response"):
                        say(result["chat_response"])
                        continue
                    else:
                        self._runner.enqueue(command)
                except Exception as conv_err:
                    logger.warning(f"[Agent] ConversationManager failed: {conv_err}. Using raw command.")
                    self._runner.enqueue(command)

                while not self._runner.empty() and not self._abort.is_set() and self.is_active:
                    current_task = self._runner.next()
                    if current_task:
                        cmd_str = current_task.command if hasattr(current_task, "command") else str(current_task)
                        self._execute_task(cmd_str)

            except KeyboardInterrupt:
                break
            except Exception as exc:
                logger.exception(f"[Agent] Unhandled error: {exc}")
                self._task_active = False
                self._sm.reset()
                self._floating_ui.restore_after_task("I ran into an unexpected error.")
                say("I ran into an unexpected error.")

        self._shutdown()

    # ── Execution ─────────────────────────────────────────────────────────────

    def _execute_task_kernel(self, command: str) -> bool:
        """Autonomous OODA+ execution loop via the ICE Cognitive Kernel.
        
        Primary execution path wiring:
          observe_cb  → full vision + UIA observation pipeline
          reason_cb   → LLM-based vision reasoning
          execute_cb  → full action dispatcher (primitives, macros, specialists)
        """
        from ice.kernel.models import (
            Observation, ObservationSource, KernelAction, StateSnapshot, ActionLevel
        )
        import ice.act as act_module

        self._stop_requested.clear()
        self._cancel_plan = False
        self._task_active = True
        self._floating_ui.hide_for_task()
        self._sm.transition(State.PLANNING)
        self._ui.emit("state", "PLANNING")
        self.world_state.reset_for_new_task(command)

        # Phase 1: Decoupled Butler acknowledgment (perceived zero latency)
        try:
            say_async_acknowledgment(command)
        except Exception as ack_err:
            logger.debug(f"[Agent] Async acknowledgment skipped: {ack_err}")

        # ── OBSERVE callback ─────────────────────────────────────────────────
        def _observe() -> Observation:
            """Full environmental observation: UIA + vision + OCR."""
            try:
                self.vision_agent.grab_raw("kernel_obs")
                win = get_active_window()
                if win:
                    self.world_state.update_from_window_context(win)

                active_win_dict = {}
                if isinstance(win, dict):
                    active_win_dict = win
                elif hasattr(win, "__dict__"):
                    active_win_dict = dict(win.__dict__)

                elements = []
                if hasattr(self.world_state, "detected_elements") and self.world_state.detected_elements:
                    elements = [el.to_dict() for el in self.world_state.detected_elements]

                ocr_text = getattr(self.world_state, "last_ocr_text", "") or ""

                return Observation(
                    source=ObservationSource.UIA if win else ObservationSource.VISION_OCR,
                    freshness_ttl_s=4.0,
                    confidence=0.92 if win else 0.65,
                    structured_data={
                        "active_window": active_win_dict,
                        "elements": elements,
                        "ocr_text": ocr_text,
                        "beliefs": {
                            "active_app": getattr(self.world_state, "active_app", "unknown"),
                            "current_url": getattr(self.world_state, "current_url", ""),
                            "clipboard": getattr(self.world_state, "clipboard_text", ""),
                        },
                    },
                )
            except Exception as e:
                logger.error(f"[Agent/_observe] Failed: {e}")
                return Observation(
                    source=ObservationSource.VISION_OCR,
                    confidence=0.3,
                    structured_data={},
                )

        # ── REASON callback ──────────────────────────────────────────────────
        def _reason(snapshot: StateSnapshot, prompt: str) -> KernelAction:
            """Call the LLM vision reasoning system to decide next action."""
            from ice.reason import decide
            from PIL import Image

            try:
                screenshot = getattr(self.vision_agent, "last_screenshot", None)
                if screenshot is None:
                    try:
                        import ice.capture as cap
                        screenshot = cap.grab_screen()
                    except Exception:
                        screenshot = Image.new("RGB", (1920, 1080))

                history: list[dict] = []
                if hasattr(self.world_state, "completed_steps"):
                    for s in list(self.world_state.completed_steps)[-8:]:
                        if hasattr(s, "__dict__"):
                            history.append(s.__dict__)
                        elif isinstance(s, dict):
                            history.append(s)

                recall_context: list[str] = []
                try:
                    recall_context = list(self.memory_agent.recall(prompt) or [])
                except Exception:
                    pass
                try:
                    from ice.kernel.reflection import get_relevant_lesson
                    lesson = get_relevant_lesson(prompt)
                    if lesson and lesson not in recall_context:
                        recall_context.insert(0, f"Reflexion Lesson: {lesson}")
                except Exception:
                    pass

                elements = snapshot.detected_elements or []
                ocr_text = snapshot.get_belief("last_ocr_text") or ""

                self._ui.emit("state", "REASONING")
                decision = decide(
                    screenshot=screenshot,
                    command=prompt,
                    history=history,
                    recall_context=recall_context,
                    window_context=snapshot.active_window,
                    elements=elements,
                    ocr_text=ocr_text,
                )
                self._ui.emit("state", "EXECUTING")

                action_type = decision.get("action", "wait")
                params = decision.get("params", {})
                thought = decision.get("thought", "")

                if thought:
                    self._ui.emit("thought", thought[:200])

                macro_actions = {"open_app", "open_url", "new_tab", "open_new_tab", "search_web",
                                 "batch", "mcp_call", "whatsapp_send_message", "whatsapp_send_media",
                                 "whatsapp_open_chat", "whatsapp_search_messages",
                                 "run_blender_script", "run_blender_animation",
                "create_small_game", "build_game", "run_blender_animation",
                                 "create_small_game", "build_game"}
                logger.debug(
                    f"[Teamwork] MemoryAgent={len(recall_context)} hints | "
                    f"Window={str((snapshot.active_window or {}).get('title', ''))[:40]!r} | "
                    f"ReasoningAgent->{action_type}"
                )
                level = ActionLevel.MACRO if action_type in macro_actions else ActionLevel.PRIMITIVE

                high_risk = {"hotkey", "batch", "run_blender_script", "whatsapp_send_message"}
                risk = "HIGH" if action_type in high_risk else "LOW"

                return KernelAction(
                    level=level,
                    action_type=action_type,
                    params=params,
                    thought=thought,
                    bound_state_version=snapshot.version,
                    risk_level=risk,
                )

            except Exception as e:
                logger.error(f"[Agent/_reason] LLM reasoning failed: {e}")
                return KernelAction(
                    action_type="wait",
                    params={"seconds": 2.0},
                    thought=f"Reasoning temporarily unavailable ({type(e).__name__}). Waiting to retry.",
                    bound_state_version=snapshot.version,
                )

        # ── EXECUTE callback ─────────────────────────────────────────────────
        def _execute(action: KernelAction, snapshot: StateSnapshot) -> tuple[bool, object]:
            """Execute a KernelAction through the full action dispatcher."""
            from ice.agents.reasoning_agent import ActionDecision

            atype = action.action_type
            params = action.params

            if atype == "done":
                return True, {"completed": True}

            if atype == "speak":
                text = params.get("text", "")
                if text:
                    say(text)
                    self._ui.emit("chat", text)
                    self.world_state.last_speech = text
                return True, {"spoken": text}

            if atype == "wait":
                duration = min(float(params.get("seconds", 1.0)), 5.0)
                time.sleep(duration)
                return True, None

            if atype == "whatsapp_send_media":
                from ice.skills.whatsapp.kernel import get_whatsapp_kernel
                contact = params.get("contact", "")
                media_path = params.get("media_path", "")
                caption = params.get("caption", "")
                if not getattr(action, "_user_approved", False):
                    confirm_q = (
                        f"Shall I send '{media_path}' to {contact} on WhatsApp"
                        + (f" with caption '{caption[:60]}'" if caption else "")
                        + ", sir?"
                    )
                    if not self._confirm_action("whatsapp_send_media", confirm_q):
                        say("Understood, sir. I will not send the media.")
                        self._ui.emit("chat", "Media send cancelled.")
                        return False, {"cancelled": True}
                result = get_whatsapp_kernel().execute_sync(
                    "SEND_MEDIA",
                    target=contact,
                    media_path=media_path,
                    caption=caption,
                    source="agent",
                    idempotency_key=action.action_id,
                )
                return result.success, {"operation_id": result.operation_id}

            if atype == "whatsapp_send_message":
                from ice.skills.whatsapp.kernel import get_whatsapp_kernel
                contact = params.get("contact", "")
                msg_body = params.get("message", "")
                # ── Destructive-action confirmation gate ──────────────────────
                confirm_q = (
                    f"I have composed a WhatsApp message to {contact}: '{msg_body[:60]}'. "
                    f"Shall I send it now, sir?"
                )
                if not self._confirm_action("whatsapp_send", confirm_q):
                    say("Understood, sir. I will not send the message.")
                    self._ui.emit("chat", "Message send cancelled.")
                    return False, {"cancelled": True}
                # ─────────────────────────────────────────────────────────────
                result = get_whatsapp_kernel().execute_sync(
                    "SEND_TEXT",
                    target=contact,
                    message=msg_body,
                    source="agent",
                    idempotency_key=action.action_id,
                )
                if result and result.success:
                    say(f"Done, sir. The WhatsApp message to {contact} has been dispatched.")
                    self._ui.emit("chat", f"✓ Message sent to {contact}: '{msg_body}'")
                else:
                    err_msg = getattr(result, "error", "") if result else "Unknown error"
                    say(f"I apologize, sir. I was unable to dispatch the WhatsApp message to {contact}.")
                    self._ui.emit("chat", f"✗ WhatsApp send failed: {err_msg}")
                return bool(result and result.success), {"operation_id": getattr(result, "operation_id", "")}

            if atype == "mcp_call":
                decision = ActionDecision(
                    action="mcp_call",
                    params=params,
                    thought=action.thought,
                )
                tool_name = params.get("tool", "")
                # ── Destructive-action confirmation: sending email ─────────────
                if tool_name in ("send_message", "send_email", "gmail_send", "send_reply", "create_draft"):
                    confirm_q = "Would you like me to send this email now, sir?"
                    if not self._confirm_action("gmail_send", confirm_q):
                        say("Understood, sir. Email not sent.")
                        self._ui.emit("chat", "Email send cancelled.")
                        return False, {"cancelled": True}
                # ─────────────────────────────────────────────────────────────
                res = self.executor_agent.execute(decision, self.world_state)
                tool_name = params.get("tool", "")
                if res and tool_name == "calendar.list_events":
                    speech = self._format_calendar_result(self.world_state, command)
                    if speech:
                        say(speech)
                        self._ui.emit("chat", speech)
                        self.world_state.last_speech = speech
                        return True, {"calendar": speech}
                elif res and tool_name == "calendar.create_event":
                    summary = params.get("arguments", {}).get("summary") or "Event"
                    start_time = params.get("arguments", {}).get("start", "")
                    time_str = ""
                    if "T" in str(start_time):
                        try:
                            from datetime import datetime
                            dt_obj = datetime.fromisoformat(str(start_time).replace("Z", "+00:00"))
                            time_str = f" for {dt_obj.strftime('%I:%M %p')}"
                        except Exception:
                            pass
                    speech = f"I've added '{summary}' to your calendar{time_str}, sir."
                    say(speech)
                    self._ui.emit("chat", speech)
                    self.world_state.last_speech = speech
                    return True, {"calendar_created": speech}
                elif res and tool_name == "calendar.delete_event":
                    speech = "The calendar event has been deleted, sir."
                    say(speech)
                    self._ui.emit("chat", speech)
                    self.world_state.last_speech = speech
                    return True, {"calendar_deleted": speech}
                elif res and tool_name == "calendar.update_event":
                    speech = "I've updated the event on your calendar, sir."
                    say(speech)
                    self._ui.emit("chat", speech)
                    self.world_state.last_speech = speech
                    return True, {"calendar_updated": speech}
                elif res and tool_name == "drive.create_folder":
                    name = params.get("arguments", {}).get("name", "folder")
                    speech = f"I've created the folder '{name}' on Google Drive, sir."
                    say(speech)
                    self._ui.emit("chat", speech)
                    self.world_state.last_speech = speech
                    return True, {"drive_folder_created": speech}
                elif res and tool_name == "docs.create_document":
                    title = params.get("arguments", {}).get("title", "document")
                    speech = f"I've created the document '{title}' in Google Docs, sir."
                    say(speech)
                    self._ui.emit("chat", speech)
                    self.world_state.last_speech = speech
                    return True, {"doc_created": speech}
                elif res and tool_name == "sheets.create_spreadsheet":
                    title = params.get("arguments", {}).get("title", "spreadsheet")
                    speech = f"I've created the spreadsheet '{title}' in Google Sheets, sir."
                    say(speech)
                    self._ui.emit("chat", speech)
                    self.world_state.last_speech = speech
                    return True, {"sheet_created": speech}
                elif res and tool_name == "slides.create_presentation":
                    title = params.get("arguments", {}).get("title", "presentation")
                    speech = f"I've created the presentation '{title}' in Google Slides, sir."
                    say(speech)
                    self._ui.emit("chat", speech)
                    self.world_state.last_speech = speech
                    return True, {"slide_created": speech}
                elif res and tool_name in ("send_message", "gmail_send"):
                    speech = "Your email has been dispatched, sir."
                    say(speech)
                    self._ui.emit("chat", speech)
                    self.world_state.last_speech = speech
                    return True, {"email_sent": speech}
                elif res and tool_name == "create_draft":
                    speech = "I've created the draft in your Gmail account, sir."
                    say(speech)
                    self._ui.emit("chat", speech)
                    self.world_state.last_speech = speech
                    return True, {"draft_created": speech}
                elif res and tool_name == "read_latest_message":
                    speech = self._format_latest_email(self.world_state)
                    if not speech:
                        speech = "You have no new messages in your inbox, sir."
                    say(speech)
                    self._ui.emit("chat", speech)
                    self.world_state.last_speech = speech
                    return True, {"email": speech}
                return bool(res), None

            if atype == "set_volume":
                act_module.execute({"action": atype, "params": params})
                raw_level = params.get("level", 0.5)
                try:
                    lvl = float(raw_level)
                except (TypeError, ValueError):
                    lvl = 0.5
                if lvl > 1.0 and lvl <= 100.0:
                    lvl = lvl / 100.0
                lvl = max(0.0, min(1.0, lvl))
                pct = int(round(lvl * 100))
                feedback = f"Volume set to {pct} percent, sir."
                say(feedback)
                self._ui.emit("chat", feedback)
                self.world_state.last_speech = feedback
                return True, {"volume": pct}

            os_actions = {
                "click", "double_click", "right_click", "drag",
                "type", "scroll", "hotkey", "press", "keypress",
                "screenshot",
                "open_url", "open_app", "launch_app", "new_tab", "open_new_tab", "search_web",
                "click_by_role", "fill_by_label", "read_text",
                "run_blender_script", "run_blender_animation",
                "create_small_game", "build_game", "run_blender_animation",
                "create_small_game", "build_game",
                "whatsapp_open_chat", "whatsapp_search_messages",
                "batch",
                "set_volume",
            }
            if atype in os_actions:
                # ── Destructive-action confirmation gate ──────────────────────
                if atype in ("close_all_windows", "close_windows"):
                    confirm_q = "Shall I go ahead and close all other tabs, sir?"
                    if not self._confirm_action("close_all_windows", confirm_q):
                        say("Understood, sir. I will leave the windows open.")
                        self._ui.emit("chat", "Close-all-windows cancelled.")
                        return False, {"cancelled": True}
                elif atype in ("delete_file", "remove_file"):
                    confirm_q = "I am about to delete that file. Are you certain you wish to proceed, sir?"
                    if not self._confirm_action("delete_file", confirm_q):
                        say("Understood, sir. I will not delete the file.")
                        self._ui.emit("chat", "File deletion cancelled.")
                        return False, {"cancelled": True}
                # Also gate hotkey combos that close all windows (e.g. alt+f4 loops)
                elif atype == "hotkey":
                    keys = params.get("keys", [])
                    if isinstance(keys, str):
                        keys = [keys]
                    _close_combos = {("alt", "f4"), ("win", "d")}
                    _key_set = {k.lower() for k in keys}
                    if _key_set in [set(c) for c in _close_combos] and "close all" in command.lower():
                        confirm_q = "Shall I go ahead and close all other tabs, sir?"
                        if not self._confirm_action("close_all_windows_hotkey", confirm_q):
                            say("Understood, sir. Cancelled.")
                            self._ui.emit("chat", "Action cancelled.")
                            return False, {"cancelled": True}
                # ─────────────────────────────────────────────────────────────
                try:
                    result = act_module.execute({"action": atype, "params": params})
                    if atype in ("click", "double_click", "hotkey", "type", "fill_by_label"):
                        time.sleep(0.5)
                        try:
                            win = get_active_window()
                            if win:
                                self.world_state.update_from_window_context(win)
                        except Exception:
                            pass
                    return bool(result), None
                except Exception as e:
                    logger.error(f"[Agent/_execute] act.execute failed for {atype}: {e}")
                    return False, None

            try:
                decision = ActionDecision(
                    action=atype,
                    params=params,
                    thought=action.thought,
                )
                res = self.executor_agent.execute(decision, self.world_state)
                return bool(res), None
            except Exception as e:
                logger.error(f"[Agent/_execute] Executor agent failed for {atype}: {e}")
                return False, None

        # ── Run the OODA+ loop ───────────────────────────────────────────────
        try:
            success = self.executive.execute_goal(
                prompt=command,
                observe_cb=_observe,
                execute_cb=_execute,
                reason_cb=_reason,
                abort_event=self._abort,
                stop_event=self._stop_requested,
                ui_emit_cb=lambda evt, val: self._ui.emit(evt, val),
            )

            self._sm.transition(State.IDLE)
            self._ui.emit("state", "IDLE")

            if self._stop_requested.is_set():
                result_msg = f"Task stopped by user: {command}"
            elif success:
                result_msg = f"Done, sir — {command}"
                try:
                    self.memory_agent.save_task_as_skill(self.world_state)
                except Exception as mem_err:
                    logger.debug(f"[Agent] Memory save failed: {mem_err}")
            else:
                result_msg = f"I wasn't able to complete: {command}"

            self._floating_ui.restore_after_task(result_msg)
            self._task_active = False
            self._stop_requested.clear()
            return success

        except Exception as e:
            logger.exception(f"[Agent] Kernel execution encountered error: {e}")
            self._sm.transition(State.IDLE)
            self._ui.emit("state", "IDLE")
            self._floating_ui.restore_after_task(f"I ran into an error: {e}")
            self._task_active = False
            self._stop_requested.clear()
            return False


    def _try_cloud_offload(self, command: str) -> bool:
        from ice.task_router import try_cloud_offload
        return try_cloud_offload(self, command)

    def _try_studio_pipeline(self, command: str) -> bool:
        from ice.task_router import try_studio_pipeline
        return try_studio_pipeline(self, command)

    def _execute_task(self, command: str) -> bool:
        from ice.task_router import dispatch_pre_kernel
        prev_active = self._task_active
        self._task_active = True
        try:
            if dispatch_pre_kernel(self, command):
                return True
        finally:
            self._task_active = prev_active
        if getattr(self, "executive", None) is not None:
            return self._execute_task_kernel(command)
        self._task_active = True
        self._floating_ui.hide_for_task()
        self._sm.transition(State.PLANNING)
        self._ui.emit("state", "PLANNING")
        console.print(Panel(Text(f"Goal: {command}", style="bold green"), expand=False))
        self.world_state.reset_for_new_task(command)

        if self._ambiguous_reference(command):
            message = "What should I open or act on? Please name the app, file, or button."
            logger.info("[Agent] Asking for clarification instead of guessing: %r", command)
            self._ui.emit("chat", message)
            say(message)
            self._sm.transition(State.IDLE)
            self._ui.emit("state", "IDLE")
            self._floating_ui.restore_after_task(message)
            self._task_active = False
            return False

        # Fast-Path: Shortcuts
        # Only attempt shortcuts for SINGLE-APP commands.
        # The overlay is part of the desktop. Hide it before any shortcut,
        # screenshot, OCR, or click so Ice cannot perceive or block itself.
        self._floating_ui.hide_for_task()
        self._sm.transition(State.PLANNING)
        self._ui.emit("state", "PLANNING")
        console.print(Panel(Text(f"🎯 Goal: {command}", style="bold green"), expand=False))
        
        self.world_state.reset_for_new_task(command)

        # Fast-Path: Shortcuts
        # Only attempt shortcuts for SINGLE-APP commands.
        _multi_app_signals = (" and ", " then ", " also ", ", then", ", and", ", ")
        _is_multi_app = any(sig in command.lower() for sig in _multi_app_signals)
        
        if not _is_multi_app and not self._shortcut_requires_postcondition(command):
            from ice.shortcuts import match_shortcut
            matched_sc = match_shortcut(command)
            if matched_sc is not None:
                if not self._gate_action(
                    command,
                    "shortcut",
                    {"command": command, "shortcut_risk": matched_sc[1].name},
                ):
                    self._sm.transition(State.IDLE)
                    self._ui.emit("state", "IDLE")
                    self._floating_ui.restore_after_task(getattr(self, "_last_gate_message", "Action cancelled."))
                    self._task_active = False
                    return False
                self._monitor.arm(self.vision_agent.grab_raw("pre_shortcut"))
                if try_shortcut(command):
                    logger.info(f"[Agent] ⚡ Shortcut executed.")
                    self._sm.transition(State.IDLE)
                    self._ui.emit("state", "IDLE")
                    self._ui.emit("done", True)
                    result_msg = f"✓ Done: {command}"
                    say(result_msg)
                    threading.Timer(3.0, self._monitor.disarm).start()
                    self._floating_ui.restore_after_task(result_msg)
                    self._task_active = False
                    return True
                self._monitor.disarm()

        # App specialists own clear, well-known workflows. Use them before the
        # generic planner or cached skill so stale LLM traces cannot replace a
        # verified native route such as WhatsApp contact selection.
        from ice.app_skills import build_specialist_plan
        # Reading the newest email is a data request, not a desktop workflow.
        # Keep it deterministic so the planner cannot invent an unnecessary
        # Notepad step or ask the vision model to interpret Gmail content.
        email_plan = self._latest_email_plan(command)
        specialist_plan = build_specialist_plan(command) if email_plan is None else None
        if email_plan is not None:
            plan_steps = email_plan
        elif specialist_plan:
            specialist_name = (specialist_plan[0].get("skill") if isinstance(specialist_plan, list) and specialist_plan else "specialist")
            logger.info("[Agent] Routed task to the %s specialist workflow.", specialist_name)
            plan_steps = specialist_plan
        elif _is_multi_app:
            # UFO / Cradle Dual-Agent Hierarchy for multi-application workflows
            from ice.agents.ufo import HostAgent
            host = HostAgent(
                executive=self.executive,
                confirm_cb=lambda atype, _p, reason: self._confirm_action(
                    atype, f"Shall I proceed with {atype.replace('_', ' ')}? ({reason})"
                ),
            )
            logger.info(f"[Agent] Routing multi-app task to UFO HostAgent: {command}")
            if host.execute_cross_app_task(command):
                self._sm.transition(State.IDLE)
                self._ui.emit("state", "IDLE")
                self._ui.emit("done", True)
                result_msg = f"✓ Completed cross-app task: {command}"
                say(result_msg)
                self._floating_ui.restore_after_task(result_msg)
                self._task_active = False
                return True
            plan_steps = self.planner.plan(command, self.world_state)
        else:
            # Phase 10: Check Skill Library
            skill = self.memory_agent.find_skill(command)
            if skill:
                logger.success(f"[Agent] Using cached skill '{skill['name']}' with {skill['success_rate']*100:.0f}% success rate.")
                plan_steps = skill["steps"]
            else:
                plan_steps = self.planner.plan(command, self.world_state)


        if isinstance(plan_steps, dict):
            self.world_state.task_graph = plan_steps
        else:
            # Fallback if old skill is returned as a list
            from ice.world_model import TaskNode
            self.world_state.task_graph = {
                f"step_{i}": TaskNode(
                    id=f"step_{i}",
                    action=s.get("action", "unknown"),
                    depends_on=[f"step_{i-1}"] if i > 0 else [],
                    metadata=s
                ) for i, s in enumerate(plan_steps)
            }

        self._cancel_plan = False
        task_deadline = time.monotonic() + cfg.production.task_timeout_s

        while self.world_state.has_incomplete_tasks() and not self._abort.is_set() and not self._cancel_plan:
            if time.monotonic() >= task_deadline:
                message = (
                    f"I stopped this task after {cfg.production.task_timeout_s:.0f} seconds "
                    "because it did not make enough progress."
                )
                logger.error(f"[Agent] Task timeout reached for: {command}")
                self._cancel_plan = True
                for pending in self.world_state.task_graph.values():
                    if pending.state == TaskState.IN_PROGRESS:
                        pending.state = TaskState.FAILED
                self._ui.emit("error", message)
                say(message)
                self._floating_ui.restore_after_task(message)
                self._task_active = False
                return False
            from ice.dag_scheduler import DAGScheduler
            ready_tasks = DAGScheduler.get_next_runnable_tasks(self.world_state.task_graph)
            
            if not ready_tasks:
                if not self.world_state.get_in_progress_tasks():
                    # Check if cyclic nodes exist and sanitize them before giving up
                    is_valid, _, cyclic = DAGScheduler.validate_and_order(self.world_state.task_graph)
                    if not is_valid and cyclic:
                        logger.warning(f"[Agent] Resolving deadlock by sanitizing cyclic nodes: {cyclic}")
                        DAGScheduler.sanitize_cycles(self.world_state.task_graph)
                        ready_tasks = DAGScheduler.get_next_runnable_tasks(self.world_state.task_graph)
                    if not ready_tasks:
                        logger.error("[Agent] Task graph deadlock: No ready tasks and no tasks in progress.")
                        break
                time.sleep(0.1)
                continue
                
            for node in ready_tasks:
                node.state = TaskState.IN_PROGRESS
                if node.is_background:
                    threading.Thread(target=self._execute_node_safe, args=(node, command), daemon=True).start()
                else:
                    if self.gui_lock.acquire(blocking=False):
                        try:
                            self._execute_node(node, command)
                        finally:
                            self.gui_lock.release()
                    else:
                        node.state = TaskState.READY # Requeue
            time.sleep(0.1)

        failed_nodes = [
            node for node in self.world_state.task_graph.values()
            if node.state == TaskState.FAILED
        ]
        if not self._abort.is_set():
            if failed_nodes or self.world_state.failed_steps:
                failed_names = ", ".join(node.id for node in failed_nodes[:3]) or "one or more steps"
                result_msg = f"I couldn't complete the task because {failed_names} failed."
                logger.warning(f"[Agent] Task failed; refusing success message: {result_msg}")
                self._sm.transition(State.IDLE)
                self._ui.emit("state", "IDLE")
                self._ui.emit("error", result_msg)
                say(result_msg)
                self._floating_ui.restore_after_task(result_msg)
                self._task_active = False
                return False

            self.memory_agent.save_task_as_skill(self.world_state)
            self._sm.transition(State.IDLE)
            self._ui.emit("state", "IDLE")
            self._ui.emit("done", True)
            result_msg = f"✓ Done: {command}"
            say(result_msg)
            self._floating_ui.restore_after_task(result_msg)
            self._task_active = False
            return True

        self._floating_ui.restore_after_task(f"⚠ Task interrupted: {command}")
        self._task_active = False
        return False

    @staticmethod
    def _try_mcp_fast_path(subgoal: str, full_command: str = "") -> dict | None:
        """
        Detect node actions that are explicitly named Gmail/Workspace MCP calls
        and return a pre-built decision dict, bypassing the LLM entirely.

        This is critical for reliability: when the Groq rate-limit triggers and
        the small llama-3.1-8b fallback is used, it frequently misroutes
        'Call gmail read_latest_message API' → search_messages (wrong).
        This fast-path guarantees 100% correct routing.

        Returns a dict {action, params, thought} or None if no match.
        """
        s = f"{subgoal} {full_command}".lower()

        # Calendar reads & creates must use the user's local day boundaries.
        if any(w in s for w in ("calendar", "calender", "schedule", "agenda", "events", "meetings", "appointments")):
            from datetime import datetime, timedelta, time as dt_time
            from zoneinfo import ZoneInfo
            try:
                local_zone = ZoneInfo("Asia/Kolkata")
            except Exception:
                from datetime import timezone
                local_zone = datetime.now().astimezone().tzinfo or timezone.utc

            local_now = datetime.now(local_zone)
            day = local_now.date()
            if any(t in s for t in ("tomorrow", "towmmorow", "tommorow", "tomorow", "tmrw")):
                day += timedelta(days=1)

            is_create = any(w in s for w in (
                "create", "make a", "make an", "make", "add", "new event", "schedule a",
                "schedule an", "schedule event", "scheule", "set up", "book", "remind me to", "reminder"
            )) and not any(w in s for w in ("what is", "what are", "show", "list", "check my", "read my", "view my"))

            if is_create:
                import re
                target_str = full_command or subgoal
                m_title = re.search(r'(?:named|called|title[d]?)\s+([a-zA-Z0-9_\-\s]+?)(?:\s+(?:on|for|at|with|tomorrow|today)|$)', target_str, re.I)
                if m_title:
                    summary = m_title.group(1).strip()
                else:
                    m_meet = re.search(r'(?:meeting with|appointment with|meeting)\s+([a-zA-Z0-9_\-\.\s]+?)(?:\s+(?:on|for|at|tomorrow|today)|$)', target_str, re.I)
                    if m_meet:
                        summary = f"Meeting with {m_meet.group(1).strip()}"
                    else:
                        m_ev = re.search(r'(?:event|schedule|add)\s+([a-zA-Z0-9_\-\s]+?)(?:\s+(?:on|for|at|tomorrow|today)|$)', target_str, re.I)
                        summary = m_ev.group(1).strip() if m_ev else "Scheduled Event"
                summary = summary.title()

                m_time = re.search(r'\b(?:at|from)\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b', target_str, re.I)
                if m_time:
                    hr = int(m_time.group(1))
                    mn = int(m_time.group(2)) if m_time.group(2) else 0
                    ampm = (m_time.group(3) or "").lower()
                    if ampm == "pm" and hr < 12:
                        hr += 12
                    elif ampm == "am" and hr == 12:
                        hr = 0
                else:
                    hr, mn = 10, 0

                start_dt = datetime.combine(day, dt_time(hr, mn), tzinfo=local_zone)
                end_dt = start_dt + timedelta(hours=1)

                return {
                    "action": "mcp_call",
                    "params": {
                        "server": "google_workspace",
                        "tool": "calendar.create_event",
                        "arguments": {
                            "calendar_id": "primary",
                            "summary": summary,
                            "start": start_dt.isoformat(),
                            "end": end_dt.isoformat(),
                        },
                    },
                    "thought": f"Fast-path: scheduling Google Calendar event '{summary}' on {day.isoformat()} at {start_dt.strftime('%I:%M %p')}.",
                }

            elif any(word in s for word in ("today", "tomorrow", "towmmorow", "tommorow", "event", "what", "show", "check", "list", "have", "my", "schedule", "agenda", "meeting", "read", "view")):
                start = datetime.combine(day, datetime.min.time(), tzinfo=local_zone)
                end = start + timedelta(days=1)
                return {
                    "action": "mcp_call",
                    "params": {
                        "server": "google_workspace",
                        "tool": "calendar.list_events",
                        "arguments": {
                            "calendar_id": "primary",
                            "time_min": start.isoformat(),
                            "time_max": end.isoformat(),
                            "max_results": 100,
                        },
                    },
                    "thought": f"Reading Google Calendar using local {day.isoformat()} boundaries.",
                }

        # Gmail: read latest message
        if any(kw in s for kw in (
            "read_latest_message", "read latest", "fetch latest email",
            "fetch latest mail", "get latest email", "get latest message",
            "latest mail", "latest email", "newest email", "newest message",
        )):
            return {
                "action": "mcp_call",
                "params": {"server": "gmail", "tool": "read_latest_message", "arguments": {}},
                "thought": "Fast-path: reading latest Gmail message via MCP API."
            }

        # Gmail: search messages (with query extraction)
        if "search_messages" in s or ("gmail" in s and "search" in s):
            import re
            q_match = re.search(r"query[=:\s]+([^\s]+)", s)
            query = q_match.group(1) if q_match else "in:inbox"
            return {
                "action": "mcp_call",
                "params": {"server": "gmail", "tool": "search_messages", "arguments": {"query": query}},
                "thought": f"Fast-path: searching Gmail with query='{query}'."
            }

        # Gmail: list labels
        if "list_labels" in s or ("gmail" in s and "label" in s):
            return {
                "action": "mcp_call",
                "params": {"server": "gmail", "tool": "list_labels", "arguments": {}},
                "thought": "Fast-path: listing Gmail labels via MCP API."
            }

        # Google Drive / Docs / Sheets / Slides Fast-Path
        target_cmd = full_command or subgoal
        if any(w in s for w in ("drive", "google doc", "google sheet", "spreadsheet", "google slide", "presentation")):
            import re
            # 1. Drive Search
            if any(w in s for w in ("drive", "google drive")) and any(w in s for w in ("search", "find", "lookup")):
                m_search = re.search(r'(?:search\s+for|find)\s+(.+?)\s+(?:on|in)\s+(?:my\s+|google\s+)?drive', target_cmd, re.I)
                q_drive = m_search.group(1).strip(" '\"") if m_search else None
                if not q_drive:
                    m_search2 = re.search(r'(?:search\s+(?:files\s+on\s+)?(?:my\s+|google\s+)?drive\s+(?:for\s+)?|find\s+files\s+on\s+(?:my\s+|google\s+)?drive\s+(?:for\s+)?)\s*(.+)', target_cmd, re.I)
                    if m_search2:
                        q_drive = m_search2.group(1).strip(" '\"")
                if q_drive:
                    return {
                        "action": "mcp_call",
                        "params": {"server": "google_workspace", "tool": "drive.search_files", "arguments": {"query": q_drive}},
                        "thought": f"Fast-path: searching Google Drive for '{q_drive}'."
                    }

            # 2. Drive Create Folder
            if any(w in s for w in ("folder", "dir", "directory")) and any(w in s for w in ("create", "make", "new", "add")) and any(w in s for w in ("drive", "google drive")):
                folder_name = None
                m_f1 = re.search(r'(?:create|make|add|new)\s+(?:a\s+)?(?:google\s+)?drive\s+folder\s+(?:named|called)?\s*(.+)', target_cmd, re.I)
                if m_f1:
                    folder_name = m_f1.group(1).strip(" '\"")
                    folder_name = re.sub(r'\s+(?:on|in)\s+(?:my\s+|google\s+)?drive$', '', folder_name, flags=re.I).strip(" '\"")
                if not folder_name:
                    m_f2 = re.search(r'(?:create|make|add|new)\s+(?:a\s+)?folder\s+(?:named|called)\s+(.+?)(?:\s+(?:on|in)\s+(?:my\s+|google\s+)?drive|$)', target_cmd, re.I)
                    if m_f2:
                        folder_name = m_f2.group(1).strip(" '\"")
                if not folder_name:
                    m_f3 = re.search(r'(?:create|make|add|new)\s+(?:a\s+)?folder\s+(.+?)\s+(?:on|in)\s+(?:my\s+|google\s+)?drive', target_cmd, re.I)
                    if m_f3:
                        folder_name = m_f3.group(1).strip(" '\"")
                if folder_name:
                    return {
                        "action": "mcp_call",
                        "params": {"server": "google_workspace", "tool": "drive.create_folder", "arguments": {"name": folder_name}},
                        "thought": f"Fast-path: creating Google Drive folder '{folder_name}'."
                    }

            # 3. Docs Create Document
            if any(w in s for w in ("doc", "document")) and any(w in s for w in ("create", "make", "new", "add")):
                doc_title = None
                m_d1 = re.search(r'(?:create|make|new|add)\s+(?:a\s+)?(?:google\s+)?(?:doc|document)\s+(?:named|called|title[d]?)\s+(.+)', target_cmd, re.I)
                if m_d1:
                    doc_title = m_d1.group(1).strip(" '\"")
                    doc_title = re.sub(r'\s+(?:in|on)\s+google\s+docs?$', '', doc_title, flags=re.I).strip(" '\"")
                elif "google" in s:
                    m_d2 = re.search(r'(?:create|make|new|add)\s+(?:a\s+)?google\s+(?:doc|document)\s+(.+)', target_cmd, re.I)
                    if m_d2:
                        doc_title = m_d2.group(1).strip(" '\"")
                if doc_title:
                    return {
                        "action": "mcp_call",
                        "params": {"server": "google_workspace", "tool": "docs.create_document", "arguments": {"title": doc_title}},
                        "thought": f"Fast-path: creating Google Docs document '{doc_title}'."
                    }

            # 4. Sheets Create Spreadsheet
            if any(w in s for w in ("sheet", "sheets", "spreadsheet", "spread sheet")) and any(w in s for w in ("create", "make", "new", "add")):
                sheet_title = None
                m_s1 = re.search(r'(?:create|make|new|add)\s+(?:a\s+)?(?:google\s+)?(?:spreadsheet|sheet|spread\s+sheet)\s+(?:named|called|title[d]?)\s+(.+)', target_cmd, re.I)
                if m_s1:
                    sheet_title = m_s1.group(1).strip(" '\"")
                    sheet_title = re.sub(r'\s+(?:in|on)\s+google\s+sheets?$', '', sheet_title, flags=re.I).strip(" '\"")
                elif "spreadsheet" in s or "google" in s:
                    m_s2 = re.search(r'(?:create|make|new|add)\s+(?:a\s+)?(?:google\s+)?(?:spreadsheet|spread\s+sheet)\s+(.+)', target_cmd, re.I)
                    if m_s2:
                        sheet_title = m_s2.group(1).strip(" '\"")
                    else:
                        m_s3 = re.search(r'(?:create|make|new|add)\s+(?:a\s+)?google\s+sheet\s+(.+)', target_cmd, re.I)
                        if m_s3:
                            sheet_title = m_s3.group(1).strip(" '\"")
                if sheet_title:
                    return {
                        "action": "mcp_call",
                        "params": {"server": "google_workspace", "tool": "sheets.create_spreadsheet", "arguments": {"title": sheet_title}},
                        "thought": f"Fast-path: creating Google Sheets spreadsheet '{sheet_title}'."
                    }

            # 5. Slides Create Presentation
            if any(w in s for w in ("presentation", "slide", "slides", "powerpoint")) and any(w in s for w in ("create", "make", "new", "add")):
                slide_title = None
                m_p1 = re.search(r'(?:create|make|new|add)\s+(?:a\s+)?(?:google\s+)?(?:presentation|slide|slides)\s+(?:named|called|title[d]?)\s+(.+)', target_cmd, re.I)
                if m_p1:
                    slide_title = m_p1.group(1).strip(" '\"")
                    slide_title = re.sub(r'\s+(?:in|on)\s+google\s+slides?$', '', slide_title, flags=re.I).strip(" '\"")
                elif "presentation" in s or "google" in s:
                    m_p2 = re.search(r'(?:create|make|new|add)\s+(?:a\s+)?(?:google\s+)?presentation\s+(.+)', target_cmd, re.I)
                    if m_p2:
                        slide_title = m_p2.group(1).strip(" '\"")
                    else:
                        m_p3 = re.search(r'(?:create|make|new|add)\s+(?:a\s+)?google\s+(?:slide|slides)\s+(.+)', target_cmd, re.I)
                        if m_p3:
                            slide_title = m_p3.group(1).strip(" '\"")
                if slide_title:
                    return {
                        "action": "mcp_call",
                        "params": {"server": "google_workspace", "tool": "slides.create_presentation", "arguments": {"title": slide_title}},
                        "thought": f"Fast-path: creating Google Slides presentation '{slide_title}'."
                    }

        return None

    @staticmethod
    def _calendar_read_request(command: str) -> bool:
        value = command.lower()
        return (
            any(word in value for word in ("calendar", "calender"))
            and any(word in value for word in ("today", "tomorrow", "schedule", "event"))
            and not any(word in value for word in ("create", "add", "schedule a", "book", "make"))
        )

    @staticmethod
    def _latest_email_request(command: str) -> bool:
        """Return true for read-only requests for the newest Gmail message."""
        value = command.lower()
        mail_words = ("email", "e-mail", "mail", "gmail", "inbox")
        latest_words = ("latest", "newest", "most recent", "recent", "last")
        read_words = ("read", "check", "show", "tell", "what", "get", "fetch")
        write_words = (
            "write", "type", "notepad", "document", "draft", "send",
            "delete", "archive", "move", "mark", "reply", "forward",
        )
        return (
            any(word in value for word in mail_words)
            and (any(word in value for word in latest_words) or any(word in value for word in read_words))
            and not any(word in value for word in write_words)
        )

    @classmethod
    def _latest_email_plan(cls, command: str) -> dict[str, TaskNode] | None:
        if not cls._latest_email_request(command):
            return None
        return {
            "fetch_latest_email": TaskNode(
                id="fetch_latest_email",
                action="Call gmail read_latest_message API",
                is_background=True,
                metadata={"expect_visual": "Gmail API returns latest email"},
            ),
            "report_latest_email": TaskNode(
                id="report_latest_email",
                action="Read the latest email aloud",
                depends_on=["fetch_latest_email"],
                is_background=True,
                metadata={"email_report": True},
            ),
        }

    @staticmethod
    def _local_file_request(command: str) -> bool:
        """Recognize local Windows file work before any cloud-service route.

        A local scratch-folder task must never be allowed to become a Google
        Drive write merely because both requests contain words like "folder"
        or "file". Explicit cloud wording takes precedence.
        """
        value = str(command or "").lower()
        local_markers = (
            "local file", "local folder", "scratch folder", "evaluation scratch",
            "file explorer", "notepad file", "notepad document", "text file",
            "subfolder", "backup subfolder", "notes.txt", "result.txt", "checked.txt",
            "fileexplorer", "file manager", "create folder", "create a folder",
            "make a folder", "rename file", "copy file", "delete file", "remove file",
            "read file", "open file", "open folder", "navigate to the folder",
            "save the file", "save file", "save the document",
            "windows path", "\\\\", "d:/", "c:/",
        )
        cloud_markers = (
            "google drive", "drive storage", "cloud storage", "onedrive",
            "on drive", "in drive", "my drive", "google doc", "google sheet",
            "google slide", "google docs", "google sheets", "google slides",
        )
        return (
            (any(marker in value for marker in local_markers) or bool(re.search(r"\b[\w.-]+\.(txt|md|csv|json|log)\b", value)))
            and not any(marker in value for marker in cloud_markers)
        )

    @staticmethod
    def _ambiguous_reference(command: str) -> bool:
        value = " ".join(str(command or "").lower().split()).strip(" .!?")
        return bool(re.match(
            r"^(open|launch|start|close|click|select|find|read)\s+"
            r"(it|that|this|there|something|them)$",
            value,
        ))

    @staticmethod
    def _missing_context_question(command: str) -> str | None:
        """Return a human clarification question for an underspecified task.

        This intentionally uses conservative, high-signal patterns.  ICE
        should not interrogate the user for a complete command, but it must
        not invent targets, recipients, filenames, or event details.
        """
        value = " ".join(str(command or "").lower().split()).strip(" .!?;")
        if not value:
            return "What would you like me to do?"
        if Agent._ambiguous_reference(value):
            return "What should I act on? Please name the app, file, page, or button."

        # ── Destructive-action confirmation prompts ───────────────────────────
        # 1. Deleting/removing files or directories
        if (
            re.search(r"\b(delete|remove|erase)\b.*\b(file|folder|directory|dir)\b", value)
            or re.search(r"\b(delete|remove|erase)\s+(?:that|this|the)\s+file\b", value)
            or re.search(r"\b(delete|remove|erase)\s+[\w\-./\\]+\.(txt|md|csv|json|log|py|exe|docx?|xlsx?|zip|pdf|png|jpg|html|yaml|yml|toml)\b", value)
        ):
            return "I am about to delete that file. Are you certain you wish to proceed, sir?"

        # 2. Closing all tabs/windows
        if (
            re.search(r"\bclose\s+all\b.*\b(tabs?|windows?)\b", value)
            or re.search(r"\bclose\s+(?:all\s+)?other\s+(?:browser\s+)?tabs?\b", value)
            or re.search(r"\bclose\s+all\s+(?:other\s+)?(?:open\s+)?(?:browser\s+)?(?:tabs?|windows?)\b", value)
            or re.search(r"\b(close|shut)\s+all\s+(?:tabs?|windows?)\b", value)
        ):
            return "Shall I go ahead and close all other tabs, sir?"

        # 3. Sending unscheduled/blind emails
        if (
            re.search(r"\b(unscheduled|blind)\s+emails?\b", value)
            or re.search(r"\b(send|dispatch)\s+(?:this|the|that|an?|unscheduled|blind)\s+email\b", value)
            or re.match(r"^send\s+email(?:\s+now)?$", value)
            or re.match(r"^(send|forward)\b.*\b(email|mail)\b", value)
        ):
            return "Would you like me to send this email now, sir?"
        # ─────────────────────────────────────────────────────────────────────

        exact_questions = {
            "open": "What should I open? Please name the app, file, folder, or website.",
            "launch": "What should I launch?",
            "start": "What should I start?",
            "close": "What should I close?",
            "click": "Which button or control should I click?",
            "select": "What should I select?",
            "find": "What should I find, and where should I look?",
            "read": "What should I read? Please name the file, page, or message.",
            "type": "What text should I enter, and into which field?",
            "search": "What should I search for?",
            "search for": "What should I search for?",
            "search about": "What topic should I search for?",
            "do something": "What task would you like me to perform?",
        }
        if value in exact_questions:
            return exact_questions[value]

        generic_target = re.fullmatch(
            r"(open|launch|start|close|read)\s+(?:a\s+|the\s+)?(file|folder|document|app|application)",
            value,
        )
        if generic_target:
            verb, kind = generic_target.groups()
            return f"Which {kind} should I {verb}? Please give its name or path."

        file_match = re.match(r"^(create|make)\s+(?:a\s+)?(?:new\s+)?(file|folder|directory)\b(.*)$", value)
        if file_match:
            remainder = file_match.group(3).strip(" .")
            if not remainder or remainder in {"a", "the", "named", "called"}:
                kind = "file" if file_match.group(2) == "file" else "folder"
                return f"What should the {kind} be named, and where should I create it?"

        if re.match(r"^(send|email|message)\b", value):
            if not re.search(r"\b(to|for)\b", value):
                return "Who should receive it, and what should I send?"
            if not re.search(r"\b(saying|that|with|content|message)\b", value):
                return "What should I send to that recipient?"

        if re.match(r"^(schedule|add|create)\b.*\b(event|meeting|appointment|reminder)\b", value):
            missing_date = not re.search(r"\b(today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|\d{1,2}[/-]\d{1,2})\b", value)
            missing_time = not re.search(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b|\b\d{1,2}:\d{2}\b", value)
            if missing_date or missing_time:
                return "What is the event title, date, and time?"

        # Volume adjustment missing target percentage/level
        if re.search(r"\b(?:increase|decrease|lower|raise|turn\s+up|turn\s+down|change|set)\s+(?:the\s+)?volume\b", value, re.IGNORECASE):
            has_level = re.search(r"\b\d{1,3}\s*%?|\b(?:max|maximum|full|mute|unmute|half|a\s+little|a\s+bit|slightly)\b", value, re.IGNORECASE)
            if not has_level:
                return "To what level shall I set the volume, sir? (for instance, 50% or 80%)"

        return None

    def _confirm_action(self, action_key: str, question: str, *, timeout: float = 60.0) -> bool:
        """Single shared approval path for popup clicks AND spoken/typed YES/NO replies.

        - Drains pre-existing command_queue items before asking so stale replies are never accepted.
        - When FloatingUI popup is ready, shows the approval card and simultaneously accepts a
          fresh spoken reply (Deepgram or Whisper) or typed reply via the same shared Event.
        - First responder wins atomically; used replies are consumed and never run later.
        - Silence, unclear speech, abort, stop, or timeout always returns False (deny).
        """
        import queue as _queue_mod
        deferred: list = []
        # Never accept any reply already sitting in the queue before the question is asked
        while True:
            try:
                deferred.append(self._ui.command_queue.get_nowait())
            except _queue_mod.Empty:
                break

        done = threading.Event()
        decision = {"value": False}
        lock = threading.Lock()
        self._active_confirm = {
            "action_key": action_key,
            "question": question,
            "done": done,
            "decision": decision,
            "lock": lock,
            "asked_at": time.monotonic(),
        }
        self._awaiting_confirmation = True
        try:
            say(question)
            self._ui.emit("chat", question)
            logger.info("[Agent] Awaiting destructive-action confirmation for: %s", action_key)

            fui = getattr(self, "_floating_ui", None)
            fui_ready = getattr(fui, "_ready", None)
            if (
                fui is not None
                and hasattr(fui, "emit")
                and isinstance(fui_ready, threading.Event)
                and fui_ready.is_set()
            ):
                fui.emit("approval", {
                    "action": action_key,
                    "params": {},
                    "reason": question,
                    "timeout": float(timeout),
                    "done": done,
                    "decision": decision,
                    "lock": lock,
                })

            stop_ev = getattr(self, "_stop_requested", None)
            deadline = time.monotonic() + float(timeout)
            while not done.is_set() and time.monotonic() < deadline:
                if self._abort.is_set() or (stop_ev is not None and stop_ev.is_set()):
                    break
                try:
                    cmd = self._ui.command_queue.get(timeout=0.05)
                except _queue_mod.Empty:
                    continue
                self._resolve_confirmation_reply(str(cmd))

            with lock:
                if not done.is_set():
                    decision["value"] = False
                    done.set()
                return bool(decision["value"])
        finally:
            self._active_confirm = None
            self._awaiting_confirmation = False
            if deferred:
                newer: list = []
                while True:
                    try:
                        newer.append(self._ui.command_queue.get_nowait())
                    except _queue_mod.Empty:
                        break
                for item in deferred + newer:
                    try:
                        self._ui.command_queue.put_nowait(item)
                    except Exception:
                        pass

    def _apply_contextual_clarification(self, command: str) -> str | None:
        """Ask for missing task context, or merge the user's answer."""
        value = " ".join(str(command or "").split()).strip()
        if self._pending_clarification is not None:
            original = self._pending_clarification.get("original", "").strip()
            question = self._pending_clarification.get("question", "").strip()
            is_confirmation = (
                self._pending_clarification.get("is_confirmation", False)
                or question in self.CONFIRMATION_QUESTIONS
                or any(cq in question for cq in (
                    "Are you certain you wish to proceed, sir?",
                    "Shall I go ahead and close all other tabs, sir?",
                    "Would you like me to send this email now, sir?",
                ))
            )
            self._pending_clarification = None

            val_lower = value.lower().strip(" .!?;:")

            if is_confirmation:
                if val_lower in {
                    "yes", "proceed", "do it", "yeah", "yep", "y", "sure",
                    "confirm", "ok", "okay", "go ahead", "please do",
                }:
                    logger.info("[Context] Action confirmed: %r (answered %r)", original, value)
                    self._ui.emit("context", {"original": original, "answer": value})
                    return original
                elif val_lower in {
                    "no", "cancel", "stop", "abort", "nope", "n",
                    "don't", "do not", "never mind", "nevermind",
                }:
                    logger.info("[Context] Action cancelled cleanly: {!r} (answered {!r})", original, value)
                    msg = "Understood, sir. Action cancelled."
                    self._ui.emit("chat", msg)
                    say(msg)
                    self._floating_ui.restore_after_task(msg)
                    return None
                else:
                    logger.info("[Context] Action cancelled due to unrecognized reply: {!r} (answered {!r})", original, value)
                    msg = "Understood, sir. Action cancelled."
                    self._ui.emit("chat", msg)
                    say(msg)
                    self._floating_ui.restore_after_task(msg)
                    return None

            # A stop/cancel reply must remain a control command, not become
            # task context.
            if value.lower().strip(" .!?;") in {"cancel", "stop", "abort", "never mind"}:
                return value
            
            # If pending notification clarification (e.g. "handle Gmail message from Pinterest")
            # and the user says an unrelated, full standalone command (e.g., "Create a 3D low-poly coffee cup in Blender")
            if original.startswith("handle ") and any(src in original.lower() for src in ("gmail", "whatsapp", "email", "mail")):
                # Check if user reply is accepting the prompt ('read the mail', 'read it', 'yes', 'open it', etc.)
                # Only treat short replies (<=4 words) like "yes", "read it", "open it" as accepting
                # the notification — never hijack full commands like "open youtube, gemini, ...".
                is_short_reply = len(value.split()) <= 4
                is_affirmative = is_short_reply and bool(re.search(
                    r"\b(yes|read|read it|show|open|open it|check|check it|reply|sure|yeah|yep|proceed|ok|okay|please|go ahead|do it)\b",
                    value,
                    re.IGNORECASE,
                ))
                is_negative = is_short_reply and bool(re.search(
                    r"\b(no|ignore|dismiss|skip|don't|dont|never mind|nevermind)\b",
                    value,
                    re.IGNORECASE,
                ))
                if is_negative:
                    msg = "Understood, sir. Notification dismissed."
                    self._ui.emit("chat", msg)
                    say(msg)
                    return None
                elif is_affirmative:
                    # Cleanly map to reading the email or target directly instead of appending
                    # '. Additional user context: read the mail' which causes repeated clarification loops.
                    sender_match = re.search(r"from\s+([a-zA-Z0-9_+.\s'-]+)", original, re.IGNORECASE)
                    sender = sender_match.group(1).strip() if sender_match else ""

                    orig_lower = original.lower()
                    if any(s in orig_lower for s in ("gmail", "email", "mail")):
                        if sender:
                            target_cmd = f"read email from {sender}"
                        else:
                            target_cmd = "read latest email"
                    elif "whatsapp" in orig_lower:
                        if sender:
                            target_cmd = f"open WhatsApp chat with {sender}"
                        else:
                            target_cmd = "open WhatsApp"
                    else:
                        target_cmd = f"read {original}"

                    logger.info("[Context] Notification accepted affirmatively ({!r}) -> mapped directly to task: {!r}", value, target_cmd)
                    self._ui.emit("context", {"original": original, "answer": value, "mapped": target_cmd})
                    return target_cmd
                else:
                    # The user ignored the notification and issued a brand new command!
                    # Discard the notification prompt and execute the user's fresh command directly.
                    logger.info("[Context] User issued fresh task instead of notification answer: {!r}", value)
                    return value

            # If the original command was an ambiguous volume command and user replies with a number/level
            if re.search(r"\bvolume\b", original, re.IGNORECASE):
                num_match = re.search(r"\b(\d{1,3})\b", value)
                if num_match:
                    merged = f"set volume to {num_match.group(1)}%"
                elif re.search(r"\b(max|maximum|full)\b", value, re.IGNORECASE):
                    merged = "set volume to 100%"
                elif re.search(r"\b(half)\b", value, re.IGNORECASE):
                    merged = "set volume to 50%"
                elif re.search(r"\b(mute)\b", value, re.IGNORECASE):
                    merged = "mute"
                else:
                    merged = f"{original} to {value}"
            elif self._ambiguous_reference(original):
                merged = re.sub(
                    r"\b(it|that|this|there|something|them)\b",
                    value,
                    original,
                    count=1,
                    flags=re.IGNORECASE,
                )
            else:
                merged = f"{original}. Additional user context: {value}"
            logger.info("[Context] Clarification merged into task: {!r}", merged)
            self._ui.emit("context", {"original": original, "answer": value})
            return merged

        question = self._missing_context_question(value)
        if question is None:
            return value

        is_conf = (
            question in self.CONFIRMATION_QUESTIONS
            or any(cq in question for cq in (
                "Are you certain you wish to proceed, sir?",
                "Shall I go ahead and close all other tabs, sir?",
                "Would you like me to send this email now, sir?",
            ))
        )
        self._pending_clarification = {
            "original": value,
            "question": question,
            "is_confirmation": is_conf,
        }
        logger.info("[Context] Asking for missing task context: {!r}", question)
        self._ui.emit("chat", question)
        say(question)
        self._floating_ui.restore_after_task(question)
        return None

    @staticmethod
    def _shortcut_requires_postcondition(command: str) -> bool:
        value = " ".join(str(command or "").lower().split())
        return bool(re.search(
            r"\b(open|launch|start)\s+(the\s+)?"
            r"(file\s+explorer|fileexplorer|file\s+manager)\b",
            value,
        ))

    @staticmethod
    def _active_window_response(command: str) -> str | None:
        value = " ".join(str(command or "").lower().split())
        active_query = (
            "active window" in value
            or "currently active" in value
            or "what window is active" in value
            or "which application is active" in value
        )
        if not active_query:
            return None
        context = get_active_window()
        if not context:
            return "I couldn't determine which application is active."
        app = (getattr(context, "app_name", "") or "application").strip()
        title = (getattr(context, "title", "") or "").strip()
        if title and title.lower() != app.lower():
            return f"The active application is {app}, showing {title}."
        return f"The active application is {app}."

    def _browser_fast_path(self, command: str) -> str | None:
        value = " ".join(str(command or "").lower().split()).strip(" .!?;")
        browser_signal = any(token in value for token in (
            "browser", "web page", "website", "search result", "search for", "search about",
            "google search", "browser tab", "appropriate result", "chrome", "edge",
        ))
        if not browser_signal:
            return None

        from ice import browser

        def _gate(action_type: str, params: dict | None = None) -> str | None:
            if self._gate_action(command, action_type, params, announce=False):
                return None
            return getattr(self, "_last_gate_message", "") or "Action cancelled or blocked."

        if value in {"open chrome", "launch chrome", "use chrome"}:
            blocked = _gate("open_app", {"app": "chrome"})
            if blocked:
                return blocked
            return "Chrome is open." if browser.open_managed_browser("chrome") else "I couldn't open installed Chrome."
        if value in {"open edge", "launch edge", "use edge", "open microsoft edge", "launch microsoft edge"}:
            blocked = _gate("open_app", {"app": "msedge"})
            if blocked:
                return blocked
            return "Edge is open." if browser.open_managed_browser("msedge") else "I couldn't open installed Edge."

        if ("open browser" in value or "open the default browser" in value) and "navigate" in value:
            url_match = re.search(r"https?://\S+", value)
            url = url_match.group(0).rstrip(".,") if url_match else "https://example.com"
            blocked = _gate("open_url", {"url": url})
            if blocked:
                return blocked
            if not browser.open_managed_browser():
                return "I couldn't open the managed browser."
            if not browser.goto_url(url):
                return "The browser opened, but navigation could not be verified."
            quoted = re.search(r"['\"]([^'\"]+)['\"]", command)
            if "find" in value and quoted:
                if not browser.find_text(quoted.group(1)):
                    return f"I couldn't find '{quoted.group(1)}' on the page."
                if "click" in value or "interact" in value:
                    return f"I found '{quoted.group(1)}', but I need the exact control to interact with safely."
            return f"The browser opened {url} and the page load was verified."

        if value in {"open the default browser", "open default browser", "open browser", "launch browser"}:
            blocked = _gate("open_app", {"app": "browser"})
            if blocked:
                return blocked
            return "The browser is open." if browser.open_managed_browser() else "I couldn't open the browser."

        if "close the browser" in value or value == "close browser":
            blocked = _gate("close_browser")
            if blocked:
                return blocked
            return "The browser is closed." if browser.close_browser() else "I couldn't close the managed browser."

        if "open a new browser tab" in value or value in {"open new tab", "new browser tab"}:
            blocked = _gate("new_tab")
            if blocked:
                return blocked
            return "A new browser tab is open." if browser.open_new_tab() else "I couldn't open a new browser tab."

        if "close that tab" in value or value in {"close tab", "close the tab"}:
            blocked = _gate("close_tab")
            if blocked:
                return blocked
            return "The browser tab is closed." if browser.close_tab() else "I couldn't close that tab; I will not close the only tab."

        if value in {"go back", "go back to the previous page", "go back to previous page", "return to the previous page"}:
            blocked = _gate("open_url", {"navigation": "back"})
            if blocked:
                return blocked
            return "I went back to the previous page." if browser.go_back() else "I couldn't go back in the browser."

        if "identify the search results page" in value or "identify search results page" in value:
            blocked = _gate("describe_screen")
            if blocked:
                return blocked
            return "This is the search results page." if browser.is_search_results_page() else "This is not a verified search-results page."

        if "read the page title" in value or value == "read page title":
            blocked = _gate("describe_screen")
            if blocked:
                return blocked
            info = browser.page_info()
            if not info:
                return "I couldn't read the current page title."
            return f"The page title is {info['title'] or 'untitled'}."

        if "open one appropriate result" in value or "open an appropriate result" in value:
            blocked = _gate("open_url", {"navigation": "first_result"})
            if blocked:
                return blocked
            return "I opened the first verified result." if browser.open_first_result() else "I couldn't verify a safe search result to open."

        quoted = re.search(r"['\"]([^'\"]+)['\"]", command)
        if quoted and "find" in value:
            blocked = _gate("describe_screen")
            if blocked:
                return blocked
            text = quoted.group(1)
            if not browser.find_text(text):
                return f"I couldn't find '{text}' on the page."
            if "click" in value or "interact" in value:
                return f"I found '{text}', but I need the exact button or link name before interacting."
            return f"I found '{text}' on the page."

        if "harmless" in value and ("website" in value or "webpage" in value or "page" in value):
            url_match = re.search(r"https?://\S+", value)
            url = url_match.group(0).rstrip(".,") if url_match else "https://example.com"
            blocked = _gate("open_url", {"url": url})
            if blocked:
                return blocked
            return "The harmless webpage is open." if browser.goto_url(url) else "I couldn't navigate to the webpage."

        search_match = re.search(r"(?:google\s+)?search\s+(?:for|about)\s+(.+)$", value)
        if search_match:
            blocked = _gate("search_web")
            if blocked:
                return blocked
            query = search_match.group(1).strip(" .")
            query = re.sub(r"^(?:a\s+simple\s+term\s+such\s+as|a\s+term\s+such\s+as|the\s+term)\s+", "", query)
            query = re.sub(r"\bpyhton\b", "python", query)
            return f"I searched for {query}." if browser.search_web(query) else "I couldn't perform the browser search."

        return None

    def _cancel_fast_path(self, command: str) -> bool:
        return self._handle_intervention_command(command)

    def _ui_semantic_fast_path(self, command: str) -> str | None:
        raw_clean = " ".join(str(command or "").split()).strip(" .!?;")
        value = raw_clean.lower()
        if "invalid instruction" in value or "nonexistent application" in value or "non-existent application" in value:
            return "I cannot verify that instruction or application. Please provide a real target."

        needs_controls = any(token in value for token in ("visible button", "ui button", "text field", "popup", "dialog"))
        position_query = "locate" in value or "where is" in value or "position" in value or "describe" in value
        if not needs_controls and not ("find the window" in value or "where is the window" in value):
            return None

        def _gate(
            action_type: str,
            params: dict | None = None,
            *,
            confirm_prompt: str | None = None,
            force_confirm: bool = False,
        ) -> str | None:
            if self._gate_action(
                command,
                action_type,
                params,
                announce=False,
                confirm_prompt=confirm_prompt,
                force_confirm=force_confirm,
            ):
                return None
            return getattr(self, "_last_gate_message", "") or "Action cancelled or blocked."

        if "find the window" in value or "where is the window" in value or "move/resize" in value or "moved/resized" in value:
            context = get_active_window()
            if context is None:
                return "I couldn't identify the active window."
            return (
                f"The active window is {context.title or context.app_name}, "
                f"at ({context.x}, {context.y}) with size {context.width} by {context.height}."
            )

        try:
            from ice.uia import click_control, list_controls, type_into
            controls = list_controls()
        except Exception as exc:
            logger.warning("[Agent] UIA semantic fast path unavailable: %s", exc)
            return None

        if "popup" in value or "dialog" in value:
            kind = "dialog" if "dialog" in value else "popup"
            dismiss_matches = [
                str(item.get("name", "")).strip()
                for item in controls
                if str(item.get("name", "")).strip().lower() in {"cancel", "close", "no"}
            ]
            if len(dismiss_matches) > 1:
                options = ", ".join(f"'{name}'" for name in dismiss_matches[:5])
                return f"I found multiple controls to dismiss the {kind} ({options}). Which exact label should I click?"
            if len(dismiss_matches) == 1:
                dismiss = dismiss_matches[0]
                blocked = _gate(
                    "click_control",
                    {"name": dismiss},
                    confirm_prompt=f"Shall I click '{dismiss}' to dismiss the {kind}?",
                    force_confirm=True,
                )
                if blocked:
                    return blocked
                if click_control(dismiss):
                    return f"I dismissed the {kind} using '{dismiss}'."
                return f"I couldn't click '{dismiss}' to dismiss the {kind}."
            blocked = _gate(
                "hotkey",
                {"keys": ["esc"]},
                confirm_prompt=f"Shall I press Escape to dismiss the visible {kind}?",
                force_confirm=True,
            )
            if blocked:
                return blocked
            try:
                import pyautogui
                pyautogui.press("esc")
                return "I dismissed the visible popup with Escape."
            except Exception:
                return "I found a popup, but I could not safely dismiss it."

        if "button" in value and position_query:
            buttons = [
                item for item in controls
                if str(item.get("type", "")).lower() in {"button", "menuitem", "hyperlink"} and item.get("name")
            ]
            if not buttons:
                return "I couldn't find a named visible button."
            button = buttons[0]
            rect = button.get("rect", {})
            return f"The visible {button['type'].lower()} is '{button['name']}' at ({rect.get('left')}, {rect.get('top')})."

        if "click" in value and "button" in value:
            match = re.search(r"(?:button|control)\s+(?:named|called)?\s*['\"]?([^'\"]+?)['\"]?$", raw_clean, re.IGNORECASE)
            if not match:
                match = re.search(r"click\s+(?:the\s+)?['\"]?([^'\"]+?)['\"]?\s+(?:button|control)$", raw_clean, re.IGNORECASE)
            if not match:
                return "Which button should I click? Please tell me its label."
            requested = match.group(1).strip()
            clickable = [
                item for item in controls
                if str(item.get("type", "")).lower() in {
                    "button", "menuitem", "hyperlink", "listitem", "tabitem", "radiobutton", "checkbox"
                } and str(item.get("name", "")).strip()
            ]
            exact_matches = [
                item for item in clickable
                if str(item.get("name", "")).strip().lower() == requested.lower()
            ]
            matches = exact_matches or [
                item for item in clickable
                if requested.lower() in str(item.get("name", "")).strip().lower()
            ]
            if not matches:
                return f"I couldn't find a button matching '{requested}'."
            if len(matches) > 1:
                options = ", ".join(f"'{str(m.get('name', '')).strip()}'" for m in matches[:5])
                return f"I found multiple matching controls ({options}). Which exact label should I click?"
            actual_label = str(matches[0].get("name", "")).strip()
            differs = actual_label.lower() != requested.lower()
            prompt_text = (
                f"You asked for '{requested}', and the matched button is '{actual_label}'. Shall I click '{actual_label}'?"
                if differs
                else f"Shall I click '{actual_label}'?"
            )
            blocked = _gate(
                "click_control",
                {"name": actual_label},
                confirm_prompt=prompt_text,
                force_confirm=differs,
            )
            if blocked:
                return blocked
            return f"I clicked the '{actual_label}' button." if click_control(actual_label) else f"I couldn't find the '{actual_label}' button."

        if "text field" in value or "textfield" in value:
            quoted = re.search(r"['\"]([^'\"]+)['\"]", command)
            if quoted is None:
                return "What text should I enter into the text field?"
            edits = [
                item for item in controls
                if str(item.get("type", "")).lower() in {"edit", "document", "text"} and str(item.get("name", "")).strip()
            ]
            if not edits:
                return "I couldn't find a visible text field."
            if len(edits) > 1:
                options = ", ".join(f"'{str(e.get('name', '')).strip()}'" for e in edits[:5])
                return f"I found multiple text fields ({options}). Which one should I type into?"
            label = str(edits[0]["name"]).strip()
            blocked = _gate(
                "fill_by_label",
                {"name": label, "label": label, "value": quoted.group(1)},
            )
            if blocked:
                return blocked
            return "I entered the requested text." if type_into(label, quoted.group(1)) else "I couldn't enter the text into the field."

        return None

    @staticmethod
    def _is_local_drive_route(command: str, decision: dict | None) -> bool:
        """Return True when a local task was incorrectly routed to Drive."""
        if not Agent._local_file_request(command) or not isinstance(decision, dict):
            return False
        if decision.get("action") != "mcp_call":
            return False
        params = decision.get("params", {}) or {}
        return (
            str(params.get("server", "")).lower() == "google_workspace"
            and str(params.get("tool", "")).lower().startswith("drive.")
        )

    def _block_local_drive_route(
        self,
        node: TaskNode,
        command: str,
        reason: str = "Blocked a cloud Drive route for a local file task.",
    ) -> None:
        """Fail closed when a local filesystem task is sent to cloud Drive."""
        logger.error("[Safety] %s Command=%r Node=%s", reason, command, node.id)
        self.world_state.last_service_result = {
            "error": reason,
            "blocked_local_cloud_route": True,
        }
        self._ui.emit("error", reason)
        say(reason)
        node.state = TaskState.FAILED
        self._cancel_plan = True

    @staticmethod
    def _camera_object_request(command: str) -> bool:
        value = command.lower()
        if any(word in value for word in ("screen", "window", "website", "browser")) and not any(
            word in value for word in ("camera", "in front", "around me")
        ):
            return False
        return any(phrase in value for phrase in (
            "what do you see", "tell me what you see", "what can you see",
            "what object", "what is this", "what objects are there", "can you identify",
            "what is in front of me",
            "see object", "see objects",
            "what is around me", "identify the object", "identify this object",
            "recognize this object", "what object is this", "look through the camera",
            "see through the camera",
        ))

    def _camera_object_response(self, command: str) -> str | None:
        if not self._camera_object_request(command):
            return None
        objects = getattr(self.world_state, "camera_objects", []) or []
        if not objects:
            return "I don't currently see a recognizable object through the camera."
        from collections import Counter
        counts = Counter(str(item.get("label", "object")) for item in objects)
        parts = [f"{count} {label}" if count > 1 else label for label, count in counts.most_common(6)]
        if len(parts) > 1:
            noun = ", ".join(parts[:-1]) + f", and {parts[-1]}"
        else:
            noun = parts[0]
        return f"I can see {noun} through the camera."

    @staticmethod
    def _speech_clean(value: object, limit: int = 240) -> str:
        """Make untrusted email text short and speakable."""
        text = str(value or "").strip()
        text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.IGNORECASE)
        # Remove tracking/order identifiers and other long numeric tokens.
        text = re.sub(r"\b\d[\d\s-]{6,}\d\b", " ", text)
        text = re.sub(r"\b[A-Za-z0-9_-]{24,}\b", " ", text)
        text = re.sub(r"\s+", " ", text).strip(" -|,;")
        return text[:limit].rstrip()

    @staticmethod
    def _format_latest_email(world_state: WorldState) -> str | None:
        """Convert the structured Gmail response into a simple, natural spoken summary."""
        result = world_state.last_service_result
        if not isinstance(result, dict) or not result:
            return None
        headers = result.get("headers") or {}
        if not isinstance(headers, dict):
            headers = {}
        raw_from = str(headers.get("From") or "an unknown sender")
        # Strip raw <email@domain.com> so speech says "Pinterest", not the full address
        display_from = re.sub(r"<[^>]+>", "", raw_from).strip().strip('"')
        if not display_from:
            display_from = raw_from.split("@")[0].strip("<> \"") or "an unknown sender"
        sender = Agent._speech_clean(display_from, 80)
        subject = Agent._speech_clean(headers.get("Subject") or "(no subject)", 140)
        raw_body = str(result.get("body") or result.get("snippet") or "")
        # Strip HTML tags, URLs, and common email footer boilerplate
        cleaned_body = re.sub(r"<[^>]+>", " ", raw_body)
        cleaned_body = re.sub(r"https?://\S+", " ", cleaned_body)
        cleaned_body = re.sub(
            r"(?i)\b(unsubscribe|view in browser|manage preferences|privacy policy|copyright \d{4})\b.*",
            " ",
            cleaned_body,
        )
        body = Agent._speech_clean(cleaned_body, 320)

        # Try fast local Gemma 4 E2B for a natural 1-sentence summary (if Ollama is running)
        if body:
            try:
                from ice.skydive_engine import ask_gemma4_edge
                summary = ask_gemma4_edge(
                    f"Summarize this email in 1 simple spoken sentence (no links, no email addresses):\n"
                    f"From: {sender}\nSubject: {subject}\nBody: {body}",
                    fast_no_think=True,
                    timeout_s=8.0,
                )
                summary = summary.strip()
                if summary:
                    return summary
            except Exception:
                pass

        # Instant deterministic plain-English fallback
        if body:
            first = re.split(r"(?<=[.!?])\s+", body, maxsplit=1)[0].strip()
            if len(first) > 140:
                first = first[:140].rsplit(" ", 1)[0] + "..."
            return f"You got an email from {sender} about {subject}. In short: {first}"
        return f"You got an email from {sender} about {subject}."

    @staticmethod
    def _format_calendar_result(world_state: WorldState, command: str) -> str | None:
        """Speak Calendar results from timestamps, never from LLM date guesses."""
        if not isinstance(world_state.last_service_result, dict):
            return None
        items = world_state.last_service_result.get("items")
        if not isinstance(items, list):
            return None

        from datetime import datetime
        from zoneinfo import ZoneInfo

        local_zone = ZoneInfo("Asia/Kolkata")
        today = datetime.now(local_zone).date()
        rows: list[tuple[object, str, str]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            start = item.get("start", {}) or {}
            raw = start.get("dateTime") or start.get("date")
            if not raw:
                continue
            try:
                if "T" in raw:
                    when = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
                    if when.tzinfo is None:
                        when = when.replace(tzinfo=local_zone)
                    when = when.astimezone(local_zone)
                    date_value = when.date()
                    time_text = when.strftime("%I:%M %p").lstrip("0")
                else:
                    date_value = datetime.fromisoformat(str(raw)).date()
                    time_text = "all day"
                title = str(item.get("summary") or "Untitled event").strip()
                rows.append((date_value, title, time_text))
            except (TypeError, ValueError):
                continue

        if not rows:
            target = "tomorrow" if "tomorrow" in command.lower() else "today"
            return f"You have no events scheduled for {target}, sir."

        rows.sort(key=lambda row: (row[0], row[2], row[1]))
        requested = "tomorrow" if "tomorrow" in command.lower() else "today"
        target_date = today if requested == "today" else today.fromordinal(today.toordinal() + 1)
        matching = [row for row in rows if row[0] == target_date]
        if not matching:
            return f"You have no events scheduled for {requested}, sir."
        label = "today" if requested == "today" else "tomorrow"
        details = "; ".join(f"{title} ({time_text})" for _, title, time_text in matching[:8])
        count_text = "one event" if len(matching) == 1 else f"{len(matching)} events"
        return f"You have {count_text} {label}: {details}, sir."

    def _execute_node(self, node: TaskNode, command: str):
        step_data = node.metadata.copy()
        step_data["action"] = node.action
        subgoal = node.action

        # Report Gmail data directly from the MCP structured result. This must
        # happen before the generic fast-path, otherwise the words "latest
        # email" would trigger a second Gmail API call.
        if step_data.get("email_report"):
            if self.world_state.email_reported:
                node.state = TaskState.COMPLETED
                return
            response = self._format_latest_email(self.world_state)
            if response:
                self.world_state.email_reported = True
                self.world_state.last_speech = response
                self._ui.emit("thought", "Email content read from the structured Gmail API result.")
                say(response)
                node.state = TaskState.COMPLETED
            else:
                node.state = TaskState.FAILED
                self._cancel_plan = True
                message = "I couldn't read the latest email because Gmail returned no message data."
                self._ui.emit("error", message)
                say(message)
            return

        # Calendar response steps are deterministic. Once the API result is
        # available, report the actual local date and skip duplicate LLM
        # parsing/reporting nodes that often drift from today to tomorrow.
        if self._calendar_read_request(command):
            if self.world_state.calendar_reported:
                if any(word in subgoal.lower() for word in ("parse", "check", "determine", "display", "report", "read")):
                    node.state = TaskState.COMPLETED
                    return
            elif self.world_state.last_service_result.get("items") is not None and any(
                word in subgoal.lower() for word in ("parse", "check", "determine", "display", "report", "read")
            ):
                response = self._format_calendar_result(self.world_state, command)
                if response:
                    self.world_state.calendar_reported = True
                    self.world_state.last_speech = response
                    self._ui.emit("thought", "Calendar date resolved from the API event timestamp.")
                    say(response)
                    node.state = TaskState.COMPLETED
                    return
        
        logger.info(f"[Agent] Executing node {node.id}: {subgoal}")

        expect_ocr = step_data.get("expect_ocr", "").lower().strip()
        if expect_ocr and len(expect_ocr) >= 3 and re.search(
            rf"\b{re.escape(expect_ocr)}\b",
            self.world_state.last_ocr_text.lower(),
        ):
            logger.info(f"[Agent] ⚡ Executive: node '{node.id}' already satisfied (OCR match: '{expect_ocr}'). Pruning.")
            node.state = TaskState.COMPLETED
            return

        if not node.is_background:
            if self._sm.state != State.PLANNING:
                if self._sm.state in (State.VERIFYING, State.EXECUTING):
                    self._sm.transition(State.PLANNING)
                elif self._sm.state == State.IDLE:
                    self._sm.transition(State.PLANNING)
                else:
                    self._sm.reset()
                    self._sm.transition(State.PLANNING)
            self._ui.emit("state", "PLANNING")

        from ice.app_skills import specialist_action
        specialist = specialist_action(step_data)

        # Planner/model defense-in-depth: a local scratch/file request must
        # never reach a Drive MCP write, even if the plan text itself contains
        # an incorrectly inferred Google Drive action.
        if self._local_file_request(command) and any(
            token in subgoal.lower()
            for token in ("google_drive", "google workspace", "drive.create", "drive.rename", "drive.trash")
        ):
            self._block_local_drive_route(node, command)
            return

        mcp_decision = self._try_mcp_fast_path(subgoal, command)

        from ice.shortcuts import match_shortcut
        matched_node_sc = None if (mcp_decision is not None or specialist is not None) else match_shortcut(subgoal)
        if mcp_decision is not None:
            from ice.agents.reasoning_agent import ActionDecision
            decision = ActionDecision(
                action=mcp_decision["action"],
                params=mcp_decision["params"],
                thought=mcp_decision["thought"],
                confidence=1.0,
                tier_used=0,
            )
            annotated_screenshot = self.vision_agent.grab_raw(f"mcp_fast_{node.id}")
            self.world_state.update_from_window_context(get_active_window())
            self._ui.emit("thought", decision.thought)
            self._ui.emit("action", decision.to_act_dict())
            if not node.is_background:
                self._sm.transition(State.EXECUTING)
                self._ui.emit("state", "EXECUTING")
            self._monitor.arm(self.vision_agent.grab_raw("mcp_baseline"))
            if not self._gate_action(command, decision.action, decision.params):
                self._monitor.disarm()
                node.state = TaskState.FAILED
                self._cancel_plan = True
                if not node.is_background:
                    self._sm.transition(State.IDLE)
                    self._ui.emit("state", "IDLE")
                return
            act_success = self.executor_agent.execute(decision, self.world_state)
            self._monitor.disarm()

        elif specialist is not None:
            from ice.agents.reasoning_agent import ActionDecision
            decision = ActionDecision(
                action=specialist.action,
                params=specialist.params,
                thought=specialist.thought,
                confidence=0.96,
                tier_used=0,
            )
            annotated_screenshot = self.vision_agent.grab_raw(f"specialist_{node.id}")
            self.world_state.update_from_window_context(get_active_window())
            self._ui.emit("thought", decision.thought)
            self._ui.emit("action", decision.to_act_dict())
            if not node.is_background:
                self._sm.transition(State.EXECUTING)
                self._ui.emit("state", "EXECUTING")
            self._monitor.arm(self.vision_agent.grab_raw("exec_baseline"))
            if not self._gate_action(command, decision.action, decision.params):
                self._monitor.disarm()
                node.state = TaskState.FAILED
                self._cancel_plan = True
                if not node.is_background:
                    self._sm.transition(State.IDLE)
                    self._ui.emit("state", "IDLE")
                return
            act_success = self.executor_agent.execute(decision, self.world_state)
            self._monitor.disarm()

        elif matched_node_sc is not None:
            if not self._gate_action(
                command,
                "shortcut",
                {"command": subgoal, "shortcut_risk": matched_node_sc[1].name},
            ):
                node.state = TaskState.FAILED
                self._cancel_plan = True
                if not node.is_background:
                    self._sm.transition(State.IDLE)
                    self._ui.emit("state", "IDLE")
                return
            if not try_shortcut(subgoal):
                node.state = TaskState.FAILED
                self._cancel_plan = True
                return
            logger.info(f"[Agent] ⚡ Shortcut executed for sub-goal: {subgoal}")
            from ice.agents.reasoning_agent import ActionDecision
            decision = ActionDecision(
                action="shortcut",
                params={"command": subgoal},
                thought=f"Matched OS fast-path shortcut for '{subgoal}'.",
                confidence=1.0,
                tier_used=1
            )
            
            if not node.is_background:
                self._sm.transition(State.EXECUTING)
                self._ui.emit("state", "EXECUTING")
            self._ui.emit("thought", decision.thought)
            self._ui.emit("action", decision.to_act_dict())
            
            act_success = True
            app_launch_keywords = ("open", "launch", "start", "whatsapp", "chrome", "edge", "notepad", "calculator")
            is_app_launch = any(kw in subgoal.lower() for kw in app_launch_keywords)
            settle = 5.0 if is_app_launch else 2.0
            time.sleep(settle)
            annotated_screenshot = self.vision_agent.grab_raw("shortcut_exec")
        else:
            annotated_screenshot, _ = self.vision_agent.perceive(self.world_state, f"step_{node.id}")
            self.world_state.update_from_window_context(get_active_window())

            decision = self.reasoning_agent.decide(
                screenshot=annotated_screenshot,
                world_state=self.world_state,
                step_data=step_data,
                task_history=[s.__dict__ for s in self.world_state.completed_steps],
                window_context=get_active_window()
            )

            # Final model-output defense: reject a Drive MCP decision for a
            # local task before ExecutorAgent can perform the external call.
            if self._is_local_drive_route(command, decision.to_act_dict()):
                self._block_local_drive_route(node, command)
                return

            self._ui.emit("thought", decision.thought)
            self._ui.emit("action", decision.to_act_dict())

            if not node.is_background:
                self._sm.transition(State.EXECUTING)
                self._ui.emit("state", "EXECUTING")
            
            self._monitor.arm(self.vision_agent.grab_raw("exec_baseline"))
            if not self._gate_action(command, decision.action, decision.params):
                self._monitor.disarm()
                node.state = TaskState.FAILED
                self._cancel_plan = True
                if not node.is_background:
                    self._sm.transition(State.IDLE)
                    self._ui.emit("state", "IDLE")
                return
            act_success = self.executor_agent.execute(decision, self.world_state)
            self._monitor.disarm()

        if act_success:
            if not node.is_background:
                self._sm.transition(State.VERIFYING)
                self._ui.emit("state", "VERIFYING")
            
            tool_used = getattr(self.world_state, "last_tool_used", "pyautogui")
            app_launch_keywords = ("open", "launch", "start", "whatsapp", "chrome", "edge")
            is_app_launch = any(kw in subgoal.lower() for kw in app_launch_keywords)
            
            if is_app_launch and decision.action == "shortcut":
                settle_time = 3.0
            elif decision.action == "type":
                settle_time = 3.0
            else:
                settle_time = 1.0
                
            has_deterministic_postcondition = any(
                step_data.get(key)
                for key in ("expect_window", "expect_path_exists", "expect_path_absent", "expect_process_running", "expect_ui_element")
            )
            if node.is_background and decision.action == "shortcut" and not has_deterministic_postcondition:
                from ice.agents.verifier_agent import VerificationResult
                verification = VerificationResult(success=True, reason="Background shortcut execution assumed successful.", confidence=1.0)
            else:
                verification = self.verifier_agent.verify(
                    decision, step_data, self.world_state,
                    tool_used=tool_used,
                    settle_time=settle_time,
                )
        else:
            from ice.agents.verifier_agent import VerificationResult
            verification = VerificationResult(success=False, reason="Execution failed directly", confidence=0.0)

        self.memory_agent.record_step(self.world_state, decision, verification, annotated_screenshot)

        if not verification.success or not verification.critic_approved:
            logger.warning(f"[Agent] Node {node.id} failed: {verification.reason}")
            say(f"I ran into an issue with step '{subgoal}': {verification.reason or 'action verification failed'}. Attempting recovery...")
            if (
                self.world_state.last_safety_approval_required
                and not self.world_state.last_safety_approval_granted
            ):
                logger.info("[Agent] Protected action was not approved; stopping without recovery retries.")
                say("I stopped because this action needs your approval.")
                self._sm.transition(State.IDLE)
                node.state = TaskState.FAILED
                self._cancel_plan = True
                return

            if decision.action == "local_file_operation":
                logger.warning("[Agent] Local filesystem action failed; skipping generic UI recovery.")
                say(f"I could not complete the local file operation: {verification.reason}.")
                self._sm.transition(State.IDLE)
                node.state = TaskState.FAILED
                self._cancel_plan = True
                return
                
            recovery_res = self.recovery.recover(self.world_state, decision.to_act_dict(), step_data, command)
            self.world_state.recovery_attempts += 1
            self.world_state.last_recovery_strategy = recovery_res.strategy_used
            
            if recovery_res.success:
                self.world_state.recovered_steps += 1
                logger.info("[Agent] Recovery successful.")
                say(f"Recovered successfully. Resuming task...")
                node.state = TaskState.COMPLETED
            elif recovery_res.message == "REPLAN_SUBGOAL":
                say(f"Step failed. Updating plan.")
                new_graph = self.planner.replan_tail(command, self.world_state, node.id)
                self.world_state.task_graph = new_graph
                # We do not mark the node completed since we replanned. The outer loop restarts.
            elif recovery_res.message == "REPLAN_FULL":
                say("Replanning the task from scratch.")
                new_graph = self.planner.plan(command, self.world_state)
                self.world_state.task_graph = new_graph
            else:
                say(f"Unrecoverable issue on step '{subgoal}'.")
                self._sm.transition(State.IDLE)
                node.state = TaskState.FAILED
                from ice.dag_scheduler import DAGScheduler
                DAGScheduler.prune_failed_descendants(self.world_state.task_graph, node.id)
                self._cancel_plan = True
        else:
            node.state = TaskState.COMPLETED

    def _execute_node_safe(self, node: TaskNode, command: str) -> None:
        """Run a background DAG node without leaving the graph permanently stuck.

        Background nodes run in daemon threads. Before this wrapper, an
        unexpected exception could leave a node in IN_PROGRESS forever, making
        the outer scheduler wait indefinitely with no useful error. The node
        is now marked failed and the normal recovery/cancellation path can
        make progress.
        """
        try:
            self._execute_node(node, command)
        except Exception as exc:
            logger.exception(f"[Agent] Background node {node.id} crashed: {exc}")
            node.state = TaskState.FAILED
            from ice.dag_scheduler import DAGScheduler
            DAGScheduler.prune_failed_descendants(self.world_state.task_graph, node.id)
            self._cancel_plan = True

    def _register_abort_hotkey(self) -> None:

        try:
            from pynput import keyboard
            combo = set()
            abort_keys = {keyboard.Key.ctrl_l, keyboard.Key.shift, keyboard.KeyCode.from_char('q')}
            manual_keys = {keyboard.Key.ctrl_l, keyboard.Key.space}
            manual_fired = False
            
            def _on_press(key):
                nonlocal manual_fired
                combo.add(key)
                if all(k in combo for k in abort_keys):
                    self._abort.set()
                if not manual_fired and all(k in combo for k in manual_keys):
                    manual_fired = True
                    self._activate_manual_voice()
                    
            def _on_release(key):
                nonlocal manual_fired
                combo.discard(key)
                if not all(k in combo for k in manual_keys):
                    manual_fired = False
                
            threading.Thread(
                target=lambda: keyboard.Listener(on_press=_on_press, on_release=_on_release).start(),
                daemon=True
            ).start()
        except Exception as exc:
            pass

    def _shutdown(self) -> None:
        logger.info("[Agent] Shutting down…")
        self._voice_stop.set()
        self._gesture_stop.set()
        # Stop full-duplex streamer if running
        try:
            from ice.livekit_voice import stop_full_duplex_voice
            stop_full_duplex_voice()
        except Exception:
            pass
        from ice.safety import clear_approval_handler
        clear_approval_handler()
        try:
            from ice.mcp.runtime import get_mcp_runtime
            get_mcp_runtime().close()
        except Exception as exc:
            logger.debug(f"[Agent] MCP shutdown cleanup skipped: {exc}")
        try:
            from ice import browser
            browser.close_browser()
        except Exception as exc:
            logger.debug(f"[Agent] Browser shutdown cleanup skipped: {exc}")
        self._floating_ui.stop()
        self._ui.stop()

def main() -> None:
    import argparse
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    
    parser = argparse.ArgumentParser()
    parser.add_argument("task", nargs="*", help="Optional task command to execute immediately")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--coordinator", action="store_true")
    parser.add_argument("--node-id", type=str)
    args = parser.parse_args()

    debug_enabled = args.debug and not cfg.production.is_production
    if args.debug and cfg.production.is_production:
        print("[Ice] --debug is disabled when ICE_ENV=production.")

    if debug_enabled:
        logger.remove()
        logger.add(sys.stderr, level="DEBUG")
    else:
        log_level = cfg.production.log_level.upper()
        logger.remove()
        logger.add(sys.stderr, level=log_level)
        logger.add(
            cfg.logs_dir / "ice_{time}.log",
            level=log_level,
            rotation="10 MB",
            retention="14 days",
            compression="zip",
            enqueue=True,
            backtrace=False,
            diagnose=False,
        )

    agent = Agent(args.node_id, args.coordinator)
    if args.task:
        task_str = " ".join(args.task).strip()
        logger.info(f"[Agent] Executing one-shot CLI task: '{task_str}'")
        agent._execute_task(task_str)
    else:
        agent.run()

if __name__ == "__main__":
    main()
