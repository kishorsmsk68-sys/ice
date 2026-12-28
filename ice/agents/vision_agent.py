"""
ice/agents/vision_agent.py
──────────────────────────
Specialist Vision Agent.

Responsibilities:
  - Captures the current screen
  - Runs OmniParser (YOLO11) to detect UI elements
  - Runs OCR to extract text from each element box
  - Updates WorldState with detected elements + OCR text
  - Annotates the screenshot with numbered boxes for the Reasoning Agent

This is the ONLY module that calls OmniParser and OCR. All other agents
receive pre-processed element data from WorldState.
"""

from __future__ import annotations

from typing import Any, Optional

from loguru import logger
from PIL import Image

import ice.capture as capture
import ice.ocr as ocr_mod
from ice.omniparser import get_parser
from ice.world_model import WorldState, UIElement
from ice.config import cfg

# Phase 10: Vision Enhancement — settle, temporal, scene graph
try:
    from ice.settle import wait_for_ui_stable
    from ice.temporal_vision import get_temporal
    from ice.scene_graph import build_scene_graph
    _PHASE10_VISION = True
except ImportError:
    _PHASE10_VISION = False


class VisionAgent:
    """
    Handles all perception: screenshot → YOLO detection → OCR → WorldState update.
    """

    def __init__(self, vision_net: Any | None = None) -> None:
        self._parser = None  # Lazy-loaded
        self._vision_net = vision_net
        self._vision_net_configured = vision_net is not None
        self._vision_net_unavailable = False
        self.last_screenshot: Optional[Image.Image] = None

    def _get_parser(self):
        if self._parser is None:
            self._parser = get_parser()
        return self._parser

    def _get_vision_net(self) -> Any | None:
        """Return a validated learned refiner, never a randomly initialized net."""
        if self._vision_net_unavailable or not cfg.vision_net.enabled:
            return None
        if self._vision_net is None:
            try:
                from ice.vision_net import get_net
                self._vision_net = get_net()
            except Exception as exc:
                self._vision_net_unavailable = True
                logger.warning(f"[VisionAgent] VisionNet import failed; using OmniParser only: {exc}")
                return None
        if cfg.vision_net.use_dual_encoder:
            self._vision_net_unavailable = True
            logger.error(
                "[VisionAgent] Dual-encoder refinement is disabled until a jointly trained "
                "SigLIP/DINO checkpoint format is available; using OmniParser only."
            )
            return None
        if not self._vision_net_configured:
            self._vision_net_configured = True
            if not self._vision_net.configure_production(cfg.vision_net.checkpoint_path):
                self._vision_net_unavailable = True
                return None
        return self._vision_net if getattr(self._vision_net, "is_production_ready", True) else None

    def _enrich_elements(self, screenshot: Image.Image, elements: list[dict]) -> list[dict]:
        net = self._get_vision_net()
        if net is None:
            return elements
        try:
            return net.enrich_element_dicts(
                screenshot,
                elements,
                max_elements=cfg.vision_net.max_elements,
                max_latency_ms=cfg.vision_net.max_latency_ms,
            )
        except Exception as exc:
            logger.warning(f"[VisionAgent] VisionNet refinement failed; using OmniParser output: {exc}")
            return elements

    def perceive(
        self,
        world_state: WorldState,
        label: str = "vision",
    ) -> tuple[Image.Image, list[dict]]:
        """
        Capture screen, run OmniParser + OCR, update WorldState.

        Returns:
            (annotated_screenshot, raw_elements_list)
            The annotated screenshot has numbered boxes drawn on it for the LLM.
        """
        # Phase 10: Wait for UI to settle before capturing
        if _PHASE10_VISION:
            try:
                screenshot = wait_for_ui_stable(timeout=5.0, threshold=0.015, label=label)
            except Exception:
                screenshot = capture.grab(label=label)
        else:
            screenshot = capture.grab(label=label)

        self.last_screenshot = screenshot
        world_state.frame_history.append(screenshot)

        # 2. Run OmniParser (YOLO11 + OpenCV)
        try:
            parser = self._get_parser()
            annotated, elements = parser.parse(screenshot)
            elements = self._enrich_elements(screenshot, elements)
            logger.debug(f"[VisionAgent] Detected {len(elements)} elements.")
        except Exception as e:
            logger.error(f"[VisionAgent] OmniParser failed: {e}. Using empty elements.")
            annotated = screenshot
            elements = []

        # 3. Run OCR on full screenshot for page-level text
        try:
            full_ocr_text = ocr_mod.extract_text(screenshot)
            world_state.update_ocr(full_ocr_text)
        except Exception as e:
            logger.debug(f"[VisionAgent] OCR failed: {e}")
            full_ocr_text = ""

        # 4. Update WorldState
        world_state.update_from_omniparser(elements)

        # Phase 10: Push frame to temporal ring buffer + build scene graph
        if _PHASE10_VISION:
            try:
                temporal = get_temporal()
                event = getattr(world_state, "_last_action_name", "idle")
                temporal.push(screenshot, ocr_text=full_ocr_text, event=event)

                sw = getattr(screenshot, "width", 1920)
                sh = getattr(screenshot, "height", 1080)
                scene = build_scene_graph(elements, full_ocr_text, sw, sh)
                world_state.scene_graph = scene  # store for ReasoningAgent
                if scene.loading:
                    logger.info("[VisionAgent] ⏳ UI is loading — settle check triggered")
                logger.debug(f"[VisionAgent] Temporal: {temporal.summarize_for_llm()}")
            except Exception as _p10_exc:
                logger.debug(f"[VisionAgent] Phase 10 vision enhancement error (non-fatal): {_p10_exc}")

        return annotated, elements

    def grab_raw(self, label: str = "raw") -> Image.Image:
        """Capture a raw screenshot without parsing (for Monitor, Verifier, etc.)."""
        img = capture.grab(label=label)
        self.last_screenshot = img
        return img

    def quick_context(self, world_state: WorldState) -> dict[str, str]:
        """Fast (<5ms) foreground OS window check without running YOLO/OCR."""
        try:
            from ice.window_context import get_active_window
            win = get_active_window()
            if win:
                world_state.update_from_window_context(win)
                return {
                    "app_name": getattr(win, "app_name", "unknown") or "unknown",
                    "title": getattr(win, "title", "unknown") or "unknown",
                }
        except Exception as exc:
            logger.debug(f"[VisionAgent] quick_context note: {exc}")
        return {
            "app_name": getattr(world_state, "active_app", "unknown"),
            "title": getattr(world_state, "active_window_title", "unknown"),
        }
