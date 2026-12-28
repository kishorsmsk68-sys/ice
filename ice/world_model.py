"""
ice/world_model.py
──────────────────
Shared World State — the central memory bus for Ice AI.

Every agent (Vision, Reasoning, Executor, Verifier, Critic) reads from
and writes to this single shared object. This eliminates the "amnesia"
problem where the agent reasons from scratch on every step.

The WorldState tracks:
  - OS Layer:     Which app is active, open windows, dialogs
  - Page Layer:   Current URL, page type (login/form/media/dashboard)
  - UI Layer:     Detected elements, OCR text, clipboard contents
  - Agent Layer:  Current goal, plan, completed/failed steps
  - Temporal:     Last N frames for motion/loading detection
"""

from __future__ import annotations

import time
import json
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from loguru import logger

from ice.spatial_index import SpatialIndex, TokenIndex


# ── Element confidence thresholds ────────────────────────────────────────────

CONFIDENCE_ESCALATE_VISION = 0.55   # Below this → force VLM vision
CONFIDENCE_ASK_HUMAN       = 0.30   # Below this → ask user for help


# ── UI Element ────────────────────────────────────────────────────────────────

@dataclass
class UIElement:
    """A detected UI element from OmniParser/YOLO."""
    element_id: int
    label: str
    x: int
    y: int
    w: int
    h: int
    confidence: float = 1.0
    text: str = ""          # OCR text inside the bounding box
    element_type: str = ""  # "button", "input", "link", "image", "text", "unknown"

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    def to_dict(self) -> dict:
        return {
            "element_id": self.element_id,
            "label": self.label,
            "x": self.x, "y": self.y, "w": self.w, "h": self.h,
            "confidence": self.confidence,
            "text": self.text,
            "type": self.element_type,
        }


# ── DAG Task Model ────────────────────────────────────────────────────────────

class TaskState(Enum):
    PENDING = "pending"
    READY = "ready"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class TaskNode:
    """A single sub-goal node in the DAG plan."""
    id: str
    action: str
    depends_on: list[str] = field(default_factory=list)
    state: TaskState = TaskState.PENDING
    assigned_to: str = "generalist"
    is_background: bool = False
    metadata: dict = field(default_factory=dict)  # e.g., expect_ocr, expect_window, etc.


# ── Completed Step Record ─────────────────────────────────────────────────────

@dataclass
class StepRecord:
    """A record of one completed agent step."""
    step_number: int
    subgoal: str
    action: str
    params: dict
    thought: str
    success: bool
    verify_success: bool
    confidence: float
    timestamp: float = field(default_factory=time.time)


# ── Main World State ──────────────────────────────────────────────────────────

@dataclass
# ── Canonical WFC Engine Graph Structures ──────────────────────────────────────

@dataclass
class WorldEntity:
    """Discrete entity in the operating system environment."""
    entity_id: str
    entity_type: str                  # "host" | "process" | "window" | "browser_tab" | "modal" | "file" | "element"
    label: str
    attributes: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class WorldEdge:
    """Attributed directed relationship between two world entities."""
    source_id: str
    target_id: str
    relation: str                     # "RUNS" | "HAS_TAB" | "BLOCKED_BY_MODAL" | "CONTAINS" | "WRITES_TO"
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class WorldFact:
    """Attributed world assertion with strict epistemic status and provenance."""
    key: str
    value: Any
    source: str                       # "UIA" | "DOM" | "PROCESS" | "VISION_OCR" | "FILESYSTEM" | "NETWORK"
    timestamp: float = field(default_factory=time.time)
    confidence: float = 1.0           # 0.0 to 1.0 calibrated confidence
    epistemic_status: str = "OBSERVED" # "OBSERVED" | "INFERRED" | "PREDICTED"
    evidence_id: str | None = None


@dataclass
class WorldState:
    """
    Shared state object updated continuously by all agents.
    Passed by reference — mutations are visible across all components.
    """

    # ── OS Layer ─────────────────────────────────────────────────────────
    active_app: str = "unknown"
    active_window_title: str = "unknown"
    open_windows: list[str] = field(default_factory=list)
    ui_elements: list[UIElement] = field(default_factory=list)
    recent_commands: deque[str] = field(default_factory=lambda: deque(maxlen=5))

    # ── Page Layer ───────────────────────────────────────────────────────
    current_url: str = ""                 # Active browser URL
    current_page_type: str = "unknown"   # "login", "form", "media", "dashboard", "unknown"

    # ── UI Layer ─────────────────────────────────────────────────────────
    detected_elements: list[UIElement] = field(default_factory=list)
    _spatial_index: SpatialIndex = field(default_factory=SpatialIndex, repr=False)
    _token_index: TokenIndex = field(default_factory=TokenIndex, repr=False)
    last_ocr_text: str = ""              # Full OCR text of current screen
    open_dialogs: list[str] = field(default_factory=list)
    clipboard_contents: str = ""

    # ── Agent Layer ──────────────────────────────────────────────────────
    current_goal: str = ""               # The top-level user request
    task_graph: dict[str, TaskNode] = field(default_factory=dict)
    completed_steps: list[StepRecord] = field(default_factory=list)
    failed_steps: list[StepRecord] = field(default_factory=list)
    last_action: dict = field(default_factory=dict)
    last_action_success: bool = True
    last_service_result: dict = field(default_factory=dict)
    calendar_reported: bool = False
    email_reported: bool = False
    confidence_last_action: float = 1.0
    # Multi-modal confidence breakdown (Section 4.9): ocr / vlm / history / composite
    confidence_matrix: dict = field(default_factory=lambda: {"ocr": 1.0, "vlm": 1.0, "history": 1.0, "composite": 1.0})

    # ── Temporal Layer ───────────────────────────────────────────────────
    # Last 5 frames for loading/animation detection
    frame_history: deque = field(default_factory=lambda: deque(maxlen=5))

    # ── Screen Capture & Power Optimization Layer ────────────────────────
    is_idle: bool = True                 # True when no active task is running
    is_audio_turn: bool = False          # True during pure audio/conversation turn
    screen_capture_enabled: bool = True  # Master enable switch
    screen_capture_paused: bool = False  # Dynamic pause flag
    screen_capture_fps: float = 1.0      # Target screen capture frequency
    last_screen_capture_time: float = 0.0 # Timestamp of most recent grab

    # ── Canonical WFC Graph Layer (Part 4 Engine) ────────────────────────
    entities: dict[str, WorldEntity] = field(default_factory=dict)
    edges: list[WorldEdge] = field(default_factory=list)
    facts: dict[str, WorldFact] = field(default_factory=dict)
    graph_version: int = 1



    # ── Meta ─────────────────────────────────────────────────────────────
    session_start: float = field(default_factory=time.time)
    total_steps: int = 0
    trap_detected: bool = False
    trap_type: str = ""
    last_safety_approval_required: bool = False
    last_safety_approval_granted: bool = False
    safety_blocked_actions: int = 0
    recovery_attempts: int = 0
    recovered_steps: int = 0
    last_recovery_strategy: str = ""
    last_tool_used: str = "pyautogui"   # Which tool executed the last action
    last_speech: str = ""                # Last speech message uttered to user
    team_trace: list[str] = field(default_factory=list)  # Internal agent teamwork traces

    # ── Face Recognition Layer ────────────────────────────────────────────
    current_user: Optional[str] = None   # Name of physically present user (from camera)
    current_user_confidence: float = 0.0  # Face recognition confidence score
    camera_objects: list[dict[str, Any]] = field(default_factory=list)
    camera_objects_updated_at: float = 0.0

    def update_camera_objects(self, objects: list[dict[str, Any]]) -> None:
        """Store the latest compact object detections from the shared camera."""
        self.camera_objects = objects[:20]
        self.camera_objects_updated_at = time.time()

    def record_fact(self, key: str, value: Any, source: str = "OBSERVED", confidence: float = 1.0, epistemic_status: str = "OBSERVED", evidence_id: str | None = None) -> None:
        """Record an attributed fact with provenance into the canonical World Model."""
        self.facts[key] = WorldFact(
            key=key, value=value, source=source,
            confidence=confidence, epistemic_status=epistemic_status,
            evidence_id=evidence_id
        )
        self.graph_version += 1

    def add_entity(self, entity_id: str, entity_type: str, label: str, attributes: dict[str, Any] | None = None) -> WorldEntity:
        """Register a discrete OS or application entity in the World Model graph."""
        e = WorldEntity(entity_id=entity_id, entity_type=entity_type, label=label, attributes=attributes or {})
        self.entities[entity_id] = e
        self.graph_version += 1
        return e

    def add_edge(self, source_id: str, target_id: str, relation: str, attributes: dict[str, Any] | None = None) -> None:
        """Register a directed relational edge between two world entities."""
        self.edges.append(WorldEdge(source_id=source_id, target_id=target_id, relation=relation, attributes=attributes or {}))
        self.graph_version += 1


    def update_from_window_context(self, ctx: Any) -> None:
        """Update OS-layer fields from window_context.get_active_window()."""
        if not ctx:
            return
        self.active_window_title = getattr(ctx, "title", self.active_window_title)
        
        # Depending on how WindowContext is defined, the app name might be 'app_name' or 'app'
        app = getattr(ctx, "app_name", getattr(ctx, "app", self.active_app))
        if app:
            self.active_app = app.lower()
            
        self.open_windows = getattr(ctx, "open_windows", self.open_windows)
        
        # Extract URL if browser is active
        if self.active_app in ("chrome", "msedge", "firefox", "brave", "edge"):
            self.current_url = getattr(ctx, "url", self.current_url)

    def update_from_omniparser(self, elements: list[dict]) -> None:
        """Update UI layer from OmniParser detected elements and rebuild spatial indices."""
        self.detected_elements = [
            UIElement(
                element_id=e.get("element_id", i),
                label=e.get("label", ""),
                x=e.get("x", 0), y=e.get("y", 0),
                w=e.get("w", 0), h=e.get("h", 0),
                confidence=e.get("confidence", 1.0),
                text=e.get("text", ""),
                element_type=e.get("type", "unknown"),
            )
            for i, e in enumerate(elements)
        ]
        self._spatial_index.build(self.detected_elements)
        self._token_index.build(self.detected_elements)

    def update_ocr(self, ocr_text: str) -> None:
        """Update OCR text and classify page type from content."""
        self.last_ocr_text = ocr_text
        self.current_page_type = self._classify_page(ocr_text)

    def _classify_page(self, text: str) -> str:
        """Lightweight rule-based page type classifier."""
        t = text.lower()
        if any(k in t for k in ("sign in", "log in", "username", "password", "login")):
            return "login"
        if any(k in t for k in ("search results", "results for", "showing")):
            return "search_results"
        if any(k in t for k in ("youtube", "watch", "subscribe", "views")):
            return "media"
        if any(k in t for k in ("inbox", "compose", "gmail", "mail")):
            return "email"
        if any(k in t for k in ("settings", "preferences", "configuration")):
            return "settings"
        if any(k in t for k in ("checkout", "cart", "payment", "order")):
            return "commerce"
        return "unknown"

    def record_step(
        self,
        subgoal: str,
        action: str,
        params: dict,
        thought: str,
        success: bool,
        verify_success: bool,
        confidence: float,
    ) -> None:
        """Record a completed step into working history."""
        record = StepRecord(
            step_number=self.total_steps,
            subgoal=subgoal,
            action=action,
            params=params,
            thought=thought,
            success=success,
            verify_success=verify_success,
            confidence=confidence,
        )
        self.total_steps += 1
        self.last_action = {"action": action, "params": params}
        self.last_action_success = success
        self.confidence_last_action = confidence

        if success and verify_success:
            self.completed_steps.append(record)
        else:
            self.failed_steps.append(record)

    def get_element(self, element_id: int) -> Optional[UIElement]:
        """Fetch a detected element by its ID (O(1) via spatial index map)."""
        el = self._spatial_index.get_by_id(element_id)
        if el is not None:
            return el
        for item in self.detected_elements:
            if item.element_id == element_id:
                return item
        return None

    def get_element_at(self, x: int, y: int) -> Optional[UIElement]:
        """Find the most specific UIElement containing point (x, y) in O(1) expected time."""
        return self._spatial_index.query_point(x, y)

    def find_elements_in_rect(self, x1: int, y1: int, x2: int, y2: int) -> list[UIElement]:
        """Find all elements within bounding box [x1, y1, x2, y2]."""
        return self._spatial_index.query_rect(x1, y1, x2, y2)

    def find_elements_near(self, x: int, y: int, k: int = 1) -> list[UIElement]:
        """Find k-nearest elements to (x, y)."""
        return self._spatial_index.query_knn(x, y, k=k)

    def find_neighbor(
        self,
        element: UIElement,
        direction: str,
        max_distance: float = 1200.0,
    ) -> Optional[UIElement]:
        """Find adjacent element in a cardinal direction ('right', 'left', 'above', 'below')."""
        return self._spatial_index.query_directional(element, direction, max_distance=max_distance)

    def get_elements_by_text(self, text: str) -> list[UIElement]:
        """Find all elements matching text via inverted index with fallback to linear scan."""
        indexed_results = self._token_index.search_exact(text)
        if indexed_results:
            return indexed_results
        t = text.lower()
        return [el for el in self.detected_elements if t in el.label.lower() or t in el.text.lower()]

    def search_elements_fast(self, query: str, fuzzy: bool = True) -> list[UIElement]:
        """Fast lexical and fuzzy search using Inverted Token Index."""
        if fuzzy:
            return self._token_index.search_fuzzy(query)
        return self._token_index.search_exact(query)

    def summary(self) -> str:
        """Return a compact summary string for LLM prompts."""
        sr = self.last_service_result or {}

        # For email results: surface body and headers as a clearly labelled block
        # SEPARATE from the agent metadata. This prevents the LLM from copying
        # metadata like '| LastAction=mcp_call (✓) | Steps=0' into typed text.
        if "body" in sr or "headers" in sr:
            from_addr = sr.get("headers", {}).get("From", "Unknown")
            subject = sr.get("headers", {}).get("Subject", "No Subject")
            snippet = sr.get("snippet", "")
            body = sr.get("body", snippet)
            body_preview = body[:3000].strip() if body else snippet[:500]
            # Email block is presented separately, clearly delimited
            email_block = (
                f"\n[EMAIL_CONTENT]\n"
                f"From: {from_addr}\n"
                f"Subject: {subject}\n"
                f"Body:\n{body_preview}\n"
                f"[/EMAIL_CONTENT]"
            )
            service_result = f"Email fetched successfully — see EMAIL_CONTENT above."
        else:
            email_block = ""
            service_result = (
                json.dumps(sr, ensure_ascii=True, default=str)[:2000]
                if sr
                else "N/A"
            )

        s = f"App: {self.active_app} | Window: {self.active_window_title}\n"
        if self.current_user:
            s += f"User at camera: {self.current_user} (confidence={self.current_user_confidence:.0%})\n"
        if self.recent_commands:
            s += f"Recent Commands: {', '.join(self.recent_commands)}\n"
        if self.camera_objects:
            labels = ", ".join(str(item.get("label", "object")) for item in self.camera_objects[:8])
            s += f"Camera objects: {labels}\n"
        if self.current_goal:
            s += f"Goal: {self.current_goal}\n"
            pending = sum(1 for n in self.task_graph.values() if n.state == TaskState.PENDING)
            failed = len(self.failed_steps)
            s += f"Pending tasks: {pending}, Failed steps: {failed}\n"
            
        agent_meta = (
            f"Page={self.current_page_type} | "
            f"URL={self.current_url[:60] if self.current_url else 'N/A'} | "
            f"Elements={len(self.detected_elements)} | "
            f"ServiceResult={service_result} | "
            f"LastAction={self.last_action.get('action', 'none')} "
            f"({'✓' if self.last_action_success else '✗'}) | "
            f"Steps={self.total_steps}"
        )
        return s + agent_meta + email_block


    def reset_for_new_task(self, goal: str) -> None:
        """Clear per-task state while keeping session-level knowledge."""
        self.current_goal = goal
        self.task_graph = {}
        self.completed_steps = []
        self.failed_steps = []
        self.last_action = {}
        self.last_action_success = True
        self.last_service_result = {}
        self.calendar_reported = False
        self.email_reported = False
        self.confidence_last_action = 1.0
        self.trap_detected = False
        self.trap_type = ""
        self.last_safety_approval_required = False
        self.last_safety_approval_granted = False
        self.safety_blocked_actions = 0
        self.recovery_attempts = 0
        self.recovered_steps = 0
        self.last_recovery_strategy = ""
        self.last_tool_used = "pyautogui"
        logger.debug(f"[WorldState] Reset for new task: '{goal}'")

    # ── Graph Traversal Helpers ──────────────────────────────────────────

    def has_incomplete_tasks(self) -> bool:
        """Return True if any task in the graph is not completed/failed."""
        if not self.task_graph:
            return False
        return any(
            node.state not in (TaskState.COMPLETED, TaskState.FAILED)
            for node in self.task_graph.values()
        )

    def get_ready_tasks(self) -> list[TaskNode]:
        """Find all PENDING tasks whose dependencies are COMPLETED."""
        ready = []
        for node in self.task_graph.values():
            if node.state == TaskState.PENDING:
                deps_met = True
                for dep_id in node.depends_on:
                    dep_node = self.task_graph.get(dep_id)
                    if not dep_node or dep_node.state != TaskState.COMPLETED:
                        deps_met = False
                        break
                if deps_met:
                    ready.append(node)
        return ready

    def get_in_progress_tasks(self) -> list[TaskNode]:
        """Return tasks currently being executed."""
        return [n for n in self.task_graph.values() if n.state == TaskState.IN_PROGRESS]


# ── Singleton accessor ────────────────────────────────────────────────────────

_world_state: Optional[WorldState] = None


def get_world_state() -> WorldState:
    """Return the global WorldState singleton, creating it if necessary."""
    global _world_state
    if _world_state is None:
        _world_state = WorldState()
        logger.info("[WorldState] Initialized global world state.")
    return _world_state


def reset_world_state() -> WorldState:
    """Force-reset the global WorldState (useful for testing)."""
    global _world_state
    _world_state = WorldState()
    return _world_state
