"""
ice/scene_graph.py
==================
Semantic Scene Graph Builder — structured UI understanding.

Problem solved
--------------
OmniParser gives ICE a flat list of bounding boxes:
  [button at (100,50), text_field at (200,80), icon at (300,60), ...]

The LLM must figure out spatial relationships, which region each element
belongs to, whether buttons are disabled, and which element has focus.
This costs tokens and causes mistakes.

SceneGraph transforms the flat list into a structured map:
  TOOLBAR:  [Back, Forward, Refresh, Address bar, Search]
  MAIN:     [Compose button ★, Inbox list, Sidebar]
  FOOTER:   [Status bar]
  States:   {Compose: focused, Delete: disabled}
  Loading:  False

The LLM receives scene.to_llm_summary() — a compact 5-line description
instead of 40 raw element entries — saving ~600 tokens per prompt.

Usage
-----
    from ice.scene_graph import build_scene_graph, SceneGraph

    elements = omniparser.detect(screenshot)
    ocr_text = ocr.extract_text(screenshot)
    scene = build_scene_graph(elements, ocr_text,
                               screen_w=1920, screen_h=1080)

    # Feed to LLM:
    prompt += scene.to_llm_summary()

    # Check before clicking:
    if scene.loading:
        wait_for_ui_stable()

    # Find specific element:
    send_btn = scene.find("Send")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


# ── Loading keyword detector ──────────────────────────────────────────────────

_LOADING_KW = [
    "loading...", "please wait", "fetching", "processing...",
    "just a moment", "spinner", "preparing", "syncing",
]

_DISABLED_KW = ["disabled", "grayed", "greyed", "inactive", "unavailable"]
_SELECTED_KW = ["selected", "active", "checked", "on", "enabled", "focused"]
_ERROR_KW    = ["error", "failed", "invalid", "required", "incorrect"]

# ── Region boundary fractions of screen height/width ─────────────────────────
_TOOLBAR_Y_FRAC  = 0.10   # top 10% = toolbar / menubar
_FOOTER_Y_FRAC   = 0.90   # bottom 10% = status bar / footer
_SIDEBAR_X_FRAC  = 0.18   # left 18% = sidebar / nav rail
_RIGHT_X_FRAC    = 0.82   # right 18% = right panel


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class SceneGraph:
    """
    Structured representation of the current screen.

    Attributes:
        elements:      Original flat element list (unchanged references).
        regions:       {region_name: [elements]} grouping.
        states:        {elem_id: state_string} — disabled / selected / error / loading.
        relationships: [(id_a, relation, id_b)] spatial pairs.
        loading:       True if a loading indicator is visible in OCR.
        focused_element: The element most likely to have keyboard focus.
    """
    elements:         list[Any]
    regions:          dict[str, list[Any]]       = field(default_factory=dict)
    states:           dict[str, str]             = field(default_factory=dict)
    relationships:    list[tuple[str,str,str]]   = field(default_factory=list)
    loading:          bool                       = False
    focused_element:  Optional[Any]              = None

    # ── Query helpers ─────────────────────────────────────────────────────────

    def find(self, label_fragment: str, case_sensitive: bool = False) -> Optional[Any]:
        """
        Return the first element whose label contains label_fragment.
        Useful for targeted click: scene.find("Send").
        """
        needle = label_fragment if case_sensitive else label_fragment.lower()
        for elem in self.elements:
            lbl = _elem_label(elem)
            haystack = lbl if case_sensitive else lbl.lower()
            if needle in haystack:
                return elem
        return None

    def interactable_elements(self) -> list[Any]:
        """
        Return elements that are interactable (not disabled, not loading).
        Skips elements marked as disabled in states dict.
        """
        disabled_ids = {eid for eid, st in self.states.items() if st == "disabled"}
        result = []
        for elem in self.elements:
            if _elem_id(elem) not in disabled_ids:
                result.append(elem)
        return result

    def region_summary(self) -> str:
        """One-line per region: REGION: label1, label2, ..."""
        lines = []
        for region, elems in self.regions.items():
            labels = [_elem_label(e) for e in elems]
            lines.append(f"[{region.upper()}]: {', '.join(labels[:8])}")
        return "\n".join(lines) if lines else "(no regions detected)"

    def to_llm_summary(self) -> str:
        """
        Compact, token-efficient description for LLM context.
        Keeps under 200 tokens for a typical screen.
        """
        lines = ["=== Screen Layout ==="]
        lines.append(self.region_summary())

        if self.loading:
            lines.append("⚠ UI IS LOADING — wait before clicking")

        if self.focused_element:
            lines.append(f"★ Keyboard focus: {_elem_label(self.focused_element)}")

        notable_states = [
            f"  • {eid}: {st}"
            for eid, st in self.states.items()
            if st in ("disabled", "error", "selected", "loading")
        ]
        if notable_states:
            lines.append("Element states:")
            lines.extend(notable_states[:8])  # cap at 8 to save tokens

        lines.append(f"Total elements: {len(self.elements)}"
                     f" | Interactable: {len(self.interactable_elements())}")
        return "\n".join(lines)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _elem_label(elem: Any) -> str:
    """Extract label string from any element type (UIElement or dict)."""
    if isinstance(elem, dict):
        return str(elem.get("label", elem.get("text", "?")))
    return str(getattr(elem, "label", getattr(elem, "text", "?")))


def _elem_id(elem: Any) -> str:
    """Stable string ID for an element."""
    if isinstance(elem, dict):
        return str(elem.get("id", id(elem)))
    return str(getattr(elem, "id", id(elem)))


def _elem_bbox(elem: Any) -> tuple[int, int, int, int]:
    """Return (x, y, w, h) from any element type."""
    if isinstance(elem, dict):
        bbox = elem.get("bbox", elem.get("box", None))
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            return int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        return (
            int(elem.get("x", 0)),
            int(elem.get("y", 0)),
            int(elem.get("w", 40)),
            int(elem.get("h", 20)),
        )
    bbox = getattr(elem, "bbox", None)
    if bbox and len(bbox) >= 4:
        return int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    return (
        int(getattr(elem, "x", 0)),
        int(getattr(elem, "y", 0)),
        int(getattr(elem, "w", 40)),
        int(getattr(elem, "h", 20)),
    )


def _infer_region(x: int, y: int, screen_w: int, screen_h: int) -> str:
    """Map element position to a named screen region."""
    if y < screen_h * _TOOLBAR_Y_FRAC:
        return "toolbar"
    if y > screen_h * _FOOTER_Y_FRAC:
        return "footer"
    if x < screen_w * _SIDEBAR_X_FRAC:
        return "sidebar"
    if x > screen_w * _RIGHT_X_FRAC:
        return "right_panel"
    return "main"


def _infer_state(label: str) -> str:
    """Classify element state from its label text."""
    low = label.lower()
    if any(k in low for k in _DISABLED_KW):
        return "disabled"
    if any(k in low for k in _ERROR_KW):
        return "error"
    if any(k in low for k in _SELECTED_KW):
        return "selected"
    if any(k in low for k in _LOADING_KW):
        return "loading"
    return "normal"


# ── Main builder ──────────────────────────────────────────────────────────────

def build_scene_graph(
    elements: list[Any],
    ocr_text: str = "",
    screen_w: int = 1920,
    screen_h: int = 1080,
    max_relationships: int = 40,
) -> SceneGraph:
    """
    Build a structured SceneGraph from a flat OmniParser element list.

    Call after every screenshot capture, before feeding context to the LLM.

    Args:
        elements:          List of UIElement objects or dicts from OmniParser.
        ocr_text:          Full OCR text of the screen (for loading detection).
        screen_w:          Screen width in pixels.
        screen_h:          Screen height in pixels.
        max_relationships: Cap on spatial relationship pairs (avoids O(n²) blowup).

    Returns:
        SceneGraph with populated regions, states, relationships.
    """
    graph = SceneGraph(elements=elements)

    # ── 1. Loading detection ──────────────────────────────────────────────────
    ocr_low = ocr_text.lower()
    graph.loading = any(k in ocr_low for k in _LOADING_KW)

    # ── 2. Region assignment + state inference ────────────────────────────────
    focused_candidates: list[tuple[float, Any]] = []

    for elem in elements:
        eid   = _elem_id(elem)
        label = _elem_label(elem)
        x, y, w, h = _elem_bbox(elem)

        region = _infer_region(x, y, screen_w, screen_h)
        graph.regions.setdefault(region, []).append(elem)

        state = _infer_state(label)
        if state != "normal":
            graph.states[eid] = state

        # Focus heuristic: element labelled "focused" or "active",
        # or it's a text_field in the main region
        if "focused" in label.lower() or "active" in label.lower():
            focused_candidates.append((1.0, elem))
        elem_type = getattr(elem, "type", elem.get("type", "") if isinstance(elem, dict) else "")
        if elem_type == "text_field" and region == "main":
            focused_candidates.append((0.5, elem))

    if focused_candidates:
        focused_candidates.sort(key=lambda t: t[0], reverse=True)
        graph.focused_element = focused_candidates[0][1]

    # ── 3. Spatial relationships (O(n²) capped at max_relationships) ──────────
    rel_count = 0
    for i, a in enumerate(elements):
        if rel_count >= max_relationships:
            break
        ax, ay, aw, ah = _elem_bbox(a)
        aid = _elem_id(a)
        for b in elements[i + 1:]:
            if rel_count >= max_relationships:
                break
            bx, by, bw, bh = _elem_bbox(b)
            bid = _elem_id(b)
            # left_of: centre of A is clearly left of centre of B
            if (ax + aw // 2) + 20 < (bx + bw // 2):
                graph.relationships.append((aid, "left_of", bid))
                rel_count += 1
            # above: centre of A is clearly above centre of B
            if (ay + ah // 2) + 20 < (by + bh // 2):
                graph.relationships.append((aid, "above", bid))
                rel_count += 1

    return graph
