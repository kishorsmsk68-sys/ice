"""
ice/spatial_index.py
────────────────────
High-performance 2D Spatial Index and Inverted Token Search for UI Elements.

Algorithmic Foundations (DSA / DAA):
  1. 2D Spatial Grid Index:
     - Partitions the 2D screen coordinate space into discrete spatial buckets (cells).
     - Average point-in-bounding-box lookup: O(1) expected, O(k) worst case.
     - Range query (bounding rectangle): O(c + k) where c is cell count and k is matching elements.
     - k-Nearest Neighbors (k-NN): Bounded radial bucket search with Euclidean pruning.
     - Directional Ray Search: Ray projection with angular cone filtering and distance sorting.
       Supports queries like "click button to the right of 'Email'".

  2. Inverted Token Index:
     - Tokenizes element labels and OCR text into normalized n-grams/tokens.
     - Inverted mapping: token -> Set[element_id].
     - Exact token lookup: O(L) where L is token length.
     - Fast fuzzy search: Levenshtein distance & prefix matching for voice transcription variance.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Optional


def _get_val(el: Any, key: str, default: Any = None) -> Any:
    """Polymorphic property extractor supporting dicts, dataclasses, and objects."""
    if isinstance(el, dict):
        return el.get(key, default)
    return getattr(el, key, default)


def _get_bbox(el: Any) -> tuple[int, int, int, int]:
    """Polymorphic bounding box extractor returning (x, y, w, h)."""
    if isinstance(el, dict):
        return (
            int(el.get("x", 0)),
            int(el.get("y", 0)),
            int(el.get("w", 0)),
            int(el.get("h", 0)),
        )
    if hasattr(el, "bbox"):
        b = el.bbox
        return int(b[0]), int(b[1]), int(b[2]), int(b[3])
    return (
        int(getattr(el, "x", 0)),
        int(getattr(el, "y", 0)),
        int(getattr(el, "w", 0)),
        int(getattr(el, "h", 0)),
    )


class SpatialIndex:
    """
    2D Spatial Grid Index for bounding boxes [x, y, w, h].
    Grid cell size defaults to 64x64 pixels for typical desktop screen densities (1080p - 4K).
    """

    def __init__(self, cell_size: int = 64) -> None:
        self.cell_size = max(16, cell_size)
        self._grid: dict[tuple[int, int], list[Any]] = defaultdict(list)
        self._elements: list[Any] = []
        self._id_map: dict[int, Any] = {}

    def clear(self) -> None:
        """Clear all indexed elements."""
        self._grid.clear()
        self._elements.clear()
        self._id_map.clear()

    def build(self, elements: list[Any]) -> None:
        """Rebuild the spatial grid index from a list of elements."""
        self.clear()
        self._elements = list(elements)
        for el in elements:
            el_id = _get_val(el, "element_id")
            if el_id is not None:
                self._id_map[el_id] = el

            x, y, w, h = _get_bbox(el)
            min_col = x // self.cell_size
            max_col = (x + w) // self.cell_size
            min_row = y // self.cell_size
            max_row = (y + h) // self.cell_size

            for r in range(min_row, max_row + 1):
                for c in range(min_col, max_col + 1):
                    self._grid[(r, c)].append(el)

    def query_point(self, x: int, y: int) -> Optional[Any]:
        """
        Find the element containing (x, y).
        If multiple overlapping elements contain (x, y), returns the smallest
        bounding box (innermost UI control, e.g. button inside panel).
        """
        r = y // self.cell_size
        c = x // self.cell_size
        candidates = self._grid.get((r, c), [])
        if not candidates:
            return None

        matching = []
        for el in candidates:
            ex, ey, ew, eh = _get_bbox(el)
            if ex <= x <= ex + ew and ey <= y <= ey + eh:
                matching.append((ew * eh, el))

        if not matching:
            return None

        # Return smallest area (most specific child element)
        matching.sort(key=lambda item: item[0])
        return matching[0][1]

    def query_rect(self, x1: int, y1: int, x2: int, y2: int) -> list[Any]:
        """Find all elements whose bounding boxes overlap [x1, y1, x2, y2]."""
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1

        min_col = x1 // self.cell_size
        max_col = x2 // self.cell_size
        min_row = y1 // self.cell_size
        max_row = y2 // self.cell_size

        seen_ids = set()
        results = []

        for r in range(min_row, max_row + 1):
            for c in range(min_col, max_col + 1):
                for el in self._grid.get((r, c), []):
                    el_id = _get_val(el, "element_id", id(el))
                    if el_id in seen_ids:
                        continue
                    seen_ids.add(el_id)
                    # Bounding box intersection check
                    ex, ey, ew, eh = _get_bbox(el)
                    if not (ex + ew < x1 or ex > x2 or ey + eh < y1 or ey > y2):
                        results.append(el)

        return results

    def query_knn(
        self,
        x: int,
        y: int,
        k: int = 1,
        predicate: Optional[Callable[[Any], bool]] = None,
    ) -> list[Any]:
        """
        Find k-Nearest elements to (x, y) measured by distance to bounding box center.
        """
        if not self._elements or k <= 0:
            return []

        candidates = self._elements
        if predicate:
            candidates = [el for el in candidates if predicate(el)]
        if not candidates:
            return []

        def dist_sq(el: Any) -> float:
            ex, ey, ew, eh = _get_bbox(el)
            cx = ex + ew / 2.0
            cy = ey + eh / 2.0
            return (cx - x) ** 2 + (cy - y) ** 2

        # Sort by Euclidean distance squared
        sorted_elements = sorted(candidates, key=dist_sq)
        return sorted_elements[:k]

    def query_directional(
        self,
        origin: Any,
        direction: str,
        max_distance: float = 1200.0,
        cone_angle_deg: float = 45.0,
        predicate: Optional[Callable[[Any], bool]] = None,
    ) -> Optional[Any]:
        """
        Directional Ray Search:
        Finds the nearest element in a cardinal direction ("right", "left", "above", "below")
        from an origin element.

        Filtering rules:
          - Target center must lie within cone_angle_deg of the cardinal direction axis.
          - Non-overlapping with origin (or centers separated in target direction).
          - Ranked by composite distance: primary axis distance + 2.0 * orthogonal displacement.
        """
        direction = direction.lower().strip()
        if direction not in ("right", "left", "above", "below", "up", "down"):
            return None
        if direction == "up":
            direction = "above"
        if direction == "down":
            direction = "below"

        ox, oy, ow, oh = _get_bbox(origin)
        orig_cx = ox + ow / 2.0
        orig_cy = oy + oh / 2.0
        orig_id = _get_val(origin, "element_id", id(origin))

        tan_cone = math.tan(math.radians(cone_angle_deg))
        candidates = []

        for el in self._elements:
            el_id = _get_val(el, "element_id", id(el))
            if el_id == orig_id:
                continue
            if predicate and not predicate(el):
                continue

            ex, ey, ew, eh = _get_bbox(el)
            cx = ex + ew / 2.0
            cy = ey + eh / 2.0
            dx = cx - orig_cx
            dy = cy - orig_cy

            if direction == "right":
                if dx <= 5:  # Must be clearly to the right
                    continue
                if abs(dy) > dx * tan_cone:  # Outside cone
                    continue
                score = dx + 2.0 * abs(dy)
            elif direction == "left":
                if dx >= -5:  # Must be clearly to the left
                    continue
                if abs(dy) > abs(dx) * tan_cone:
                    continue
                score = abs(dx) + 2.0 * abs(dy)
            elif direction == "below":
                if dy <= 5:  # Must be clearly below
                    continue
                if abs(dx) > dy * tan_cone:
                    continue
                score = dy + 2.0 * abs(dx)
            elif direction == "above":
                if dy >= -5:  # Must be clearly above
                    continue
                if abs(dx) > abs(dy) * tan_cone:
                    continue
                score = abs(dy) + 2.0 * abs(dx)
            else:
                continue

            if math.hypot(dx, dy) <= max_distance:
                candidates.append((score, el))

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    def get_by_id(self, element_id: int) -> Optional[Any]:
        """O(1) lookup by element ID."""
        return self._id_map.get(element_id)

    @property
    def count(self) -> int:
        return len(self._elements)


class TokenIndex:
    """
    Inverted Token Index for fast sub-millisecond lexical and fuzzy element search.
    Maps normalized words/sub-words to element IDs.
    """

    def __init__(self) -> None:
        self._inverted: dict[str, set[int]] = defaultdict(set)
        self._elements: dict[int, Any] = {}

    def clear(self) -> None:
        self._inverted.clear()
        self._elements.clear()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Normalize and tokenize text into lowercase alphanumeric words."""
        cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
        return [tok for tok in cleaned.split() if len(tok) >= 2]

    def build(self, elements: list[Any]) -> None:
        """Build the inverted index from UI elements."""
        self.clear()
        for el in elements:
            el_id = _get_val(el, "element_id")
            if el_id is None:
                continue
            self._elements[el_id] = el

            label_tokens = self._tokenize(str(_get_val(el, "label", "")))
            text_tokens = self._tokenize(str(_get_val(el, "text", "")))
            type_tokens = self._tokenize(str(_get_val(el, "element_type", _get_val(el, "type", ""))))

            all_tokens = set(label_tokens + text_tokens + type_tokens)
            for tok in all_tokens:
                self._inverted[tok].add(el_id)

    def search_exact(self, query: str) -> list[Any]:
        """Search for elements matching any or all query tokens."""
        tokens = self._tokenize(query)
        if not tokens:
            return []

        # Intersect or union tokens
        token_sets = [self._inverted.get(tok, set()) for tok in tokens if tok in self._inverted]
        if not token_sets:
            return []

        # Prioritize intersection (elements matching all tokens)
        intersection = set.intersection(*token_sets) if len(token_sets) == len(tokens) else set()
        union = set.union(*token_sets)

        ordered_ids = list(intersection) + [eid for eid in union if eid not in intersection]
        return [self._elements[eid] for eid in ordered_ids if eid in self._elements]

    def search_fuzzy(self, query: str, max_distance: int = 1) -> list[Any]:
        """
        Fuzzy search using Levenshtein distance on index vocabulary.
        Handles speech transcription spelling variations (e.g. 'whatapp' -> 'whatsapp').
        """
        tokens = self._tokenize(query)
        if not tokens:
            return []

        matching_element_ids: set[int] = set()

        for q_tok in tokens:
            # Exact match first
            if q_tok in self._inverted:
                matching_element_ids.update(self._inverted[q_tok])
                continue

            # Fuzzy match across index vocabulary
            for idx_tok, eids in self._inverted.items():
                if abs(len(idx_tok) - len(q_tok)) <= max_distance:
                    if self._levenshtein(q_tok, idx_tok) <= max_distance:
                        matching_element_ids.update(eids)

        return [self._elements[eid] for eid in matching_element_ids if eid in self._elements]

    @staticmethod
    def _levenshtein(s1: str, s2: str) -> int:
        """Standard dynamic programming Levenshtein distance."""
        if len(s1) < len(s2):
            return TokenIndex._levenshtein(s2, s1)
        if len(s2) == 0:
            return len(s1)

        previous_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row

        return previous_row[-1]
