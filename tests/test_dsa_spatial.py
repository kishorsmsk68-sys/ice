"""
tests/test_dsa_spatial.py
─────────────────────────
Sandbox verification & benchmark for 2D Spatial Index & Inverted Token Index.
"""

import math
import random
import time
from dataclasses import dataclass
from ice.spatial_index import SpatialIndex, TokenIndex
from ice.world_model import UIElement, WorldState


@dataclass
class DummyElement:
    element_id: int
    x: int
    y: int
    w: int
    h: int
    label: str
    text: str = ""
    element_type: str = "button"


def test_point_query():
    idx = SpatialIndex(cell_size=64)
    e1 = DummyElement(1, 100, 100, 200, 50, "Button 1")
    e2 = DummyElement(2, 500, 500, 100, 100, "Button 2")
    idx.build([e1, e2])

    # Inside e1
    found = idx.query_point(150, 120)
    assert found is not None and found.element_id == 1

    # Inside e2
    found2 = idx.query_point(550, 550)
    assert found2 is not None and found2.element_id == 2

    # In empty space
    assert idx.query_point(0, 0) is None
    print("test_point_query PASSED")


def test_innermost_containment():
    """When a child button is nested inside a panel, the smaller child must be returned."""
    idx = SpatialIndex(cell_size=64)
    panel = DummyElement(1, 100, 100, 400, 400, "Panel")       # Area = 160,000
    button = DummyElement(2, 200, 200, 80, 30, "Submit Button") # Area = 2,400
    idx.build([panel, button])

    found = idx.query_point(220, 215)
    assert found is not None and found.element_id == 2
    print("test_innermost_containment PASSED")


def test_directional_ray_search():
    """Verify cardinal direction queries ('right', 'left', 'above', 'below')."""
    idx = SpatialIndex(cell_size=64)
    username = DummyElement(1, 100, 100, 120, 30, "Username Label")
    input_box = DummyElement(2, 250, 100, 200, 30, "Username Input") # To the right
    password = DummyElement(3, 100, 200, 120, 30, "Password Label") # Below
    cancel_btn = DummyElement(4, 50, 100, 40, 30, "Cancel")        # To the left

    idx.build([username, input_box, password, cancel_btn])

    # Right of username -> input_box
    right_neighbor = idx.query_directional(username, "right")
    assert right_neighbor is not None and right_neighbor.element_id == 2

    # Below username -> password
    below_neighbor = idx.query_directional(username, "below")
    assert below_neighbor is not None and below_neighbor.element_id == 3

    # Left of username -> cancel_btn
    left_neighbor = idx.query_directional(username, "left")
    assert left_neighbor is not None and left_neighbor.element_id == 4

    # Above username -> None
    assert idx.query_directional(username, "above") is None
    print("test_directional_ray_search PASSED")


def test_knn_query():
    idx = SpatialIndex(cell_size=64)
    elements = [
        DummyElement(1, 100, 100, 50, 50, "E1"),
        DummyElement(2, 200, 200, 50, 50, "E2"),
        DummyElement(3, 500, 500, 50, 50, "E3"),
    ]
    idx.build(elements)

    nearest = idx.query_knn(110, 110, k=1)
    assert len(nearest) == 1 and nearest[0].element_id == 1

    two_nearest = idx.query_knn(110, 110, k=2)
    assert [e.element_id for e in two_nearest] == [1, 2]
    print("test_knn_query PASSED")


def test_inverted_token_and_fuzzy():
    t_idx = TokenIndex()
    elements = [
        DummyElement(1, 0, 0, 10, 10, "WhatsApp Web", text="Recent Chats"),
        DummyElement(2, 0, 0, 10, 10, "Google Chrome", text="New Tab"),
        DummyElement(3, 0, 0, 10, 10, "File Explorer", text="Documents and Downloads"),
    ]
    t_idx.build(elements)

    # Exact token search
    exact = t_idx.search_exact("whatsapp")
    assert len(exact) == 1 and exact[0].element_id == 1

    # Exact multi-token search
    exact_multi = t_idx.search_exact("recent chats")
    assert len(exact_multi) >= 1 and exact_multi[0].element_id == 1

    # Fuzzy search with typo: 'whatapp' -> 'whatsapp' (Levenshtein distance = 1)
    fuzzy = t_idx.search_fuzzy("whatapp", max_distance=1)
    assert len(fuzzy) == 1 and fuzzy[0].element_id == 1
    print("test_inverted_token_and_fuzzy PASSED")


def benchmark_spatial_index_1000_elements():
    """Benchmark: 1,000 synthetic elements, comparing spatial grid against linear scan."""
    random.seed(42)
    elements = []
    for i in range(1000):
        elements.append(
            DummyElement(
                element_id=i,
                x=random.randint(0, 1920 - 100),
                y=random.randint(0, 1080 - 50),
                w=random.randint(20, 150),
                h=random.randint(20, 60),
                label=f"Element_{i}",
            )
        )

    idx = SpatialIndex(cell_size=64)
    t_build_start = time.perf_counter()
    idx.build(elements)
    t_build_ms = (time.perf_counter() - t_build_start) * 1000

    # 500 random point queries
    queries = [(random.randint(0, 1920), random.randint(0, 1080)) for _ in range(500)]

    # 1. Spatial Index
    t0 = time.perf_counter()
    grid_results = [idx.query_point(qx, qy) for qx, qy in queries]
    t_grid_ms = (time.perf_counter() - t0) * 1000

    # 2. Linear Scan Ground Truth
    def linear_point(qx, qy):
        matching = [el for el in elements if el.x <= qx <= el.x + el.w and el.y <= qy <= el.y + el.h]
        return min(matching, key=lambda el: el.w * el.h) if matching else None

    t1 = time.perf_counter()
    linear_results = [linear_point(qx, qy) for qx, qy in queries]
    t_linear_ms = (time.perf_counter() - t1) * 1000

    # Verify identical output
    for g, l in zip(grid_results, linear_results):
        g_id = g.element_id if g else None
        l_id = l.element_id if l else None
        assert g_id == l_id, f"Discrepancy: grid={g_id}, linear={l_id}"

    speedup = t_linear_ms / max(1e-6, t_grid_ms)
    print(f"BENCHMARK RESULTS (1000 elements, 500 queries):")
    print(f"  Build time:    {t_build_ms:.2f}ms")
    print(f"  Spatial Grid:  {t_grid_ms:.2f}ms ({t_grid_ms/500*1000:.2f} µs/query)")
    print(f"  Linear Scan:   {t_linear_ms:.2f}ms ({t_linear_ms/500*1000:.2f} µs/query)")
    print(f"  Speedup:       {speedup:.1f}x FASTER than linear scan")
    assert speedup > 3.0


if __name__ == "__main__":
    test_point_query()
    test_innermost_containment()
    test_directional_ray_search()
    test_knn_query()
    test_inverted_token_and_fuzzy()
    benchmark_spatial_index_1000_elements()
    print("ALL DSA SPATIAL TESTS PASSED!")
