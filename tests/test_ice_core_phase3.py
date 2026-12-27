"""Tests for Phase 3 Rust primitives in ice_core: EventBus & SpatialIndex3D."""

from __future__ import annotations

import ice_core


def test_event_bus_publish_poll_and_backpressure():
    bus = ice_core.EventBus(capacity=2)
    assert len(bus) == 0
    assert bus.publish("voice", '{"text":"hi"}') is True
    assert bus.publish("vision", '{"fps":15}') is True
    # Bounded channel rejects overflow without blocking
    assert bus.publish("monitor", '{"drop":true}') is False
    assert len(bus) == 2

    items = bus.poll(max_items=5)
    assert items == [("voice", '{"text":"hi"}'), ("vision", '{"fps":15}')]
    assert len(bus) == 0


def test_spatial_index_3d_overlap_queries():
    idx = ice_core.SpatialIndex3D()
    idx.insert("statue", [-2.0, 0.0, -2.0], [2.0, 12.0, 2.0])
    idx.insert("arch", [-4.0, 0.0, 20.0], [4.0, 7.0, 24.0])
    idx.insert("house_1", [25.0, 0.0, 0.0], [29.0, 5.0, 4.0])
    assert len(idx) == 3

    # Query near statue hits only statue
    assert idx.query_overlaps([-1.0, 1.0, -1.0], [1.0, 3.0, 1.0]) == ["statue"]
    # Query far away returns empty
    assert idx.query_overlaps([80.0, 0.0, 80.0], [85.0, 5.0, 85.0]) == []
    # Query spanning plaza arch hits only arch
    assert idx.query_overlaps([0.0, 0.0, 22.0], [2.0, 3.0, 23.0]) == ["arch"]


def test_frame_diff_ratio_and_luma_contrast_edges():
    prev = bytes([10] * 100)
    curr = bytes([10] * 75 + [200] * 25)
    assert ice_core.frame_diff_ratio(prev, curr, threshold=12) == 0.25
    assert ice_core.frame_diff_ratio(prev, prev, threshold=12) == 0.0

    # 10x10 flat frame -> zero contrast and zero edge density
    flat = bytes([128] * 100)
    mean, std, edges = ice_core.frame_luma_contrast_edges(flat, 10, 10)
    assert mean == 128.0
    assert std == 0.0
    assert edges == 0.0

    # Vertical split (0 left, 255 right) -> high contrast & positive edges
    split = bytes([0 if (i % 10) < 5 else 255 for i in range(100)])
    mean2, std2, edges2 = ice_core.frame_luma_contrast_edges(split, 10, 10)
    assert 120.0 < mean2 < 135.0
    assert std2 > 120.0
    assert edges2 > 20.0
