"""
tests/test_vision_net_production.py
───────────────────────────────────
Sandbox verification & latency benchmark for Self-Sufficient Production VisionNet.
"""

import time
import numpy as np
from PIL import Image, ImageDraw

from ice.vision_net import get_net, ScreenUnderstandingNet, UI_CATEGORIES


def test_vision_net_self_sufficient_ready():
    net = get_net()
    assert net.is_production_ready is True
    print("test_vision_net_self_sufficient_ready PASSED")


def test_perceptual_classification():
    net = ScreenUnderstandingNet()
    net.configure_production()

    # 1. Action Button
    cat, conf = net._classify_perceptual((100, 100, 80, 32), "Submit", text="Save Changes")
    assert cat == "button" and conf >= 0.90

    # 2. Text Input field
    cat, conf = net._classify_perceptual((100, 100, 240, 36), "Input", text="Enter username...")
    assert cat == "text_field" and conf >= 0.90

    # 3. Checkbox
    cat, conf = net._classify_perceptual((100, 100, 20, 20), "checkbox", text="")
    assert cat == "checkbox" and conf >= 0.90

    # 4. Icon
    cat, conf = net._classify_perceptual((100, 100, 48, 48), "icon", text="")
    assert cat == "icon" and conf >= 0.85

    # 5. Dropdown
    cat, conf = net._classify_perceptual((100, 100, 160, 32), "Filter", text="Select country ▾")
    assert cat == "dropdown" and conf >= 0.85

    print("test_perceptual_classification PASSED")


def test_subpixel_moment_refinement():
    """Verify that OpenCV moments snap the click to the actual drawn icon center."""
    net = ScreenUnderstandingNet()

    # Create synthetic image with an offset circle
    img = Image.new("RGB", (300, 300), color="white")
    draw = ImageDraw.Draw(img)
    # Draw dark circle at (160, 160) inside bounding box [100, 100, 100, 100]
    draw.ellipse([145, 145, 175, 175], fill="black")

    img_np = np.array(img)[:, :, ::-1] # BGR
    refined_cx, refined_cy = net._refine_click_centroid(img_np, 100, 100, 100, 100)

    # Center of box is (150, 150), drawn circle center is (160, 160)
    # Moment should pull centroid toward the circle center
    assert abs(refined_cx - 160) <= 2
    assert abs(refined_cy - 160) <= 2
    print("test_subpixel_moment_refinement PASSED")


def test_bounded_latency():
    """Verify end-to-end enrichment executes strictly within <= 150ms budget."""
    net = ScreenUnderstandingNet()
    net.configure_production()

    img = Image.new("RGB", (1920, 1080), color="white")
    elements = [
        {"element_id": i, "x": 100 * (i % 8), "y": 50 * (i // 8), "w": 80, "h": 30, "label": f"Action_{i}", "confidence": 0.95}
        for i in range(8)
    ]

    # Warmup
    net.enrich_element_dicts(img, elements)

    # Benchmark run
    t0 = time.perf_counter()
    enriched = net.enrich_element_dicts(img, elements, max_elements=8, max_latency_ms=150)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"VisionNet 8-element enrichment latency: {elapsed_ms:.2f}ms")
    assert len(enriched) == 8
    assert elapsed_ms < 150.0, f"Exceeded latency budget: {elapsed_ms:.2f}ms > 150ms"
    assert "button" in enriched[0]["label"] or "icon" in enriched[0]["label"]
    print("test_bounded_latency PASSED")


if __name__ == "__main__":
    test_vision_net_self_sufficient_ready()
    test_perceptual_classification()
    test_subpixel_moment_refinement()
    test_bounded_latency()
    print("ALL VISIONNET PRODUCTION TESTS PASSED!")
