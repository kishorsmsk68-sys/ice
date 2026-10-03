from types import SimpleNamespace

from PIL import Image

import ice.agents.vision_agent as vision_agent_module
from ice.agents.vision_agent import VisionAgent
from ice.world_model import WorldState


class _Parser:
    def parse(self, screenshot):
        return screenshot, [
            {
                "element_id": 17,
                "label": "Search",
                "x": 10,
                "y": 20,
                "w": 80,
                "h": 30,
                "confidence": 0.95,
            }
        ]


class _Refiner:
    is_production_ready = True

    def enrich_element_dicts(self, screenshot, elements, max_elements, max_latency_ms):
        result = [dict(element) for element in elements]
        result[0]["label"] = "Search [text_field 99%]"
        result[0]["click_x"] = 50
        result[0]["click_y"] = 35
        return result


def test_perception_wires_validated_refiner_and_preserves_element_id(monkeypatch):
    screenshot = Image.new("RGB", (200, 100), "white")
    monkeypatch.setattr(vision_agent_module.capture, "grab", lambda label: screenshot)
    monkeypatch.setattr(vision_agent_module.ocr_mod, "extract_text", lambda image: "Search contacts")
    monkeypatch.setattr(
        vision_agent_module,
        "cfg",
        SimpleNamespace(
            vision_net=SimpleNamespace(
                enabled=True,
                use_dual_encoder=False,
                max_elements=8,
                max_latency_ms=500,
            )
        ),
    )

    agent = VisionAgent(vision_net=_Refiner())
    agent._parser = _Parser()
    state = WorldState()

    _, elements = agent.perceive(state)

    assert elements[0]["element_id"] == 17
    assert elements[0]["click_x"] == 50
    assert state.get_element(17).label == "Search [text_field 99%]"
    assert state.last_ocr_text == "Search contacts"
