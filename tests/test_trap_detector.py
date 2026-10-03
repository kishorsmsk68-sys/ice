import pytest
from ice.trap_detector import TrapDetector
from ice.world_model import WorldState
from ice.agents.reasoning_agent import ActionDecision

class MockElement:
    def __init__(self, label, confidence=0.9):
        self.label = label
        self.confidence = confidence

def test_trap_detector_generic_whitelist():
    ws = WorldState()
    # Mocking elements
    ws.elements = [MockElement("Close"), MockElement("Close"), MockElement("Close")]
    
    # Mock get_element and get_elements_by_text
    ws.get_element = lambda id: MockElement("Close")
    ws.get_elements_by_text = lambda txt: [MockElement("Close")] * 3
    
    detector = TrapDetector()
    decision = ActionDecision(action="click", params={"element_id": 1}, thought="Test", confidence=1.0)
    
    result = detector.scan(ws, decision)
    assert result.detected == False # Should ignore generic "Close"

def test_trap_detector_actual_duplicate():
    ws = WorldState()
    ws.get_element = lambda id: MockElement("User Profile")
    ws.get_elements_by_text = lambda txt: [MockElement("User Profile")] * 2
    
    detector = TrapDetector()
    decision = ActionDecision(action="click", params={"element_id": 1}, thought="Test", confidence=1.0)
    
    result = detector.scan(ws, decision)
    assert result.detected == True
    assert result.trap_type == "duplicate_buttons"
