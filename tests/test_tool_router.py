import pytest
from ice.tool_router import ToolRouter
from ice.world_model import WorldState
from ice.agents.reasoning_agent import ActionDecision

def test_tool_router_browser_priority():
    ws = WorldState()
    ws.active_app = "chrome"
    
    router = ToolRouter()
    
    # Even with high confidence, if in browser, playwright is prioritized
    decision = ActionDecision(action="click", params={"element_id": 5}, thought="Click link", confidence=0.95)
    tool = router.route(decision, ws)
    
    assert tool == "playwright"

def test_tool_router_native():
    ws = WorldState()
    ws.active_app = "explorer"
    
    router = ToolRouter()
    decision = ActionDecision(action="click", params={"element_id": 5}, thought="Click folder", confidence=0.95)
    tool = router.route(decision, ws)
    
    assert tool == "pyautogui"
