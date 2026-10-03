from ice.offline_reasoning import offline_action


def test_offline_reasoning_handles_known_safe_actions():
    assert offline_action("Open Calculator.") == {
        "thought": "Offline fallback: opening the known local application calculator.",
        "action": "open_app",
        "params": {"name": "calc.exe"},
    }
    assert offline_action("Open https://example.com") ["action"] == "open_url"


def test_offline_reasoning_does_not_claim_unknown_completion():
    assert offline_action("Delete the evaluation scratch folder.") is None
