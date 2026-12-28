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


def test_offline_reasoning_volume_controls():
    act = offline_action("increase volume up to 95")
    assert act is not None
    assert act["action"] == "set_volume"
    assert act["params"] == {"level": 0.95}

    act2 = offline_action("set volume to 50%")
    assert act2 is not None
    assert act2["action"] == "set_volume"
    assert act2["params"] == {"level": 0.50}

    act3 = offline_action("volume up")
    assert act3 is not None
    assert act3["action"] == "hotkey"
    assert act3["params"] == {"keys": ["volumeup", "volumeup", "volumeup"]}

