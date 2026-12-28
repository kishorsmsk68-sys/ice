"""
tests/test_volume_control.py
────────────────────────────
Unit tests for volume setting in ice.act and executive termination in ice.kernel.executive.
"""

from unittest.mock import MagicMock, patch
import pytest

from ice.act import HANDLER_MAP, execute, _set_volume
from ice.kernel.executive import Executive
from ice.kernel.models import (
    KernelAction,
    GoalStatus,
    Observation,
    ObservationSource,
)
from ice.kernel.reflection import clear_lessons


def test_handler_map_registration():
    """Ensure set_volume is registered in HANDLER_MAP."""
    assert "set_volume" in HANDLER_MAP
    assert HANDLER_MAP["set_volume"] is _set_volume


def test_set_volume_execution():
    """Test setting volume with float scalar and clamping."""
    with patch("pycaw.pycaw.AudioUtilities.GetSpeakers") as mock_get_speakers:
        mock_volume = MagicMock()
        mock_speakers = MagicMock()
        mock_speakers.EndpointVolume = mock_volume
        mock_get_speakers.return_value = mock_speakers

        # 0.95 level
        res = execute({"action": "set_volume", "params": {"level": 0.95}})
        assert res is True
        mock_volume.SetMasterVolumeLevelScalar.assert_called_with(0.95, None)

        # 95% level (should normalize to 0.95)
        res = execute({"action": "set_volume", "params": {"level": 95}})
        assert res is True
        mock_volume.SetMasterVolumeLevelScalar.assert_called_with(0.95, None)

        # Clamping out-of-bounds (> 100 -> 1.0, < 0 -> 0.0)
        res = execute({"action": "set_volume", "params": {"level": 150}})
        assert res is True
        mock_volume.SetMasterVolumeLevelScalar.assert_called_with(1.0, None)

        res = execute({"action": "set_volume", "params": {"level": -0.2}})
        assert res is True
        mock_volume.SetMasterVolumeLevelScalar.assert_called_with(0.0, None)


def test_executive_terminal_on_pass_set_volume():
    """Ensure set_volume terminates goal immediately on pass in Executive."""
    clear_lessons()
    exec_instance = Executive()

    obs = Observation(source=ObservationSource.UIA, structured_data={"active_window": {"title": "Desktop"}})
    observe_cb = MagicMock(return_value=obs)
    action_vol = KernelAction(action_type="set_volume", params={"level": 0.95})
    reason_cb = MagicMock(return_value=action_vol)
    execute_cb = MagicMock(return_value=(True, {"volume": 95}))

    with patch("ice.kernel.executive.say") as mock_say:
        done = exec_instance.execute_goal(
            prompt="increase volume up to 95",
            observe_cb=observe_cb,
            execute_cb=execute_cb,
            reason_cb=reason_cb,
        )
        assert done is True
        assert exec_instance.sm.get_snapshot().goal.status == GoalStatus.SATISFIED
        # Ensure it does not redundantly speak "Done, sir." since feedback is handled by agent
        mock_say.assert_not_called()


def test_executive_terminal_on_pass_volume_hotkey():
    """Ensure hotkey with volumeup/volumedown terminates goal immediately on pass."""
    clear_lessons()
    exec_instance = Executive()

    obs = Observation(source=ObservationSource.UIA, structured_data={"active_window": {"title": "Desktop"}})
    observe_cb = MagicMock(return_value=obs)
    action_hotkey = KernelAction(action_type="hotkey", params={"keys": ["volumeup", "volumeup"]})
    reason_cb = MagicMock(return_value=action_hotkey)
    execute_cb = MagicMock(return_value=(True, None))

    with patch("ice.kernel.executive.say") as mock_say:
        done = exec_instance.execute_goal(
            prompt="turn up volume",
            observe_cb=observe_cb,
            execute_cb=execute_cb,
            reason_cb=reason_cb,
        )
        assert done is True
        assert exec_instance.sm.get_snapshot().goal.status == GoalStatus.SATISFIED
        mock_say.assert_called_once_with("Done, sir.")


def test_reason_decide_volume_target():
    """Ensure decide() routes target volume instructions to set_volume with normalized level."""
    from PIL import Image
    from ice.reason import decide

    res = decide(Image.new("RGB", (10, 10)), "increase volume up to 95")
    assert res["action"] == "set_volume"
    assert res["params"]["level"] == 0.95

    res2 = decide(Image.new("RGB", (10, 10)), "set volume to 80%")
    assert res2["action"] == "set_volume"
    assert res2["params"]["level"] == 0.80

    res3 = decide(Image.new("RGB", (10, 10)), "volume up")
    assert res3["action"] == "hotkey"
    assert "volumeup" in res3["params"]["keys"]

