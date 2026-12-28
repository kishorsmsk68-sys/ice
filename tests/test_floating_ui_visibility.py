import queue
from types import SimpleNamespace
from unittest.mock import MagicMock

from ice.floating_ui import FloatingUI


class _MockSignal:
    def __init__(self):
        self.emitted = False
        self.last_arg = None

    def emit(self, *args):
        self.emitted = True
        if args:
            self.last_arg = args[0]


class _MockRelay:
    def __init__(self):
        self.task_started = _MockSignal()
        self.task_done = _MockSignal()
        self.wake_triggered = _MockSignal()
        self.show_requested = _MockSignal()


def test_task_visibility_hides_then_restores_the_overlay():
    ui = FloatingUI(queue.Queue())
    relay = _MockRelay()
    ui._relay = relay
    ui._ready.set()

    # When hide_for_task is called, it should signal task_started and set _restore_after_task
    assert ui.hide_for_task()
    assert ui._restore_after_task is True
    assert relay.task_started.emitted is True

    # When restore_after_task is called, it should signal task_done and reset _restore_after_task
    ui.restore_after_task(result_text="Done, sir")

    assert ui._restore_after_task is False
    assert relay.task_done.emitted is True
    assert relay.task_done.last_arg == "Done, sir"


def test_hide_for_task_returns_false_when_not_ready():
    ui = FloatingUI(queue.Queue())
    # Not ready and no relay -> should return False gracefully
    assert ui.hide_for_task(timeout_s=0.01) is False
    assert ui._restore_after_task is False


def test_restore_after_task_noop_if_not_hidden():
    ui = FloatingUI(queue.Queue())
    relay = _MockRelay()
    ui._relay = relay
    ui._ready.set()
    ui._restore_after_task = False

    ui.restore_after_task(result_text="Should not emit")
    assert relay.task_done.emitted is False
