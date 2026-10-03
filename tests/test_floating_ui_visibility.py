import queue
from types import SimpleNamespace

from ice.floating_ui import FloatingUI


class _Root:
    def __init__(self):
        self.withdrawn = False
        self.shown = False
        self.geometry_value = ""
        self.x = 20
        self.y = 18

    def after(self, _delay, callback):
        callback()

    def withdraw(self):
        self.withdrawn = True

    def deiconify(self):
        self.shown = True

    def wm_attributes(self, *_args):
        pass

    def lift(self):
        pass

    def update_idletasks(self):
        pass

    def winfo_x(self):
        return self.x

    def winfo_y(self):
        return self.y

    def winfo_screenwidth(self):
        return 1920

    def winfo_screenheight(self):
        return 1080

    def winfo_width(self):
        return 620

    def winfo_height(self):
        return 118

    def geometry(self, value):
        self.geometry_value = value


def test_task_visibility_hides_then_restores_the_overlay():
    ui = FloatingUI(queue.Queue())
    ui.root = _Root()
    ui._ready.set()

    assert ui.hide_for_task()
    assert ui.root.withdrawn
    assert not ui._visible

    ui.restore_after_task()

    assert ui.root.shown
    assert ui._visible


def test_drag_uses_a_valid_position_only_geometry_string():
    ui = FloatingUI(queue.Queue())
    ui.root = _Root()
    ui._drag_x = 10
    ui._drag_y = 10

    ui._do_drag(SimpleNamespace(x_root=300, y_root=200))

    assert ui.root.geometry_value == "+290+190"
