import numpy as np
import pytest

from gaze_cursor.features import Gaze
from gaze_cursor.runner import run


class Model:
    screen, blink_threshold = (1000, 1000), 0.2

    def __init__(self, mode="gaze"):
        self.mode = mode

    def predict(self, features, offset=(0, 0)):
        return features[0] + offset[0], features[1] + offset[1]


class Win:
    def __init__(self):
        self.pos, self.clicks, self.keys = (500, 500), 0, {}

    def Hotkey(self, letter):
        class Key:
            def pressed(_):
                return self.keys.pop(letter, False)
        return Key()

    def cursor(self):
        return self.pos

    def move(self, x, y):
        self.pos = round(x), round(y)

    def click(self):
        self.clicks += 1


class Tracker:
    """steps を 1 フレームずつ再生し、終わったら終了キーを押す。"""

    def __init__(self, win, steps):
        self.win, self.steps, self.now, self.trace = win, iter(steps), 0.0, []

    def read(self):
        self.trace.append(self.win.pos)
        self.now += 1 / 30
        step = next(self.steps, None)
        if step is None:
            self.win.keys["Q"] = True
            return None
        return step() if callable(step) else step


def look(x, y, openness=0.3):
    return Gaze(np.array([x, y], float), openness)


def play(steps, mode="gaze", **options):
    win = Win()
    steps = steps(win) if callable(steps) else steps
    tracker = Tracker(win, steps)
    run(tracker, Model(mode), win=win, clock=lambda: tracker.now, **options)
    return win, tracker


def test_cursor_reaches_gaze_without_clicking():
    win, _ = play([look(100, 100)] * 60)
    assert np.hypot(win.pos[0] - 100, win.pos[1] - 100) <= 12
    assert win.clicks == 0


def test_blink_and_missing_face_do_not_move():
    win, _ = play([look(100, 100, 0.05)] * 30 + [None] * 30)
    assert win.pos == (500, 500)


@pytest.mark.parametrize("mode", ["gaze", "head"])
def test_dwell_clicks_once(mode):
    win, _ = play([look(100, 100)] * 90, mode, dwell=1.0)
    assert win.clicks == 1


def test_pause_hotkey_stops_and_resumes():
    def steps(win):
        def press():
            win.keys["G"] = True
            return look(100, 100)
        return [press] + [look(100, 100)] * 30 + [press] + [look(100, 100)] * 30

    win, tracker = play(steps)
    assert tracker.trace[31] == (500, 500)
    assert win.pos != (500, 500)


def test_physical_mouse_wins_for_a_second():
    def steps(win):
        def grab():
            win.pos = (900, 900)
            return look(100, 100)
        return [look(100, 100)] * 30 + [grab] + [look(100, 100)] * 60

    win, tracker = play(steps)
    assert tracker.trace[31 + 25] == (900, 900)
    assert win.pos[0] < 200


def test_alignment_at_start_and_by_hotkey_shifts_the_cursor():
    def steps(win):
        def press():
            win.keys["C"] = True
            return look(100, 100)
        return [look(100, 100)] * 30 + [press] + [look(100, 100)] * 30

    offsets = iter([(300, 0), (0, 600)])
    win, tracker = play(steps, measure=lambda *_: next(offsets))
    assert np.hypot(tracker.trace[30][0] - 400, tracker.trace[30][1] - 100) <= 12
    assert np.hypot(win.pos[0] - 100, win.pos[1] - 700) <= 12


def test_failed_alignment_keeps_the_previous_offset():
    def steps(win):
        def press():
            win.keys["C"] = True
            return look(100, 100)
        return [look(100, 100)] * 5 + [press] + [look(100, 100)] * 30

    calls = []

    def measure(*_):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("顔なし")
        return 300, 0

    win, _ = play(steps, measure=measure)
    assert len(calls) == 2 and np.hypot(win.pos[0] - 400, win.pos[1] - 100) <= 12


@pytest.mark.parametrize("steps", [[], [None]])
def test_quit_hotkey_ends_loop(steps):
    play(steps)
