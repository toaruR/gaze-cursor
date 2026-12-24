import numpy as np
import pytest

from gaze_cursor import calibrate as cal
from test_core import fake_gaze

ONE = [(0, 0, 400, 300)]
TWO = [(0, 0, 400, 300), (50, -200, 350, 0)]


class Tracker:
    """画面に出ている点を見ている人のふりをする。"""

    def __init__(self):
        self.rng, self.spot = np.random.default_rng(0), (0.5, 0.5)

    head = 0.0

    def read(self):
        gaze = fake_gaze(self.spot, self.rng)
        x, y = self.spot[0] - 0.5, self.spot[1] - 0.5
        gaze.features[[12, 13, 9, 10]] += np.array([-0.4 * x, 0.5 * y, -0.04 * x, 0.02 * y]) * self.head
        return gaze


@pytest.fixture
def quick(monkeypatch):
    tracker, keys = Tracker(), {cal.win.VK_SPACE}
    monkeypatch.setattr(cal.win, "key_down", lambda key: key in keys)
    monkeypatch.setattr(cal, "SETTLE", 0.02)
    monkeypatch.setattr(cal, "CAPTURE", 0.05)
    dot = cal.Screen.dot

    def spy(self, x, y, progress):
        left, top, right, bottom = cal.bounds(self.monitors)
        tracker.spot = (x - left) / (right - left), (y - top) / (bottom - top)
        dot(self, x, y, progress)

    monkeypatch.setattr(cal.Screen, "dot", spy)
    return tracker, keys


def test_head_calibration_and_alignment(quick):
    tracker, keys = quick
    with pytest.raises(cal.CalibrationError, match="顔ごと"):
        cal.calibrate(tracker, ONE, 0, "head")
    tracker.head = 1.0
    model, error = cal.calibrate(tracker, ONE, 0, "head")
    assert model.mode == "head" and error < 40
    model.weights[0] += (0.2, -0.3)
    assert cal.align_offset(tracker, model) == pytest.approx((-80, 90), abs=25)
    model.weights[0] += (0, -3)  # 座る位置が変わり、画面の高さの 3 倍ずれた状況でも直す
    assert cal.align_offset(tracker, model) == pytest.approx((-80, 990), abs=25)


def test_whole_calibration_on_a_real_window(quick):
    tracker, keys = quick
    model, error = cal.calibrate(tracker, ONE, 0)
    assert model.monitors == tuple(ONE) and error < 30

    # 校正後に姿勢が変わり、推定が一定量ずれた状況。横のずれは直さない
    keys.clear()
    shifted = cal.GazeModel(**vars(model))
    shifted.weights = model.weights + np.vstack([[0.1, -0.2], np.zeros((15, 2))])
    x, y = cal.align_offset(tracker, shifted)
    assert x == 0 and y == pytest.approx(60, abs=15)
    shifted.weights = model.weights + np.vstack([[0.0, 0.9], np.zeros((15, 2))])
    with pytest.raises(cal.CalibrationError):
        cal.align_offset(tracker, shifted)

    keys.add(cal.win.VK_ESCAPE)
    with pytest.raises(cal.CalibrationError):
        cal.calibrate(tracker, ONE, 0)


def test_two_monitors_are_calibrated_as_one_space(quick):
    tracker, _ = quick
    tracker.head = 1.0
    model, error = cal.calibrate(tracker, TWO, 0, "head")
    assert model.monitors == tuple(TWO) and model.height == 300 and error < 40
    tracker.spot = 0.5, 0.2  # 上のモニターの中央
    x, y = np.median([model.predict(tracker.read().features) for _ in range(30)], axis=0)
    assert (x, y) == pytest.approx((200, -100), abs=30)


@pytest.mark.parametrize("hidden, expected", [
    (lambda x, y: y < 0.1, TWO),  # 2 台目の上端の 2 点だけ見えない
    (lambda x, y: y < 0.4, ONE),  # 2 台目はどこも見えない
    (lambda x, y: True, None),
])
def test_points_where_the_face_is_lost_are_skipped(quick, monkeypatch, hidden, expected):
    tracker, _ = quick
    tracker.head = 1.0
    monkeypatch.setattr(cal, "TIMEOUT", 0.25)
    monkeypatch.setattr(cal, "LOST", 0.05)
    warned = []
    lost = cal.Screen.lost
    monkeypatch.setattr(cal.Screen, "lost", lambda *a: (warned.append(1), lost(*a)))
    read = tracker.read
    tracker.read = lambda: None if hidden(*tracker.spot) else read()
    if expected is None:
        with pytest.raises(cal.CalibrationError, match="主モニター"):
            cal.calibrate(tracker, TWO, 0, "head")
    else:
        model, error = cal.calibrate(tracker, TWO, 0, "head")
        assert model.monitors == tuple(expected) and error < 40
    assert warned
