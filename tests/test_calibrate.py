import numpy as np
import pytest

from gaze_cursor import calibrate as cal
from test_core import fake_gaze


class Tracker:
    """画面に出ている点を見ている人のふりをする。"""

    def __init__(self):
        self.rng, self.spot = np.random.default_rng(0), (0.5, 0.5)

    head = 0.0

    def read(self):
        gaze = fake_gaze(self.spot, self.rng)
        x, y = self.spot[0] - 0.5, self.spot[1] - 0.5
        gaze.features[[6, 7, 9, 10]] += np.array([-0.4 * x, 0.2 * y, -0.04 * x, 0.02 * y]) * self.head
        return gaze


@pytest.fixture
def quick(monkeypatch):
    tracker, keys = Tracker(), {cal.win.VK_SPACE}
    monkeypatch.setattr(cal.win, "key_down", lambda key: key in keys)
    monkeypatch.setattr(cal, "SETTLE", 0.02)
    monkeypatch.setattr(cal, "CAPTURE", 0.05)
    dot = cal.Screen.dot

    def spy(self, x, y, progress):
        tracker.spot = x / self.size[0], y / self.size[1]
        dot(self, x, y, progress)

    monkeypatch.setattr(cal.Screen, "dot", spy)
    return tracker, keys


def test_head_calibration_and_alignment(quick):
    tracker, keys = quick
    with pytest.raises(cal.CalibrationError, match="顔ごと"):
        cal.calibrate(tracker, (400, 300), 0, "head")
    tracker.head = 1.0
    model, error = cal.calibrate(tracker, (400, 300), 0, "head")
    assert model.mode == "head" and error < 40
    model.weights[0] += (0.2, -0.3)
    assert cal.align_offset(tracker, model) == pytest.approx((-80, 90), abs=25)


def test_whole_calibration_on_a_real_window(quick):
    tracker, keys = quick
    model, error = cal.calibrate(tracker, (400, 300), 0)
    assert model.screen == (400, 300) and error < 30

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
        cal.calibrate(tracker, (400, 300), 0)
