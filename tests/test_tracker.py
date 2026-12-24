import numpy as np
import pytest

from gaze_cursor import marker, tracker
from gaze_cursor.features import extract


@pytest.fixture
def camera(monkeypatch):
    """毎秒 30 コマのカメラと、渡された映像の幅を記録する検出器。"""
    seen = {"now": 0.0, "frame": 0, "slept": 0.0, "widths": [], "small": [], "iris": []}

    class Capture:
        def isOpened(self):
            return True

        def read(self):  # まだ渡していないコマがあればすぐ、なければ次のコマまで待つ
            frame = max(int(seen["now"] * 30 + 1e-6), seen["frame"] + 1)
            seen["now"], seen["frame"] = max(seen["now"], frame / 30), frame
            return True, np.zeros((720, 1280, 3), np.uint8)

        def release(self):
            pass

    class Mesh:
        def process(self, image):
            seen["widths"].append(image.shape[1])
            return type("Result", (), {"multi_face_landmarks": None})

        def close(self):
            pass

    def open_camera(_, small):
        seen["small"].append(small)
        return Capture()

    monkeypatch.setattr(tracker, "open_camera", open_camera)
    def face_mesh(refine_landmarks, **_):
        seen["iris"].append(refine_landmarks)
        return Mesh()

    monkeypatch.setattr(tracker.mp.solutions.face_mesh, "FaceMesh", face_mesh)
    def sleep(seconds):
        seen["now"] += seconds
        seen["slept"] += seconds

    monkeypatch.setattr(tracker.time, "sleep", sleep)
    monkeypatch.setattr(tracker.time, "monotonic", lambda: seen["now"] + 100)
    return seen


@pytest.mark.parametrize("rate", [30, 15, 10, 5])
def test_it_sleeps_between_frames_to_keep_the_rate(camera, rate):
    with tracker.Tracker(0) as t:
        t.read()
        t.rate, start, camera["slept"] = rate, camera["now"], 0.0
        for _ in range(20):
            t.read()
    assert 20 / (camera["now"] - start) == pytest.approx(rate, rel=0.1)
    assert camera["slept"] > (camera["now"] - start) * 0.85  # 空回りせずに眠っている


def test_only_head_mode_shrinks_and_pause_skips_the_analysis(camera):
    with tracker.Tracker(0, shrink=True) as t:
        t.read()
        t.read(analyze=False)
    with tracker.Tracker(0) as t:
        t.read()
    assert camera["widths"] == [640, 1280]
    assert camera["small"] == [True, False]
    assert camera["iris"] == [False, True]  # 視線モードには虹彩が要る


def test_head_features_do_not_need_the_iris():
    points = np.random.default_rng(0).normal(0, 50, (478, 3)) + [300, 150, 0]
    full, head = extract(points, 640, 360), extract(points[:468], 640, 360)
    assert np.array_equal(head.features[4:], full.features[4:]) and head.openness == full.openness
    assert not head.features[:4].any()


def test_marker_ignores_tiny_jitter_but_follows_slow_drift(monkeypatch):
    moves = []
    monkeypatch.setattr(marker.win, "place", lambda _, x, y: moves.append(x))
    ring = marker.Marker(2160)
    try:
        for x in (500, 502, 499, 501):
            ring.show(x, 500)
        assert len(moves) == 1
        for x in range(500, 521):
            ring.show(x, 500)
        assert 3 <= len(moves) <= 5 and moves[-1] - moves[0] >= 15
    finally:
        ring.close()
