import json
import sys

import numpy as np
import pytest

from gaze_cursor import calibrate, cli, runner, settings, tracker
from gaze_cursor.model import GazeModel

SCREEN = (0, 0, 1920, 1080)
OLD = {"mean": [0] * 4, "scale": [1] * 4, "weights": [[0, 0]] * 5, "screen": [1920, 1080],
       "camera": 2, "blink_threshold": 0.0, "mode": "head"}

OLDER = {**OLD, "mean": [0] * 2, "scale": [1] * 2, "weights": [[0, 0]] * 3}


@pytest.fixture
def started(monkeypatch):
    """校正と本体を記録用の偽物に替える。"""
    calls = []

    class Tracker:
        def __init__(self, camera, shrink):
            calls.append(("camera", camera))

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    def fake(tracker, monitors, camera, mode):
        calls.append("calibrate")
        return GazeModel(np.zeros(2), np.ones(2), np.zeros((3, 2)), tuple(monitors), camera, 0.0, mode), 10.0

    monkeypatch.setattr(tracker, "Tracker", Tracker)
    monkeypatch.setattr(calibrate, "calibrate", fake)
    monkeypatch.setattr(runner, "run", lambda *a, **k: calls.append("run"))
    monkeypatch.setattr(settings, "load", lambda: settings.Settings(marker=False))
    monkeypatch.setattr(cli.win, "monitors", lambda: [SCREEN])
    return calls


def start(monkeypatch, path, *options):
    monkeypatch.setattr(sys, "argv", ["gaze-cursor", "--profile", str(path), "run", *options])
    return cli.main()


@pytest.mark.parametrize("old, camera", [(None, 0), (OLD, 2), (OLDER, 2)])
def test_without_alignment_run_calibrates_first_only_when_needed(started, monkeypatch, tmp_path, old, camera):
    path = tmp_path / "head.json"
    if old:
        path.write_text(json.dumps(old))
    assert start(monkeypatch, path, "--no-align") == 0
    assert started == [("camera", camera), "calibrate", ("camera", camera), "run"]
    started.clear()
    assert start(monkeypatch, path, "--no-align") == 0
    assert started == [("camera", camera), "run"]


@pytest.mark.parametrize("old, camera", [(None, 0), (OLD, 2), (OLDER, 2)])
def test_head_mode_starts_with_the_standard_gain_without_calibration(started, monkeypatch, tmp_path, old, camera):
    path = tmp_path / "head.json"
    if old:
        path.write_text(json.dumps(old))
    assert start(monkeypatch, path) == 0
    assert started == [("camera", camera), "run"]


def test_failed_calibration_keeps_the_old_file_and_does_not_run(started, monkeypatch, tmp_path, capsys):
    def fail(*_):
        raise calibrate.CalibrationError("顔なし")

    monkeypatch.setattr(calibrate, "calibrate", fail)
    path = tmp_path / "head.json"
    path.write_text(json.dumps(OLD))
    assert start(monkeypatch, path, "--no-align") == 1
    assert json.loads(path.read_text()) == OLD and "run" not in started
    assert "前回の校正結果で動きます" not in capsys.readouterr().err


def test_run_is_the_default_command(started, monkeypatch, tmp_path):
    monkeypatch.setitem(cli.PROFILES, "head", tmp_path / "head.json")
    monkeypatch.setattr(sys, "argv", ["gaze-cursor"])
    assert cli.main() == 0 and started[-1] == "run"
