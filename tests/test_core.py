import math

import numpy as np
import pytest

from gaze_cursor.calibrate import CHECK, TRAIN, advice, clean
from gaze_cursor.control import FixationFilter, OneEuroFilter, StillDetector
from gaze_cursor.features import NUM_FEATURES, SHAPE, SHAPE_IDS, Gaze, direction, extract
from gaze_cursor.model import GazeModel

SCREEN = [(0, 0, 1920, 1080)]


def head(x=0.0, y=0.0, scale=60.0, shift=(0, 0), noise=None):
    """一般的な顔の形を、左右に x、上下に y ラジアン回した点。右と下が正。"""
    p = np.zeros((478, 3))
    p[SHAPE_IDS] = SHAPE
    yaw = np.array([[math.cos(x), 0, -math.sin(x)], [0, 1, 0], [math.sin(x), 0, math.cos(x)]])
    pitch = np.array([[1, 0, 0], [0, math.cos(y), -math.sin(y)], [0, math.sin(y), math.cos(y)]])
    p = p @ (yaw @ pitch).T * scale + (320, 240, 0) + np.array([*shift, 0])
    return p if noise is None else p + noise.normal(0, 1, p.shape)


def face(gaze_x=0.0, gaze_y=0.0, scale=1.0, roll=0.0, shift=(0, 0)):
    p = np.zeros((478, 3))
    p[33], p[133], p[362], p[263] = (-50, 0, 0), (-20, 0, 0), (20, 0, 0), (50, 0, 0)
    p[159], p[145], p[386], p[374] = (-35, -5, 0), (-35, 5, 0), (35, -5, 0), (35, 5, 0)
    p[10], p[152] = (0, -80, 0), (0, 100, 0)
    p[468], p[473] = (-35 + gaze_x, gaze_y, 0), (35 + gaze_x, gaze_y, 0)
    c, s = math.cos(roll), math.sin(roll)
    p[:, :2] = p[:, :2] @ np.array([[c, s], [-s, c]]) * scale + (320, 240) + np.array(shift)
    return p


def fake_gaze(spot, rng, noise=0.003, head=0.0):
    x, y = spot[0] - 0.5, spot[1] - 0.5
    f = np.zeros(NUM_FEATURES)
    f[0] = f[2] = 0.25 * x + 0.03 * x * x
    f[1] = f[3] = 0.12 * y
    f[4] = f[5] = 0.33 - 0.08 * y
    f[6:] = head
    f[11] += 0.12
    return Gaze(f + rng.normal(0, noise, NUM_FEATURES), 0.33)


def fitted(rng):
    rows = [(fake_gaze(s, rng), s, i) for i, s in enumerate(TRAIN) for _ in range(30)]
    return GazeModel.fit(
        [g.features for g, _, _ in rows], [(s[0] * 1920, s[1] * 1080) for _, s, _ in rows],
        [i for _, _, i in rows], [g.openness for g, _, _ in rows], SCREEN, 0,
    )


def test_iris_features_ignore_head_roll_distance_and_position():
    base = extract(face(3, -2), 640, 480).features
    moved = extract(face(3, -2, scale=1.4, roll=0.3, shift=(40, 20)), 640, 480).features
    np.testing.assert_allclose(base[:6], moved[:6], atol=1e-9)
    assert base[0] == pytest.approx(0.1) and base[1] == pytest.approx(-2 / 30)


def test_model_predicts_unseen_points():
    rng = np.random.default_rng(0)
    model = fitted(rng)
    for spot in CHECK:
        guess = np.median([model.predict(fake_gaze(spot, rng).features) for _ in range(30)], axis=0)
        assert math.dist(guess, (spot[0] * 1920, spot[1] * 1080)) < 60


def test_small_head_move_does_not_throw_the_cursor():
    rng = np.random.default_rng(1)
    model = fitted(rng)
    still = model.predict(fake_gaze((0.5, 0.5), rng, noise=0).features)
    moved = model.predict(fake_gaze((0.5, 0.5), rng, noise=0, head=0.05).features)
    assert math.dist(still, moved) < 150


def test_prediction_is_clamped_and_profile_round_trips(tmp_path):
    rng = np.random.default_rng(2)
    model = fitted(rng)
    x, y = model.predict(np.full(NUM_FEATURES, 5.0))
    assert 0 <= x <= 1919 and 0 <= y <= 1079
    path = tmp_path / "sub" / "p.json"
    model.save(path)
    sample = fake_gaze((0.3, 0.7), rng).features
    assert GazeModel.load(path).predict(sample) == pytest.approx(model.predict(sample))


def test_points_outside_every_monitor_go_to_the_nearest_edge():
    # 主モニターの上に、幅の狭いモニターを中央寄せで置いた配置
    model = GazeModel(np.zeros(2), np.ones(2), np.zeros((3, 2)),
                      ((0, 0, 3840, 2160), (616, -1440, 3176, 0)), 0, 0.0, "head")
    assert model.height == 2160
    assert model.locate(np.zeros(NUM_FEATURES)) == (0, -1440)
    for shift, want in [((1000, 700), (1000, -740)), ((1000, 2000), (1000, 560)),
                        ((100, 1400), (100, 0)), ((500, 200), (616, -1240)), ((9999, 9999), (3839, 2159))]:
        assert model.predict(np.zeros(NUM_FEATURES), shift) == want


def test_head_model_extends_to_monitors_it_was_not_calibrated_on(tmp_path):
    model = GazeModel(np.zeros(2), np.ones(2), np.array([[0.5, 0.5], [0, 0], [0, 1]]),
                      ((0, 0, 3840, 2160),), 0, 0.0, "head")
    up = np.zeros(NUM_FEATURES)
    up[[13, 11]] = -0.08, 0.1
    assert model.predict(up) == (1920, 0)
    model.reach = ((0, 0, 3840, 2160), (616, -1440, 3176, 0))
    assert model.predict(up) == pytest.approx((1920, -648))
    model.save(tmp_path / "p.json")
    assert GazeModel.load(tmp_path / "p.json").reach == ()


def test_profile_from_before_multi_monitor_support_still_loads(tmp_path):
    path = tmp_path / "head.json"
    path.write_text('{"mean": [0], "scale": [1], "weights": [[0, 0]], "screen": [1920, 1080],'
                    ' "camera": 0, "blink_threshold": 0.0, "mode": "head"}')
    assert GazeModel.load(path).monitors == ((0, 0, 1920, 1080),)
    assert GazeModel.load(path).outdated


def test_clean_drops_blinks_and_outliers():
    rng = np.random.default_rng(3)
    good = [fake_gaze((0.5, 0.5), rng) for _ in range(20)]
    blink = Gaze(good[0].features, 0.05)
    glance = fake_gaze((0.0, 0.0), rng)
    kept = clean([*good, blink, glance])
    assert not any(g is blink or g is glance for g in kept)
    assert len(kept) >= 15


def test_filter_holds_still_under_heavy_noise_but_follows_jumps():
    rng = np.random.default_rng(4)
    f = FixationFilter(jump=240)
    out = np.array([f(tuple(p), 0) for p in rng.normal(500, 80, (120, 2))])
    assert out[30:].std() < 30
    assert np.linalg.norm(np.diff(out[30:], axis=0), axis=1).max() < 30
    for p in rng.normal((1500, 500), 80, (8, 2)):  # 約 0.27 秒
        x, _ = f(tuple(p), 0)
    assert x > 1350


def test_head_filter_is_steady_when_still_and_quick_when_moving():
    rng = np.random.default_rng(5)
    f = OneEuroFilter(2160)
    out = np.array([f(tuple(p), i / 30) for i, p in enumerate(rng.normal(1000, 50, (120, 2)))])
    assert np.linalg.norm(np.diff(out[30:], axis=0), axis=1).mean() < 10
    for i in range(120, 150):  # 0.5 秒で 1400px 動かし、0.5 秒止める
        x, _ = f((1000 + 1400 * min((i - 119) / 15, 1), 1000), i / 30)
    assert x > 2250


def test_head_model_ignores_the_eyes(tmp_path):
    rng = np.random.default_rng(6)

    def sample(x, y):
        f = rng.normal(0, 0.05, NUM_FEATURES)
        f[[12, 13, 9, 10]] = -0.6 * x, 0.4 * y, -0.04 * x, 0.02 * y
        f[11] = 0.12
        return f

    rows = [(sample(*s), (s[0] * 1920, s[1] * 1080)) for s in TRAIN for _ in range(20)]
    model = GazeModel.fit_head([r[0] for r in rows], [r[1] for r in rows], SCREEN, 0)
    path = tmp_path / "head.json"
    model.save(path)
    loaded = GazeModel.load(path)
    assert loaded.mode == "head"
    for x, y in CHECK:
        assert math.dist(loaded.predict(sample(x, y)), (x * 1920, y * 1080)) < 60


def test_direction_is_read_far_up_and_from_the_side():
    rng = np.random.default_rng(7)
    for x in (-0.5, 0.0, 0.4):
        for y in (-0.9, -0.5, 0.0, 0.4):
            assert direction(head(x, y, noise=rng)) == pytest.approx((x, y), abs=0.03)


def test_unsteady_head_during_calibration_does_not_shrink_the_range():
    rng = np.random.default_rng(8)

    def sample(x, y, wobble=(0, 0)):
        f = np.zeros(NUM_FEATURES)
        f[[12, 13, 11]] = -0.6 * (x - 0.5) + wobble[0], 0.4 * (y - 0.5) + wobble[1], 0.12
        return f

    slopes = []
    for _ in range(20):
        rows = [(sample(*s, wobble), (s[0] * 1920, s[1] * 1080))
                for s in TRAIN for wobble in [rng.normal(0, 0.08, 2)] for _ in range(5)]
        model = GazeModel.fit_head([r[0] for r in rows], [r[1] for r in rows], SCREEN, 0)
        slopes.append((model.locate(sample(0.5, 1))[1] - model.locate(sample(0.5, 0))[1]) / 1080)
    assert np.median(slopes) == pytest.approx(1, abs=0.15)


def test_unreadable_pitch_falls_back_to_the_standard_gain():
    # 上下の向きが点の位置とほぼ関係なく出た校正。以前は感度が何十倍にもなり、輪が端から端へ飛んだ
    rng = np.random.default_rng(9)
    rows = []
    for x, y in TRAIN:
        f = np.zeros(NUM_FEATURES)
        f[[12, 13, 11]] = -0.6 * x, 0.01 * y + rng.normal(0, 0.1), 0.12
        rows.append((f, (x * 1920, y * 1080)))
    model = GazeModel.fit_head([r[0] for r in rows], [r[1] for r in rows], SCREEN, 0)
    standard = GazeModel.default_head(SCREEN, 0).gains
    assert model.gains[1] == pytest.approx(standard[1])
    assert model.gains[0] == pytest.approx(-1920 * 0.12 / 0.6, rel=0.01)


def test_head_model_reads_the_direction_wherever_the_head_is():
    def aimed(x, y, scale=1.0, shift=(0, 0)):
        """画面の (x, y) に顔を向けた姿。x, y は -0.5〜0.5。"""
        return extract(head(-0.6 * x, 0.4 * y, 60 * scale, shift), 640, 480).features

    # 校正中は、向きにつられて頭の位置も動く
    spots = [(x, y) for x in (-0.45, 0, 0.45) for y in (-0.45, 0, 0.45)]
    model = GazeModel.fit_head([aimed(x, y, shift=(-30 * x, 15 * y)) for x, y in spots],
                               [((x + 0.5) * 1920, (y + 0.5) * 1080) for x, y in spots], SCREEN, 0)
    for shift in [(0, 0), (-180, 0), (180, 0), (0, -120), (0, 120)]:
        assert math.dist(model.locate(aimed(0.3, -0.3, shift=shift)), (0.8 * 1920, 0.2 * 1080)) < 60
    # 2 倍離れると、同じ角度で 2 倍遠くを指す
    assert model.locate(aimed(0.2, 0, scale=0.5))[0] == pytest.approx(0.9 * 1920, abs=60)


def test_advice_flags_small_and_turned_faces():
    def gaze(span, yaw):
        f = np.zeros(NUM_FEATURES)
        f[11], f[6] = span, yaw
        return Gaze(f, 0.3)

    assert "近づく" in advice(gaze(0.075, 0)) and "斜め" in advice(gaze(0.2, -0.43))
    assert "良好" in advice(gaze(0.2, 0.1)) and "見つかりません" in advice(None)


def test_still_detector_waits_for_the_point_to_settle():
    d = StillDetector(0.3, 50)
    assert not any(d.update((100 * i, 0), i / 10) for i in range(10))
    assert not d.update((900, 0), 1.1)
    assert d.update((910, 0), 1.3)
