import numpy as np
import pytest

from gaze_cursor.features import Gaze
from gaze_cursor.glide import Glider
from gaze_cursor.runner import run


class Model:
    height, blink_threshold = 1000, 0.2

    def __init__(self, mode="gaze"):
        self.mode = mode

    def locate(self, features):
        return tuple(features)

    def predict(self, features, offset=(0, 0)):
        return features[0] + offset[0], features[1] + offset[1]


class Win:
    def __init__(self):
        self.pos, self.keys = (500, 500), {}

    def Hotkey(self, letter):
        class Key:
            def pressed(_):
                return self.keys.pop(letter, False)
        return Key()

    def cursor(self):
        return self.pos

    def move(self, x, y):
        self.pos = round(x), round(y)


class Tracker:
    """steps を 1 フレームずつ再生し、終わったら終了キーを押す。"""

    def __init__(self, win, steps):
        self.win, self.steps, self.now, self.trace = win, iter(steps), 0.0, []
        self.rates = []

    rate = 30

    def read(self, analyze=True):
        self.rates.append(self.rate)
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


def test_cursor_reaches_gaze():
    win, _ = play([look(100, 100)] * 60)
    assert np.hypot(win.pos[0] - 100, win.pos[1] - 100) <= 12


def test_blink_and_missing_face_do_not_move():
    win, _ = play([look(100, 100, 0.05)] * 30 + [None] * 30)
    assert win.pos == (500, 500)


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


@pytest.mark.parametrize("mode", ["gaze", "head"])
def test_jump_ignores_near_points_and_moves_to_far_ones(mode):
    near, _ = play([look(600, 500)] * 60, mode, jump=0.15)
    assert near.pos == (500, 500)
    far, _ = play([look(800, 500)] * 60, mode, jump=0.15)
    assert np.hypot(far.pos[0] - 800, far.pos[1] - 500) <= 12


def test_jump_follows_a_moving_head_to_its_final_point_then_holds():
    sweep = [look(500 + 400 * i / 30, 500) for i in range(31)]
    win, tracker = play(sweep + [look(900, 500)] * 60 + [look(800, 500)] * 60, "head", jump=0.15)
    assert abs(tracker.trace[90][0] - 900) <= 30
    assert win.pos == tracker.trace[90]


def test_jump_keeps_a_small_manual_correction():
    def steps(win):
        def nudge():
            win.pos = (850, 550)
            return look(800, 500)
        return [look(800, 500)] * 60 + [nudge] + [look(800, 500)] * 90

    win, _ = play(steps, "head", jump=0.15)
    assert win.pos == (850, 550)


class Marker:
    def __init__(self):
        self.at = None

    def show(self, x, y):
        self.at = x, y

    def hide(self):
        self.at = None


def test_marker_shows_the_point_while_the_cursor_is_held_or_moved_by_hand():
    def steps(win):
        def grab():
            win.pos = (520, 500)
            return look(600, 500)
        return [look(600, 500)] * 30 + [grab] * 5

    marker = Marker()
    win, _ = play(steps, "head", jump=0.15, marker=marker)
    assert win.pos == (520, 500) and marker.at == pytest.approx((600, 500))


def test_marker_hides_when_paused_or_the_face_is_lost():
    def pause(win):
        def press():
            win.keys["G"] = True
            return look(600, 500)
        return [look(600, 500)] * 5 + [press, look(600, 500)]

    for steps in (pause, [look(600, 500)] * 5 + [lambda: None] * 30):
        marker = Marker()
        play(steps, "head", marker=marker)
        assert marker.at is None


def test_glide_moves_gradually_to_the_point_without_overshoot():
    win, tracker = play([look(900, 500)] * 60, "head", jump=0.15, glide=0.35)
    xs = np.array([p[0] for p in tracker.trace])
    assert np.all(np.diff(xs) >= 0) and np.diff(xs).max() < 150
    assert len(set(xs)) > 6 and abs(xs[15] - 900) <= 5 and win.pos == (900, 500)


def test_hand_movement_cancels_a_glide():
    def steps(win):
        def grab():
            win.pos = (300, 300)
            return look(900, 500)
        return [look(900, 500)] * 4 + [grab] + [look(900, 500)] * 20

    win, _ = play(steps, "head", jump=0.15, glide=0.35)
    assert win.pos == (300, 300)


def test_slow_hand_movement_is_noticed_between_quick_steps():
    win = Win()
    glider = Glider(win, 0.35, lambda: 0.0)
    for _ in range(5):
        win.move(win.pos[0] + 1, win.pos[1])
        glider.step()
    assert glider.touched() and not glider.touched()


@pytest.mark.parametrize("glide", [0.0, 0.35])
def test_cursor_put_back_without_input_is_not_taken_for_a_hand(glide):
    class Reverting(Win):
        moves = 0

        def move(self, x, y):
            self.before = self.pos
            super().move(x, y)
            self.moves += 1

    win, now = Reverting(), [0.0]
    glider = Glider(win, glide, lambda: now[0])
    glider.go((900, 500))
    for i in range(80):
        now[0] += 1 / 120
        glider.step()
        if win.moves and i % 3 == 0 and i < 75:
            win.pos = win.before
    assert not glider.touched() and win.pos == (900, 500)


def test_report_tells_how_far_the_point_went_and_where_the_face_was_lost(capsys):
    play([look(500, 500), look(600, -300), lambda: None, look(500, 400)], "head")
    out = capsys.readouterr().out
    assert "縦 -300〜500px" in out
    assert "見失う直前の縦位置 -300" in out


def test_analysis_slows_down_while_nothing_moves():
    def steps(win):
        def pause():
            win.keys["G"] = True
            return look(900, 500)
        return ([look(500, 500)] * 60 + [look(900, 500)] * 5 + [pause] + [look(900, 500)] * 3
                + [pause] + [look(900, 500)] * 3 + [lambda: None] * 30)

    _, tracker = play(steps, "head")
    assert tracker.rates[20] == 30 and tracker.rates[59] == 10  # 止まって 1 秒で減らす
    assert tracker.rates[64] == 30  # 動いたら戻す
    assert tracker.rates[68] == 10 and tracker.rates[72] == 30  # 一時停止と再開
    assert tracker.rates[-1] == 5  # 顔が見えない
    _, tracker = play([look(500, 500)] * 60, "gaze", fps=20)
    assert set(tracker.rates[2:]) == {20}
