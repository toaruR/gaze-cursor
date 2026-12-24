"""視線でカーソルを動かす本体のループ。"""

import math
import time
from contextlib import nullcontext

from . import win as real_win
from .control import FixationFilter, OneEuroFilter, StillDetector
from .glide import Glider

LOST_RESET = 0.5  # 顔を見失ってからこの秒数で平滑化をやり直す
SETTLE = 0.3  # 推定位置がこの秒数とどまったら、移動が終わったとみなす


class Report:
    """動かない原因を調べるための、推定位置の範囲と顔を見失った割合。"""

    def __init__(self):
        self.points, self.frames, self.lost = [], 0, []

    def add(self, point) -> None:
        self.frames += 1
        if point is not None:
            self.points.append(point)
        elif self.points:
            self.lost.append(self.points[-1][1])

    def show(self) -> None:
        if not self.points:
            return
        (left, right), (top, bottom) = ((min(axis), max(axis)) for axis in zip(*self.points))
        text = (f"推定位置の範囲(画面内に収める前): 横 {left:.0f}〜{right:.0f}、縦 {top:.0f}〜{bottom:.0f}px。"
                f"顔が見えた割合 {len(self.points) / self.frames:.0%}")
        if self.lost:
            text += f"。見失う直前の縦位置 {min(self.lost):.0f}〜{max(self.lost):.0f}px"
        print(text, flush=True)


def run(tracker, model, *, jump=0.0, glide=0.0, tick=None, hold=1.0, preview=False,
        measure=None, marker=None, win=real_win, clock=time.monotonic) -> None:
    """推定位置がカーソルから離れたら、カーソルを推定位置へ動かす。

    jump は動かし始める距離(主モニターの高さに対する比)。0 なら常に追従する。
    glide は移動にかける秒数。tick を渡すと、カメラのコマ間もその秒数ごとに動かす。
    measure は「見た目と推定のずれ」を測る関数。失敗時は RuntimeError を投げる。
    marker は推定位置のしるし(show / hide を持つもの)。
    """
    glider = Glider(win, glide, clock)
    report = Report()
    try:
        with glider.running(tick) if tick else nullcontext():
            _loop(tracker, model, glider, report, jump, hold, preview, measure, marker, win, clock)
    finally:
        report.show()


def _loop(tracker, model, glider, report, jump, hold, preview, measure, marker, win, clock) -> None:
    toggle, leave, realign = win.Hotkey("G"), win.Hotkey("Q"), win.Hotkey("C")
    height = model.height
    if model.mode == "head":
        smooth, dead_zone, radius = OneEuroFilter(height), height * 0.001, height * 0.03
    else:
        smooth = FixationFilter(jump=height * 0.22)
        dead_zone, radius = height * 0.01, height * 0.06
    settled = StillDetector(SETTLE, radius=radius)
    active = True
    following = False  # 離れたので推定位置へ移動している最中
    offset = (0.0, 0.0)
    manual_until = 0.0
    last_seen = clock()

    def restart():
        nonlocal following
        following = False
        smooth.reset()
        if marker:
            marker.hide()

    def align(offset):
        glider.stop()
        restart()
        try:
            offset = measure(tracker, model)
            print(f"位置合わせ完了(補正 {offset[0]:+.0f}, {offset[1]:+.0f}px)", flush=True)
        except RuntimeError as error:
            print(f"位置合わせは反映していません: {error}", flush=True)
        glider.stop()
        return offset

    if measure:
        offset = align(offset)
        last_seen = clock()

    while True:
        gaze = tracker.read()
        now = clock()
        if leave.pressed():
            return
        if toggle.pressed():
            active = not active
            restart()
            glider.stop()
            print("再開" if active else "一時停止", flush=True)

        if realign.pressed() and measure:
            offset = align(offset)
            last_seen = clock()
            continue

        glider.step()
        if glider.touched():
            manual_until = now + hold
            following = False

        if active:
            report.add(None if gaze is None else [
                value + shift for value, shift in zip(model.locate(gaze.features), offset)])

        state = "ON" if active else "PAUSED"
        if gaze is None:
            state = "NO FACE"
            if now - last_seen > LOST_RESET:
                restart()
        else:
            last_seen = now
            if active and gaze.openness >= model.blink_threshold:
                point = smooth(model.predict(gaze.features, offset), now)
                if marker:
                    marker.show(*point)
                goal = glider.goal()
                if goal and now >= manual_until:
                    distance = math.dist(point, goal)
                    if not following and distance > height * jump:
                        following = True
                        settled.reset()
                    if following:
                        if distance > dead_zone:
                            glider.go(point)
                            glider.step()
                        # 動きの途中の位置で止めないよう、落ち着くまで行き先を更新し続ける
                        if settled.update(point, now):
                            following = False
        if preview:
            tracker.preview(state)
