"""視線でカーソルを動かす本体のループ。"""

import math
import time

from . import win as real_win
from .control import DwellClicker, FixationFilter, OneEuroFilter

LOST_RESET = 0.5  # 顔を見失ってからこの秒数で平滑化をやり直す


def run(tracker, model, *, dwell=None, hold=1.0, preview=False, measure=None,
        win=real_win, clock=time.monotonic) -> None:
    """measure は「見た目と推定のずれ」を測る関数。失敗時は RuntimeError を投げる。"""
    toggle, leave, realign = win.Hotkey("G"), win.Hotkey("Q"), win.Hotkey("C")
    height = model.screen[1]
    if model.mode == "head":
        smooth, dead_zone, radius = OneEuroFilter(height), height * 0.001, height * 0.03
    else:
        smooth = FixationFilter(jump=height * 0.22)
        dead_zone, radius = height * 0.01, height * 0.06
    clicker = DwellClicker(dwell, radius=radius) if dwell else None
    active = True
    offset = (0.0, 0.0)
    placed = win.cursor()  # 最後に自分が置いた位置。違っていれば手で動かされた
    manual_until = 0.0
    last_seen = clock()

    def restart():
        smooth.reset()
        if clicker:
            clicker.reset()

    def align(offset):
        try:
            offset = measure(tracker, model)
            print(f"位置合わせ完了(補正 {offset[0]:+.0f}, {offset[1]:+.0f}px)", flush=True)
        except RuntimeError as error:
            print(f"位置合わせは反映していません: {error}", flush=True)
        restart()
        return offset

    if measure:
        offset = align(offset)
        placed, last_seen = win.cursor(), clock()

    while True:
        gaze = tracker.read()
        now = clock()
        if leave.pressed():
            return
        if toggle.pressed():
            active = not active
            restart()
            placed = win.cursor()
            print("再開" if active else "一時停止", flush=True)

        if realign.pressed() and measure:
            offset = align(offset)
            placed, last_seen = win.cursor(), clock()
            continue

        at = win.cursor()
        if at and placed and math.dist(at, placed) > 3:
            manual_until = now + hold
            restart()
        if at:
            placed = at

        state = "ON" if active else "PAUSED"
        if gaze is None:
            state = "NO FACE"
            if now - last_seen > LOST_RESET:
                restart()
        else:
            last_seen = now
            blinking = gaze.openness < model.blink_threshold
            if active and at and now >= manual_until and not blinking:
                x, y = smooth(model.predict(gaze.features, offset), now)
                if math.dist((x, y), at) > dead_zone:
                    win.move(x, y)
                    placed = win.cursor() or placed
                if clicker and clicker.update((x, y), now):
                    win.click()
        if preview:
            tracker.preview(state)
