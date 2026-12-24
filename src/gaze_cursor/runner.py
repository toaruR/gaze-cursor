"""視線でカーソルを動かす本体のループ。"""

import math
import time

from . import win as real_win
from .control import DwellClicker, FixationFilter

LOST_RESET = 0.5  # 顔を見失ってからこの秒数で平滑化をやり直す


def run(tracker, model, *, dwell=None, hold=1.0, preview=False,
        win=real_win, clock=time.monotonic) -> None:
    toggle, leave = win.Hotkey("G"), win.Hotkey("Q")
    height = model.screen[1]
    smooth = FixationFilter(jump=height * 0.22)
    clicker = DwellClicker(dwell, radius=height * 0.06) if dwell else None
    active = True
    placed = win.cursor()  # 最後に自分が置いた位置。違っていれば手で動かされた
    manual_until = 0.0
    last_seen = clock()

    def restart():
        smooth.reset()
        if clicker:
            clicker.reset()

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
                x, y = smooth(model.predict(gaze.features))
                if math.dist((x, y), at) > height * 0.01:
                    win.move(x, y)
                    placed = win.cursor() or placed
                if clicker and clicker.update((x, y), now):
                    win.click()
        if preview:
            tracker.preview(state)
