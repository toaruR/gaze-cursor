"""カーソルを目標まで滑らかに動かし、手で動かされたら譲る。"""

import math
import threading
import time
from collections import deque
from contextlib import contextmanager

TOLERANCE = 3  # px。置いた位置からこれより離れていたら、手で動かされたとみなす


class Glider:
    """step() を呼ぶたびに少し進む。目標は移動の途中で変えてよい。

    臨界減衰のばねで近づけるので、動き出しと止まり際がなめらかで、行き過ぎない。
    """

    def __init__(self, win, seconds: float, clock):
        self._win, self._clock = win, clock
        # 距離の 99% を seconds 秒で進む強さ: (1 + x)exp(-x) = 0.01 の解が約 6.64
        self._pull = 6.64 / seconds if seconds else math.inf
        self._lock = threading.RLock()
        self.stop()

    def stop(self) -> None:
        """移動をやめ、今のカーソル位置を基準にし直す。"""
        with self._lock:
            self._placed = self._win.cursor()
            self._recent = deque(maxlen=9)  # 最近の 3 回の移動で、置く前・置こうとした・置いた位置
            self._target = None
            self._touched = False

    def touched(self) -> bool:
        """前回の確認以降に、手で動かされたか。"""
        with self._lock:
            touched, self._touched = self._touched, False
            return touched

    def goal(self) -> tuple[float, float] | None:
        """移動中なら行き先、止まっていれば今の位置。"""
        with self._lock:
            return self._target or self._win.cursor()

    def go(self, target: tuple[float, float]) -> None:
        with self._lock:
            if self._target is None:
                self._at = self._win.cursor() or target
                self._speed = (0.0, 0.0)
                self._time = self._clock()
            self._target = target

    def step(self) -> None:
        with self._lock:
            at = self._win.cursor()
            if at is None:  # ロック画面など
                return
            if self._placed is None:
                self._placed = at
            # 小さなずれでは基準を更新しない。更新すると、ゆっくりした手の動きを見落とす
            # 置いた直後に、物理入力がないのにちょうど少し前の位置へ戻ることがある(原因は不明、実測で約 15%)。
            # 手の操作ではないので置き直す
            reverted = at in self._recent and at != self._placed
            if not reverted and math.dist(at, self._placed) > TOLERANCE:
                self._recent.clear()
                self._placed, self._target, self._touched = at, None, True
                return
            if self._target is not None:
                now = self._clock()
                self._advance(now - self._time)
                self._time = now
            elif not reverted:
                return
            self._win.move(*self._at)
            self._placed = self._win.cursor() or self._placed
            self._recent += at, tuple(round(v) for v in self._at), self._placed

    def _advance(self, dt: float) -> None:
        if math.isfinite(self._pull):
            fade = math.exp(-self._pull * dt)
            gap = [a - t for a, t in zip(self._at, self._target)]
            push = [(s + self._pull * g) * dt for s, g in zip(self._speed, gap)]
            self._speed = tuple((s - self._pull * p) * fade for s, p in zip(self._speed, push))
            self._at = tuple(t + (g + p) * fade for t, g, p in zip(self._target, gap, push))
            if math.dist(self._at, self._target) > 0.5:
                return
        self._at, self._target = self._target, None

    @contextmanager
    def running(self, tick: float):
        """カメラのコマ間も動かすため、別スレッドで tick 秒ごとに step() を呼ぶ。"""
        done = False

        def loop():
            while not done:
                self.step()
                time.sleep(tick)

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        try:
            yield
        finally:
            done = True
            thread.join()
