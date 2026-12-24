"""カーソルの平滑化と注視クリックの判定。OS には触らない。"""

import math
from collections import deque
from statistics import median


class FixationFilter:
    """注視中は平均を取って止め、視線が大きく移ったときだけ一気に飛ばす。

    Webカメラの視線推定はフレームごとの揺れが大きく、速度で平滑化の強さを変える方式
    (One Euro など)では揺れを移動と誤認する。直近の中央値で移動したかを判定する。
    """

    def __init__(self, jump: float, window: int = 7, memory: int = 20):
        self.jump, self.memory = jump, memory
        self._recent = deque(maxlen=window)
        self.reset()

    def reset(self) -> None:
        self._recent.clear()
        self._value = None
        self._count = 0

    def __call__(self, point: tuple[float, float], now: float) -> tuple[float, float]:
        self._recent.append(point)
        center = tuple(median(axis) for axis in zip(*self._recent))
        if self._value is None or math.dist(center, self._value) > self.jump:
            self._value, self._count = center, 1
        else:
            self._count = min(self._count + 1, self.memory)
            self._value = tuple(v + (c - v) / self._count for v, c in zip(self._value, center))
        return self._value


class OneEuroFilter:
    """止めている間は強く、速く動かすほど弱く平滑化する。揺れの小さい頭の動き向け。"""

    def __init__(self, height: float, min_cutoff: float = 0.4, beta: float = 0.5):
        self.height, self.min_cutoff, self.beta = height, min_cutoff, beta
        self.reset()

    def reset(self) -> None:
        self._time = None
        self._value = (0.0, 0.0)
        self._speed = (0.0, 0.0)  # 画面高さ / 秒

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))

    def __call__(self, point: tuple[float, float], now: float) -> tuple[float, float]:
        if self._time is None:
            self._time, self._value = now, point
            return point
        dt = max(now - self._time, 1e-3)
        a = self._alpha(1.0, dt)
        self._speed = tuple(
            s + a * ((p - v) / dt / self.height - s)
            for s, p, v in zip(self._speed, point, self._value)
        )
        a = self._alpha(self.min_cutoff + self.beta * math.hypot(*self._speed), dt)
        self._value = tuple(v + a * (p - v) for v, p in zip(self._value, point))
        self._time = now
        return self._value


class DwellClicker:
    """同じ場所を seconds 秒見続けたら 1 回だけ True を返す。離れるまで再発火しない。"""

    def __init__(self, seconds: float, radius: float):
        self.seconds, self.radius = seconds, radius
        self.reset()

    def reset(self) -> None:
        self._anchor = None
        self._since = 0.0
        self._fired = False

    def update(self, point: tuple[float, float], now: float) -> bool:
        if self._anchor is None or math.dist(point, self._anchor) > self.radius:
            self._anchor, self._since, self._fired = point, now, False
            return False
        if self._fired or now - self._since < self.seconds:
            return False
        self._fired = True
        return True
