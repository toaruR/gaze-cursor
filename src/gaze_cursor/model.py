"""視線または頭の特徴量 → 画面座標の回帰モデル。"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import HEAD

# 特徴量ごとの標準偏差の下限。校正中ほぼ動かなかった量(頭の位置など)が
# 極端に拡大され、少し動いただけでカーソルが飛ぶのを防ぐ。
SCALE_FLOOR = np.array([0.02] * 4 + [0.03] * 2 + [0.08] * 3 + [0.05] * 3)
HEAD_FLOOR = 0.005
HEAD_ALPHA = 0.05  # 実測した頭の動きで選んだ値
ALPHAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def bounds(monitors) -> tuple[int, int, int, int]:
    """全モニターを囲む (左, 上, 右, 下)。"""
    left, top, right, bottom = zip(*monitors)
    return min(left), min(top), max(right), max(bottom)


def _frame(monitors) -> tuple[np.ndarray, np.ndarray]:
    left, top, right, bottom = bounds(monitors)
    return np.array([left, top], float), np.array([right - left, bottom - top], float)


def _expand(z: np.ndarray) -> np.ndarray:
    """線形項に、両目平均の虹彩位置の 2 次項を足す。"""
    x = (z[:, 0] + z[:, 2]) / 2
    y = (z[:, 1] + z[:, 3]) / 2
    return np.column_stack([np.ones(len(z)), z, x * x, y * y, x * y])


def _solve(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    penalty = np.eye(a.shape[1]) * alpha * len(a)
    penalty[0, 0] = 0  # 切片は縮めない
    return np.linalg.solve(a.T @ a + penalty, a.T @ b)


@dataclass
class GazeModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    monitors: tuple[tuple[int, int, int, int], ...]  # 校正したモニターの (左, 上, 右, 下)。先頭は主モニター
    camera: int
    blink_threshold: float
    mode: str = "gaze"
    reach: tuple[tuple[int, int, int, int], ...] = ()  # 動ける範囲。空なら校正したモニターだけ。保存しない

    @classmethod
    def fit(cls, samples, targets, groups, openness, monitors, camera) -> "GazeModel":
        """groups は校正点の番号。正則化の強さは校正点を 1 つずつ抜いて選ぶ。"""
        samples = np.asarray(samples, float)
        origin, size = _frame(monitors)
        goals = (np.asarray(targets, float) - origin) / size
        groups = np.asarray(groups)
        mean = np.median(samples, axis=0)
        scale = np.maximum(samples.std(axis=0), SCALE_FLOOR)
        design = _expand((samples - mean) / scale)

        def error(alpha: float) -> float:
            total = 0.0
            for group in np.unique(groups):
                held = groups == group
                weights = _solve(design[~held], goals[~held], alpha)
                miss = (design[held] @ weights - goals[held]) * size
                total += float(np.linalg.norm(miss, axis=1).mean())
            return total

        weights = _solve(design, goals, min(ALPHAS, key=error))
        return cls(mean, scale, weights, tuple(monitors), camera, float(np.median(openness)) * 0.55)

    @classmethod
    def fit_head(cls, samples, targets, monitors, camera) -> "GazeModel":
        """頭の向きと位置だけの 1 次式。目は揺れが大きく、足すと悪化したので使わない。"""
        samples = np.asarray(samples, float)[:, HEAD]
        origin, size = _frame(monitors)
        goals = (np.asarray(targets, float) - origin) / size
        mean = np.median(samples, axis=0)
        scale = np.maximum(samples.std(axis=0), HEAD_FLOOR)
        z = (samples - mean) / scale
        weights = _solve(np.column_stack([np.ones(len(z)), z]), goals, HEAD_ALPHA)
        return cls(mean, scale, weights, tuple(monitors), camera, 0.0, "head")

    @property
    def height(self) -> int:
        """主モニターの高さ。距離や揺れの大小はこれを基準にする。"""
        return self.monitors[0][3] - self.monitors[0][1]

    def locate(self, features: np.ndarray) -> tuple[float, float]:
        """画面の外も含む推定位置。"""
        features = np.asarray(features, float)
        if self.mode == "head":
            z = (features[HEAD] - self.mean) / self.scale
            x, y = np.array([1.0, *z]) @ self.weights
        else:
            z = ((features - self.mean) / self.scale)[None]
            x, y = (_expand(z) @ self.weights)[0]
        origin, size = _frame(self.monitors)
        return float(origin[0] + x * size[0]), float(origin[1] + y * size[1])

    def predict(self, features: np.ndarray, offset=(0.0, 0.0)) -> tuple[float, float]:
        """ずれを足し、どのモニターにも入らなければ最も近いモニターの端に収める。"""
        x, y = (value + shift for value, shift in zip(self.locate(features), offset))
        inside = [
            (min(max(x, left), right - 1.0), min(max(y, top), bottom - 1.0))
            for left, top, right, bottom in self.reach or self.monitors
        ]
        return min(inside, key=lambda point: math.dist(point, (x, y)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items() if k != "reach"}
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "GazeModel":
        data = json.loads(path.read_text(encoding="utf-8"))
        for key in ("mean", "scale", "weights"):
            data[key] = np.array(data[key], float)
        if "screen" in data:  # 主モニターだけに対応していた頃の校正結果
            data["monitors"] = [(0, 0, *data.pop("screen"))]
        data["monitors"] = tuple(tuple(rect) for rect in data["monitors"])
        return cls(**data)
