"""視線または頭の特徴量 → 画面座標の回帰モデル。"""

import json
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
    screen: tuple[int, int]
    camera: int
    blink_threshold: float
    mode: str = "gaze"

    @classmethod
    def fit(cls, samples, targets, groups, openness, screen, camera) -> "GazeModel":
        """groups は校正点の番号。正則化の強さは校正点を 1 つずつ抜いて選ぶ。"""
        samples = np.asarray(samples, float)
        size = np.asarray(screen, float)
        goals = np.asarray(targets, float) / size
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
        return cls(mean, scale, weights, tuple(screen), camera, float(np.median(openness)) * 0.55)

    @classmethod
    def fit_head(cls, samples, targets, screen, camera) -> "GazeModel":
        """頭の向きと位置だけの 1 次式。目は揺れが大きく、足すと悪化したので使わない。"""
        samples = np.asarray(samples, float)[:, HEAD]
        goals = np.asarray(targets, float) / np.asarray(screen, float)
        mean = np.median(samples, axis=0)
        scale = np.maximum(samples.std(axis=0), HEAD_FLOOR)
        z = (samples - mean) / scale
        weights = _solve(np.column_stack([np.ones(len(z)), z]), goals, HEAD_ALPHA)
        return cls(mean, scale, weights, tuple(screen), camera, 0.0, "head")

    def locate(self, features: np.ndarray) -> tuple[float, float]:
        """画面の外も含む推定位置。"""
        features = np.asarray(features, float)
        if self.mode == "head":
            z = (features[HEAD] - self.mean) / self.scale
            x, y = np.array([1.0, *z]) @ self.weights
        else:
            z = ((features - self.mean) / self.scale)[None]
            x, y = (_expand(z) @ self.weights)[0]
        width, height = self.screen
        return float(x * width), float(y * height)

    def predict(self, features: np.ndarray, offset=(0.0, 0.0)) -> tuple[float, float]:
        """ずれを足してから画面内に収める。"""
        return tuple(
            min(max(value + shift, 0.0), size - 1.0)
            for value, shift, size in zip(self.locate(features), offset, self.screen)
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "GazeModel":
        data = json.loads(path.read_text(encoding="utf-8"))
        for key in ("mean", "scale", "weights"):
            data[key] = np.array(data[key], float)
        data["screen"] = tuple(data["screen"])
        return cls(**data)
