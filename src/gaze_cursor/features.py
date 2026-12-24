"""顔ランドマーク(3D・ピクセル単位)から視線特徴量を作る。"""

from dataclasses import dataclass

import numpy as np

# (目尻/目頭の左, 右, 虹彩中心, 上まぶた, 下まぶた)。左右は画像上の向き。
EYES = ((33, 133, 468, 159, 145), (362, 263, 473, 386, 374))
FOREHEAD, CHIN = 10, 152
NUM_FEATURES = 12
YAW, PITCH = 6, 7
HEAD = [YAW, PITCH, 9, 10]  # 頭の左右・上下の向きと、映像内の位置


@dataclass(frozen=True)
class Gaze:
    features: np.ndarray
    openness: float  # まぶたの開き / 目の幅


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def extract(points: np.ndarray, width: int, height: int) -> Gaze:
    """points は (478, 3)。頭の向きに沿った座標系で虹彩の位置を測る。"""
    x_axis = _unit(points[263] - points[33])
    down = points[CHIN] - points[FOREHEAD]
    y_axis = _unit(down - np.dot(down, x_axis) * x_axis)

    iris, lids = [], []
    for left, right, center, top, bottom in EYES:
        eye_width = max(float(np.linalg.norm(points[right] - points[left])), 1e-9)
        offset = points[center] - (points[left] + points[right]) / 2
        # 虹彩の z は当てにならないので画像平面の成分だけ使う
        iris += [
            float(np.dot(offset[:2], x_axis[:2])) / eye_width,
            float(np.dot(offset[:2], y_axis[:2])) / eye_width,
        ]
        lids.append(float(np.linalg.norm(points[bottom, :2] - points[top, :2])) / eye_width)

    middle = (points[33] + points[263]) / 2
    span = float(np.linalg.norm(points[263] - points[33]))
    head = [
        x_axis[2],  # 左右の向き
        y_axis[2],  # 上下の向き
        x_axis[1],  # 傾き
        middle[0] / width - 0.5,
        middle[1] / height - 0.5,
        span / width,  # 画面との距離
    ]
    return Gaze(np.array([*iris, *lids, *head], dtype=float), min(lids))
