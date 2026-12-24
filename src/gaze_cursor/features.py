"""顔ランドマーク(3D・ピクセル単位)から視線特徴量を作る。"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# (目尻/目頭の左, 右, 虹彩中心, 上まぶた, 下まぶた)。左右は画像上の向き。
EYES = ((33, 133, 468, 159, 145), (362, 263, 473, 386, 374))
FOREHEAD, CHIN = 10, 152
NUM_FEATURES = 14
GAZE_FEATURES = 12  # 視線モードはここまでを使う
SPAN, YAW, PITCH = 11, 12, 13

_SHAPE = np.loadtxt(Path(__file__).with_name("face_shape.csv"), delimiter=",", encoding="utf-8")
SHAPE_IDS = _SHAPE[:, 0].astype(int)
SHAPE = _SHAPE[:, 1:] - _SHAPE[:, 1:].mean(axis=0)


@dataclass(frozen=True)
class Gaze:
    features: np.ndarray
    openness: float  # まぶたの開き / 目の幅


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def direction(points: np.ndarray) -> tuple[float, float]:
    """顔の左右・上下の向き(ラジアン、右と下が正)。

    鼻、顎、頬骨、額、輪郭など約 360 点に、一般的な顔の形を回して最もよく重なる角度を求める。
    額と顎だけで測ると、斜めから写って上を向いたときに 35 度ほどで頭打ちになる。
    """
    seen = points[SHAPE_IDS]
    u, _, vt = np.linalg.svd((seen - seen.mean(axis=0)).T @ SHAPE)
    turn = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    x, y, z = -turn[:, 2]  # 顔の正面の向き
    return math.atan2(x, -z), math.atan2(y, math.hypot(x, z))


def extract(points: np.ndarray, width: int, height: int) -> Gaze:
    """points は (478, 3)。頭の向きに沿った座標系で虹彩の位置を測る。

    虹彩を検出していない (468, 3) なら、虹彩の特徴量は 0 にする。
    """
    x_axis = _unit(points[263] - points[33])
    down = points[CHIN] - points[FOREHEAD]
    y_axis = _unit(down - np.dot(down, x_axis) * x_axis)

    iris, lids = [], []
    for left, right, center, top, bottom in EYES:
        eye_width = max(float(np.linalg.norm(points[right] - points[left])), 1e-9)
        middle = (points[left] + points[right]) / 2
        offset = (points[center] if center < len(points) else middle) - middle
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
        *direction(points),
    ]
    return Gaze(np.array([*iris, *lids, *head], dtype=float), min(lids))
