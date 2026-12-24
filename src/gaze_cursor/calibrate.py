"""全画面に点を出し、見ている間の特徴量を集めて回帰モデルを作る。"""

import math
import time
import tkinter as tk

import numpy as np

from . import win
from .features import PITCH, YAW
from .model import GazeModel

GRID = [(x, y) for y in (0.05, 0.5, 0.95) for x in (0.05, 0.5, 0.95)]
INNER = [(0.27, 0.27), (0.73, 0.27), (0.27, 0.73), (0.73, 0.73)]
TRAIN = GRID + INNER
CHECK = [(0.4, 0.2), (0.8, 0.45), (0.2, 0.6), (0.6, 0.8)]  # 学習に使わず誤差だけ測る
ALIGN = [(0.5, 0.5), (0.5, 0.12), (0.5, 0.88)]
SETTLE, CAPTURE, TIMEOUT = 0.9, 1.1, 8.0
HEAD_SETTLE = 1.4  # 頭は目より動くのが遅いので、その分長く待つ倍率
MIN_SAMPLES = 8


class CalibrationError(RuntimeError):
    pass


def clean(gazes: list) -> list:
    """まばたきと、中央値から大きく外れたフレームを捨てる。"""
    typical = np.median([g.openness for g in gazes])
    gazes = [g for g in gazes if g.openness > typical * 0.7]
    iris = np.array([g.features[:4] for g in gazes])
    distance = np.linalg.norm(iris - np.median(iris, axis=0), axis=1)
    limit = max(float(np.median(distance)) * 3, 0.01)
    return [g for g, d in zip(gazes, distance) if d <= limit]


def advice(gaze) -> str:
    """精度が落ちる写り方なら直し方を返す。"""
    if gaze is None:
        return "顔が見つかりません"
    if gaze.features[11] < 0.12:
        return "顔が小さく写っています。カメラに近づくと精度が上がります"
    if abs(gaze.features[6]) > 0.25:
        return "顔が斜めに写っています。カメラを正面に置くと精度が上がります"
    return "顔の写り方は良好です"


class Screen:
    def __init__(self, size: tuple[int, int]):
        self.size = size
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.geometry(f"{size[0]}x{size[1]}+0+0")
        self.root.attributes("-topmost", True)
        self.canvas = tk.Canvas(self.root, bg="#101418", highlightthickness=0, cursor="none")
        self.canvas.pack(fill="both", expand=True)
        self.root.update()
        self.root.focus_force()

    def refresh(self) -> None:
        self.root.update()
        # 枠なし窓は入力の焦点を得られないことがあるので、キーの状態を直接見る
        if win.key_down(win.VK_ESCAPE):
            raise CalibrationError("校正を中止しました。")

    def text(self, message: str) -> None:
        self.canvas.delete("all")
        self.canvas.create_text(
            self.size[0] // 2, self.size[1] // 2, text=message, fill="#e6edf3",
            font=("Yu Gothic UI", 24), justify="center",
        )

    def dot(self, x: float, y: float, progress: float) -> None:
        self.canvas.delete("all")
        radius = 28 - 20 * progress
        self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill="#2f81f7", width=0)
        self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="white", width=0)


def _collect(screen: Screen, tracker, spot: tuple[float, float], settle: float | None = None) -> tuple[tuple[float, float], list]:
    target = spot[0] * screen.size[0], spot[1] * screen.size[1]
    settle = SETTLE if settle is None else settle
    shown = time.monotonic()
    first, gazes = None, []
    while True:
        now = time.monotonic()
        screen.dot(*target, 0.0 if first is None else min((now - first) / CAPTURE, 1.0))
        screen.refresh()
        gaze = tracker.read()
        now = time.monotonic()
        if now - shown >= settle and gaze is not None:
            first = first or now
            gazes.append(gaze)
        if first is not None and now - first >= CAPTURE and len(gazes) >= MIN_SAMPLES:
            kept = clean(gazes)
            if len(kept) >= MIN_SAMPLES // 2:
                return target, kept
        if now - shown > TIMEOUT:
            raise CalibrationError("顔を検出できません。明るさとカメラの向きを確認してください。")


def align_offset(tracker, model: GazeModel) -> tuple[float, float]:
    """点を見てもらい、推定位置に足すべきずれ(px)を返す。

    頭モードは中央の 1 点で縦横を直す。視線モードは中央・上・下の 3 点で縦だけ直す。
    視線モードの横は直さない。中央付近だけ横に大きく外れる癖が出ることがあり、それを全体に足すと
    かえって悪化する(実測で平均誤差 339px → 910px)。
    """
    settle = SETTLE * (HEAD_SETTLE if model.mode == "head" else 1)
    screen = Screen(model.screen)
    gaps = []
    try:
        for spot in ALIGN[:1] if model.mode == "head" else ALIGN:
            target, gazes = _collect(screen, tracker, spot, settle)
            seen = np.median([model.locate(g.features) for g in gazes], axis=0)
            gaps.append(np.subtract(target, seen))
    finally:
        screen.root.destroy()
    x, y = (float(v) for v in np.mean(gaps, axis=0))
    if model.mode == "gaze":
        x = 0.0
    # 頭モードは座り直しで大きくずれるのが普通なので、広く認める
    if math.hypot(x, y) > model.screen[1] * (1.5 if model.mode == "head" else 0.4):
        raise CalibrationError("ずれが大きすぎます。点を見てやり直すか、`gaze-cursor calibrate` で校正し直してください。")
    return x, y


def calibrate(tracker, size: tuple[int, int], camera: int, mode: str = "gaze") -> tuple[GazeModel, float]:
    """モデルと、確認用の点での平均誤差(px)を返す。"""
    settle = SETTLE * (HEAD_SETTLE if mode == "head" else 1)
    screen = Screen(size)
    try:
        while not win.key_down(win.VK_SPACE):
            message = advice(tracker.read())
            screen.text(
                ("青い点に鼻先を向けるように、顔ごと動かして追ってください。\n\n" if mode == "head"
                 else "青い点の中心を目で追ってください。頭は楽な位置のままで構いません。\n\n")
                + message
                + "\n\nSpace で開始  /  Esc で中止"
            )
            screen.refresh()

        samples, targets, groups, openness = [], [], [], []
        for group, spot in enumerate(GRID if mode == "head" else TRAIN):
            target, gazes = _collect(screen, tracker, spot, settle)
            for gaze in gazes:
                samples.append(gaze.features)
                targets.append(target)
                groups.append(group)
                openness.append(gaze.openness)
        if mode == "head":
            centers = np.array([
                np.median(np.array(samples)[np.array(groups) == group], axis=0)
                for group in range(len(GRID))
            ])
            if np.ptp(centers[:, YAW]) < 0.08 or np.ptp(centers[:, PITCH]) < 0.04:
                raise CalibrationError("頭の動きが小さすぎます。目だけでなく、顔ごと点に向けてください。")
            model = GazeModel.fit_head(samples, targets, size, camera)
        else:
            model = GazeModel.fit(samples, targets, groups, openness, size, camera)

        errors = []
        for spot in CHECK:
            target, gazes = _collect(screen, tracker, spot, settle)
            guess = np.median([model.predict(g.features) for g in gazes], axis=0)
            errors.append(math.dist(guess, target))
        return model, float(np.mean(errors))
    finally:
        screen.root.destroy()
