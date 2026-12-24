"""全画面に点を出し、見ている間の特徴量を集めて回帰モデルを作る。"""

import math
import time
import tkinter as tk

import numpy as np

from . import win
from .features import PITCH, YAW
from .model import GazeModel, bounds

GRID = [(x, y) for y in (0.05, 0.5, 0.95) for x in (0.05, 0.5, 0.95)]
INNER = [(0.27, 0.27), (0.73, 0.27), (0.27, 0.73), (0.73, 0.73)]
TRAIN = GRID + INNER
CHECK = [(0.4, 0.2), (0.8, 0.45), (0.2, 0.6), (0.6, 0.8)]  # 学習に使わず誤差だけ測る
# 2 台目以降のモニターの点。長くなりすぎないよう減らす
EXTRA_TRAIN = [(0.05, 0.05), (0.95, 0.05), (0.5, 0.5), (0.05, 0.95), (0.95, 0.95)]
EXTRA_CHECK = [(0.3, 0.3), (0.7, 0.7)]
ALIGN = [(0.5, 0.5), (0.5, 0.12), (0.5, 0.88)]
SETTLE, CAPTURE, TIMEOUT = 0.9, 1.1, 8.0
HEAD_SETTLE = 1.4  # 頭は目より動くのが遅いので、その分長く待つ倍率
MIN_SAMPLES = 8
LOST = 0.5  # 顔がこの秒数見えなければ画面で知らせる。見え直した後も、この秒数は姿勢が落ち着くのを待つ


class CalibrationError(RuntimeError):
    pass


class FaceLost(CalibrationError):
    pass


def place(spot: tuple[float, float], monitor) -> tuple[float, float]:
    """モニター内の割合を画面座標にする。"""
    left, top, right, bottom = monitor
    return left + spot[0] * (right - left), top + spot[1] * (bottom - top)


def points(monitors, primary, extra) -> list[tuple[float, float]]:
    """主モニターには primary、ほかのモニターには extra の点を置く。"""
    return [place(spot, m) for i, m in enumerate(monitors) for spot in (extra if i else primary)]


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
    """全モニターを覆う窓。座標は画面座標で受け取る。"""

    def __init__(self, monitors):
        self.monitors = monitors
        left, top, right, bottom = bounds(monitors)
        self.origin = left, top
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.maxsize(right - left, bottom - top)  # 既定の上限は主モニターの大きさ程度
        self.root.geometry(f"{right - left}x{bottom - top}+{left}+{top}")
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
        x, y = place((0.5, 0.5), self.monitors[0])
        self.canvas.create_text(
            x - self.origin[0], y - self.origin[1], text=message, fill="#e6edf3",
            font=("Yu Gothic UI", 24), justify="center",
        )

    def dot(self, x: float, y: float, progress: float) -> None:
        self.canvas.delete("all")
        x, y = x - self.origin[0], y - self.origin[1]
        radius = 28 - 20 * progress
        self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill="#2f81f7", width=0)
        self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="white", width=0)


    def lost(self, x: float, y: float) -> None:
        """顔が見えないことを、点の色と文字で知らせる。"""
        x, y = x - self.origin[0], y - self.origin[1]
        self.canvas.delete("all")
        self.canvas.create_oval(x - 28, y - 28, x + 28, y + 28, fill="#f0883e", width=0)
        # 点は画面の端にもあるので、文字は点のあるモニターの中央に出す
        for left, top, right, bottom in self.monitors:
            left, right = left - self.origin[0], right - self.origin[0]
            top, bottom = top - self.origin[1], bottom - self.origin[1]
            if left <= x < right and top <= y < bottom:
                self.canvas.create_text(
                    (left + right) / 2, top + (bottom - top) * 0.3, fill="#f0883e", justify="center",
                    text="カメラから顔が見えません。\n点の方を向いたまま、青に戻るところまで顔を少し戻してください。",
                    font=("Yu Gothic UI", 24),
                )


def _collect(screen: Screen, tracker, target: tuple[float, float], settle: float) -> list:
    """target(画面座標)に点を出し、見ている間の特徴量を返す。"""
    shown = seen = time.monotonic()  # seen は最後に顔が見えた時刻
    ready = shown + settle
    first, gazes = None, []
    while True:
        now = time.monotonic()
        if now - seen > LOST:
            screen.lost(*target)
        else:
            screen.dot(*target, 0.0 if first is None else min((now - first) / CAPTURE, 1.0))
        screen.refresh()
        gaze = tracker.read()
        now = time.monotonic()
        if gaze is not None:
            if now - seen > LOST:
                ready = max(ready, now + LOST)
            seen = now
            if now >= ready:
                first = first or now
                gazes.append(gaze)
        if first is not None and now - first >= CAPTURE and len(gazes) >= MIN_SAMPLES:
            kept = clean(gazes)
            if len(kept) >= MIN_SAMPLES // 2:
                return kept
        if now - shown > TIMEOUT:
            raise FaceLost("顔を検出できません。明るさとカメラの向きを確認してください。")


def align_offset(tracker, model: GazeModel) -> tuple[float, float]:
    """点を見てもらい、推定位置に足すべきずれ(px)を返す。

    点は主モニターに出す。頭モードは中央の 1 点で縦横を直す。視線モードは中央・上・下の 3 点で縦だけ直す。
    視線モードの横は直さない。中央付近だけ横に大きく外れる癖が出ることがあり、それを全体に足すと
    かえって悪化する(実測で平均誤差 339px → 910px)。
    """
    settle = SETTLE * (HEAD_SETTLE if model.mode == "head" else 1)
    screen = Screen(model.monitors)
    gaps = []
    try:
        for spot in ALIGN[:1] if model.mode == "head" else ALIGN:
            target = place(spot, model.monitors[0])
            gazes = _collect(screen, tracker, target, settle)
            seen = np.median([model.locate(g.features) for g in gazes], axis=0)
            gaps.append(np.subtract(target, seen))
    finally:
        screen.root.destroy()
    x, y = (float(v) for v in np.mean(gaps, axis=0))
    if model.mode == "gaze":
        x = 0.0
    # 頭モードは、捨てると大きくずれたまま端に張り付くので、上限を設けない
    if model.mode == "gaze" and math.hypot(x, y) > model.height * 0.4:
        raise CalibrationError("ずれが大きすぎます。点を見てやり直すか、`gaze-cursor calibrate` で校正し直してください。")
    return x, y


def calibrate(tracker, monitors, camera: int, mode: str = "gaze") -> tuple[GazeModel, float]:
    """モデルと、確認用の点での平均誤差(px)を返す。"""
    settle = SETTLE * (HEAD_SETTLE if mode == "head" else 1)
    screen = Screen(monitors)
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

        samples, targets, groups, openness, train = [], [], [], [], []
        used = []
        for i, monitor in enumerate(monitors):
            spots = EXTRA_TRAIN if i else GRID if mode == "head" else TRAIN
            found = []
            for spot in spots:
                target = place(spot, monitor)
                try:
                    found.append((target, _collect(screen, tracker, target, settle)))
                except FaceLost:
                    print(f"モニター {i + 1}: 顔が見えない点を飛ばしました({spot[0]:.0%}, {spot[1]:.0%})", flush=True)
            if len(found) * 2 <= len(spots):
                if i == 0:
                    raise CalibrationError("主モニターの点の半分以上で顔が見えません。明るさとカメラの向きを確認してください。")
                print(f"モニター {i + 1} は、顔が見えた点が少ないので校正に使いません。", flush=True)
                continue
            used.append(monitor)
            train += found
        monitors = used
        for group, (target, gazes) in enumerate(train):
            for gaze in gazes:
                samples.append(gaze.features)
                targets.append(target)
                groups.append(group)
                openness.append(gaze.openness)
        if mode == "head":
            centers = np.array([
                np.median(np.array(samples)[np.array(groups) == group], axis=0)
                for group in range(len(train))
            ])
            if np.ptp(centers[:, YAW]) < 0.08 or np.ptp(centers[:, PITCH]) < 0.04:
                raise CalibrationError("頭の動きが小さすぎます。目だけでなく、顔ごと点に向けてください。")
            model = GazeModel.fit_head(samples, targets, monitors, camera)
            standard = GazeModel.default_head(monitors, camera).gains
            for name, used, usual in zip(("横", "縦"), model.gains, standard):
                if np.isclose(used, usual):
                    print(f"{name}の動きを安定して読めなかったので、{name}は標準の感度を使います。", flush=True)
        else:
            model = GazeModel.fit(samples, targets, groups, openness, monitors, camera)

        errors = []
        for target in points(monitors, CHECK, EXTRA_CHECK):
            try:
                gazes = _collect(screen, tracker, target, settle)
            except FaceLost:
                continue
            guess = np.median([model.predict(g.features) for g in gazes], axis=0)
            errors.append(math.dist(guess, target))
        if not errors:
            raise CalibrationError("確認用の点で顔が見えません。明るさとカメラの向きを確認してください。")
        return model, float(np.mean(errors))
    finally:
        screen.root.destroy()
