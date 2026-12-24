"""推定位置を示す輪。クリックは下の窓へ通し、入力の焦点も奪わない。"""

import math
import tkinter as tk

from . import win

CLEAR = "#010203"  # この色の部分は透明になる
ALPHA = 0.75


class Marker:
    def __init__(self, height: int):
        self._size = max(24, round(height * 0.035))
        self._still = height * 0.002  # これより小さい揺れでは動かさない
        self._at = (math.inf, math.inf)
        self._shown = False
        front = win.foreground()
        self._root = tk.Tk()
        self._root.withdraw()
        self._root.overrideredirect(True)
        self._root.geometry(f"{self._size}x{self._size}+0+0")
        self._root.attributes("-topmost", True, "-transparentcolor", CLEAR, "-alpha", 0.0)
        canvas = tk.Canvas(self._root, bg=CLEAR, highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        # 明るい背景でも暗い背景でも見えるよう、白い縁を付ける。中央は狙う場所なので空けておく
        line = max(3, self._size // 10)
        box = line, line, self._size - line - 1, self._size - line - 1
        canvas.create_oval(*box, outline="white", width=line + 2)
        canvas.create_oval(*box, outline="#2f81f7", width=line)
        self._root.update_idletasks()
        win.make_click_through(self._root.winfo_id())
        self._root.deiconify()
        self._root.update()
        win.focus(front)  # Tk は窓を作るときに焦点を奪うので返す

    def show(self, x: float, y: float) -> None:
        if math.dist((x, y), self._at) > self._still:  # 窓を動かす処理が、輪の負荷のほとんどを占める
            self._at = x, y
            half = self._size / 2
            win.place(self._root.winfo_id(), round(x - half), round(y - half))  # Tk の geometry より 3 倍ほど軽い
        if not self._shown:
            self._root.attributes("-alpha", ALPHA)
            self._shown = True
        self._root.update()

    def hide(self) -> None:
        if self._shown:
            self._root.attributes("-alpha", 0.0)
            self._shown = False
        self._root.update()

    def close(self) -> None:
        self._root.destroy()
