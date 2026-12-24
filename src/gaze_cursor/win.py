"""Windows のカーソル操作とホットキー。座標は主モニターの物理ピクセル。"""

import ctypes
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]

VK_CONTROL, VK_MENU = 0x11, 0x12
VK_ESCAPE, VK_SPACE = 0x1B, 0x20


def enable_dpi_awareness() -> None:
    """拡大表示でも物理ピクセルで扱う(-4 = PER_MONITOR_AWARE_V2)。"""
    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))


def screen_size() -> tuple[int, int]:
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def cursor() -> tuple[int, int] | None:
    point = wintypes.POINT()
    return (point.x, point.y) if user32.GetCursorPos(ctypes.byref(point)) else None


def move(x: float, y: float) -> None:
    user32.SetCursorPos(round(x), round(y))


def click() -> None:
    user32.mouse_event(0x0002, 0, 0, 0, 0)
    user32.mouse_event(0x0004, 0, 0, 0, 0)


def key_down(key: int) -> bool:
    return bool(user32.GetAsyncKeyState(key) & 0x8000)


class Hotkey:
    """Ctrl+Alt+<letter> の押し始めを検出する。毎フレーム呼ぶこと。"""

    def __init__(self, letter: str):
        self._key = ord(letter.upper())
        self._down = False

    def pressed(self) -> bool:
        state = user32.GetAsyncKeyState(self._key)
        # 最下位ビット = 前回の確認以降に押された。フレームの間の短い打鍵も拾う。
        hit = bool(state & 0x8001)
        mods = all(user32.GetAsyncKeyState(k) & 0x8000 for k in (VK_CONTROL, VK_MENU))
        fired = hit and mods and not self._down
        self._down = bool(state & 0x8000)
        return fired
