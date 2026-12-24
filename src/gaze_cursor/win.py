"""Windows のカーソル操作とホットキー。座標は物理ピクセルで、主モニターの左上が原点。"""

import ctypes
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, *[ctypes.c_int] * 4, wintypes.UINT]
user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetAncestor.restype = wintypes.HWND
user32.GetForegroundWindow.restype = wintypes.HWND
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
_MONITOR_PROC = ctypes.WINFUNCTYPE(
    wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)
user32.EnumDisplayMonitors.argtypes = [wintypes.HDC, ctypes.c_void_p, _MONITOR_PROC, wintypes.LPARAM]

VK_CONTROL, VK_MENU = 0x11, 0x12
VK_ESCAPE, VK_SPACE = 0x1B, 0x20


def enable_dpi_awareness() -> None:
    """拡大表示でも物理ピクセルで扱う(-4 = PER_MONITOR_AWARE_V2)。"""
    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))


def monitors() -> list[tuple[int, int, int, int]]:
    """全モニターの (左, 上, 右, 下)。先頭は主モニター。"""
    found = []

    def add(_monitor, _dc, rect, _data):
        r = rect.contents
        found.append((r.left, r.top, r.right, r.bottom))
        return True

    user32.EnumDisplayMonitors(None, None, _MONITOR_PROC(add), 0)
    return sorted(set(found), key=lambda r: (r[:2] != (0, 0), r))


def cursor() -> tuple[int, int] | None:
    point = wintypes.POINT()
    return (point.x, point.y) if user32.GetCursorPos(ctypes.byref(point)) else None


def move(x: float, y: float) -> None:
    user32.SetCursorPos(round(x), round(y))


def foreground() -> int | None:
    return user32.GetForegroundWindow()


def focus(window: int | None) -> None:
    if window:
        user32.SetForegroundWindow(window)


def place(window: int, x: int, y: int) -> None:
    """窓を動かす。大きさ、重なり順、焦点は変えない。"""
    user32.SetWindowPos(user32.GetAncestor(window, 2), None, x, y, 0, 0, 0x1 | 0x4 | 0x10)


def make_click_through(window: int) -> None:
    """窓をマウス操作の対象から外し、焦点もタスクバーのボタンも持たせない。"""
    top = user32.GetAncestor(window, 2)  # GA_ROOT
    # WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
    style = user32.GetWindowLongW(top, -20) | 0x80000 | 0x20 | 0x80 | 0x08000000
    user32.SetWindowLongW(top, -20, style)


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
