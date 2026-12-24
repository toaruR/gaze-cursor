"""exe の入口。ダブルクリックで起動したときは、エラーを読めるように窓を開いたままにする。"""

import sys
import traceback
from types import ModuleType

# MediaPipe がグラフ描画のために読み込むが、ここでは使わない。本物を入れると、起動のたびに
# フォントの一覧を作り直して遅くなるので、空の部品で置き換える
sys.modules["matplotlib"] = ModuleType("matplotlib")
sys.modules["matplotlib.pyplot"] = sys.modules["matplotlib"].pyplot = ModuleType("matplotlib.pyplot")


def self_test(image=None) -> int:
    """カメラもカーソルも使わずに、同梱した部品が読めるかを確かめる。"""
    import cv2
    import numpy as np

    from gaze_cursor import win
    from gaze_cursor.features import extract
    from gaze_cursor.marker import Marker
    from gaze_cursor.tracker import mp

    frame = cv2.imread(image) if image else np.zeros((720, 1280, 3), np.uint8)
    height, width = frame.shape[:2]
    with mp.solutions.face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1) as mesh:
        found = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).multi_face_landmarks
    Marker(win.monitors()[0][3]).close()
    if found:
        points = np.array([(p.x * width, p.y * height, p.z * width) for p in found[0].landmark])
        print("direction", extract(points, width, height).features[12:].round(3))
    print("self-test ok")
    return 0 if found or not image else 1


def start() -> int:
    if sys.argv[1:2] == ["--self-test"]:
        return self_test(*sys.argv[2:3])
    print("起動しています…", flush=True)
    from gaze_cursor.cli import main

    return main()


try:
    code = start()
except Exception:
    traceback.print_exc()
    code = 1
if code and len(sys.argv) == 1:
    input("Enter キーで閉じます。")
sys.exit(code)
