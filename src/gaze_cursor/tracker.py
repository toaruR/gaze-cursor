"""カメラ映像から視線特徴量を読む。映像は保存も送信もしない。"""

import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np

from .features import Gaze, extract


SMALL = 640  # 小さい映像の幅


class CameraError(RuntimeError):
    pass


def open_camera(index: int, small: bool = False) -> cv2.VideoCapture:
    """small なら 640x360 で受け取る。

    1280x720 は圧縮(MJPG)で届くことが多く、解析しないコマも含めて展開するだけで CPU を使う。
    """
    width, height = (SMALL, 360) if small else (1280, 720)
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


class Tracker:
    """rate は 1 秒に解析する回数の上限。shrink なら小さい映像で、虹彩を除いて解析する。

    負荷のほとんどは映像の展開と顔の検出。頭の向きは小さくても精度が落ちないが、虹彩は細かいので小さくしない。
    """

    def __init__(self, camera: int, shrink: bool = False):
        self.rate = 30.0
        self._shrink, self._last = shrink, 0.0
        self.frame: np.ndarray | None = None
        self.points: np.ndarray | None = None
        self._capture = open_camera(camera, shrink)
        if not self._capture.isOpened():
            self._capture.release()
            raise CameraError(f"カメラ {camera} を開けません。`gaze-cursor cameras` で番号を確認してください。")
        cv2.setNumThreads(1)  # 小さい画像では、並列にするほうが CPU を使う
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            refine_landmarks=not shrink,
            max_num_faces=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

    def read(self, analyze: bool = True) -> Gaze | None:
        """次のフレームを待って解析する。顔がないか、analyze が False なら None。"""
        # grab() で読み飛ばすと、次のコマを待たずに戻るカメラで空回りするので、眠って待つ
        wait = self._last + 0.95 / self.rate - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        ok, self.frame = self._capture.read()
        self._last = time.monotonic()
        self.points = None
        if not ok:
            raise CameraError("カメラの映像が途切れました。")
        if not analyze:
            return None
        height, width = self.frame.shape[:2]
        image = self.frame
        if self._shrink and width > SMALL:  # 小さい映像を出せないカメラ
            image = cv2.resize(image, (SMALL, round(height * SMALL / width)), interpolation=cv2.INTER_AREA)
        found = self._mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).multi_face_landmarks
        if not found:
            return None
        self.points = np.array(
            [(p.x * width, p.y * height, p.z * width) for p in found[0].landmark]
        )
        return extract(self.points, width, height)

    def preview(self, text: str) -> None:
        image = self.frame.copy()
        if self.points is not None:
            for point in self.points[[33, 133, 362, 263, *range(468, len(self.points), 5)]]:  # 目の端と、あれば虹彩
                cv2.circle(image, tuple(point[:2].astype(int)), 3, (0, 255, 0), -1)
        scale = SMALL / image.shape[1]
        image = cv2.resize(cv2.flip(image, 1), None, fx=scale, fy=scale)
        cv2.putText(image, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("gaze-cursor", image)
        cv2.waitKey(1)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._capture.release()
        self._mesh.close()
        cv2.destroyAllWindows()
