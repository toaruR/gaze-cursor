"""カメラ映像から視線特徴量を読む。映像は保存も送信もしない。"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np

from .features import Gaze, extract


class CameraError(RuntimeError):
    pass


def open_camera(index: int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


class Tracker:
    def __init__(self, camera: int):
        self.frame: np.ndarray | None = None
        self.points: np.ndarray | None = None
        self._capture = open_camera(camera)
        if not self._capture.isOpened():
            self._capture.release()
            raise CameraError(f"カメラ {camera} を開けません。`gaze-cursor cameras` で番号を確認してください。")
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            refine_landmarks=True,
            max_num_faces=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

    def read(self) -> Gaze | None:
        """次のフレームを待って解析する。顔がなければ None。"""
        ok, self.frame = self._capture.read()
        self.points = None
        if not ok:
            raise CameraError("カメラの映像が途切れました。")
        height, width = self.frame.shape[:2]
        found = self._mesh.process(cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)).multi_face_landmarks
        if not found:
            return None
        self.points = np.array(
            [(p.x * width, p.y * height, p.z * width) for p in found[0].landmark]
        )
        return extract(self.points, width, height)

    def preview(self, text: str) -> None:
        image = self.frame.copy()
        if self.points is not None:
            for index in (33, 133, 362, 263, 468, 473):
                cv2.circle(image, tuple(self.points[index, :2].astype(int)), 3, (0, 255, 0), -1)
        image = cv2.resize(cv2.flip(image, 1), None, fx=0.5, fy=0.5)
        cv2.putText(image, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("gaze-cursor", image)
        cv2.waitKey(1)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._capture.release()
        self._mesh.close()
        cv2.destroyAllWindows()
