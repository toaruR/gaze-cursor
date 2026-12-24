# packaging/build.py から使う。
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

root = Path(SPECPATH).parent
models = ["modules/face_detection/*", "modules/face_landmark/*", "modules/iris_landmark/*"]
analysis = Analysis(
    [str(root / "packaging" / "main.py")],
    pathex=[str(root / "src")],
    datas=[(str(root / "src" / "gaze_cursor" / "face_shape.csv"), "gaze_cursor"),
           *collect_data_files("mediapipe", includes=models)],
    # MediaPipe が依存に挙げているが、顔の検出では使わない(matplotlib は main.py で置き換える)
    excludes=["jax", "jaxlib", "scipy", "matplotlib", "sentencepiece", "IPython", "pytest", "setuptools"],
)
# 動画ファイル用。カメラの読み取りには要らない
analysis.binaries = [b for b in analysis.binaries if "opencv_videoio_ffmpeg" not in b[0]]
EXE(PYZ(analysis.pure), analysis.scripts, analysis.binaries, analysis.datas,
    name="gaze-cursor", console=True, upx=False)
