import argparse
import sys
from dataclasses import fields, replace
from pathlib import Path

from . import settings, win
from .model import GazeModel

PROFILES = {
    "head": Path.home() / ".gaze-cursor" / "head.json",
    "gaze": Path.home() / ".gaze-cursor" / "profile.json",
}


def _within(name: str):
    low, high = settings.LIMITS[name]

    def convert(text: str) -> float:
        value = float(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{low} から {high} の値を指定してください")
        return value

    return convert


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="gaze-cursor", description="頭の向きや視線でマウスカーソルを動かす")
    root.add_argument("--profile", type=Path, help="校正結果の保存先(既定は操作方式ごとに別)")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("cameras", help="使えるカメラの番号を調べる")
    cal = commands.add_parser("calibrate", help="校正する(約 30〜40 秒)")
    cal.add_argument("--camera", type=int, default=0)
    go = commands.add_parser("run", help="カーソルを動かす")
    for command in (cal, go):
        command.add_argument("--mode", choices=list(PROFILES), default="head",
                             help="head: 頭の向き(既定) / gaze: 視線だけ")
    # 次の 3 つは設定ファイルにもある。指定しなければ設定ファイルの値を使う
    go.add_argument("--marker", action=argparse.BooleanOptionalAction, help="推定位置に青い輪を表示する")
    go.add_argument("--jump", type=_within("jump"), metavar="%",
                    help="カーソルから画面高さの何%%離れたら動かすか(0 で常に追従)")
    go.add_argument("--glide", type=_within("glide"), metavar="秒",
                    help="カーソル移動のアニメーションの長さ(0 で瞬間移動)")
    go.add_argument("--no-align", action="store_true", help="起動時とホットキーの位置合わせを使わない")
    go.add_argument("--preview", action="store_true", help="カメラ映像を表示する")
    return root


def _cameras() -> None:
    from .tracker import open_camera

    for index in range(5):
        capture = open_camera(index)
        ok, frame = capture.read() if capture.isOpened() else (False, None)
        capture.release()
        if ok:
            print(f"{index}: {frame.shape[1]}x{frame.shape[0]}")


def _calibrate(args) -> None:
    from .calibrate import calibrate
    from .tracker import Tracker

    with Tracker(args.camera) as tracker:
        model, error = calibrate(tracker, win.screen_size(), args.camera, args.mode)
    model.save(args.profile)
    print(f"校正完了。平均誤差 {error:.0f}px(画面高さの {error / model.screen[1]:.0%})")
    print(f"保存先: {args.profile}")


def _run(args) -> None:
    from .calibrate import align_offset
    from .marker import Marker
    from .runner import run
    from .tracker import Tracker

    given = {f.name: getattr(args, f.name) for f in fields(settings.Settings)}
    config = replace(settings.load(), **{k: v for k, v in given.items() if v is not None})
    if not args.profile.exists():
        raise RuntimeError(f"先に `gaze-cursor calibrate --mode {args.mode}` を実行してください。")
    model = GazeModel.load(args.profile)
    if model.mode != args.mode:
        raise RuntimeError(f"この校正結果は {model.mode} 用です。`--mode {model.mode}` を付けてください。")
    if model.screen != win.screen_size():
        raise RuntimeError("校正時と画面サイズが違います。`gaze-cursor calibrate` をやり直してください。")
    with Tracker(model.camera) as tracker:
        if not args.no_align:
            print("中央の青い点に顔を向けてください(約 2 秒)。" if model.mode == "head"
                  else "中央・上・下に青い点が出ます。順に見つめてください(約 6 秒)。", flush=True)
        print("Ctrl+Alt+C: 位置合わせ  Ctrl+Alt+G: 一時停止/再開  Ctrl+Alt+Q: 終了", flush=True)
        print(f"設定ファイル: {settings.PATH}", flush=True)
        marker = Marker(model.screen[1]) if config.marker else None
        try:
            run(tracker, model, jump=config.jump / 100, glide=config.glide, tick=1 / 120, preview=args.preview,
                measure=None if args.no_align else align_offset, marker=marker)
        finally:
            if marker:
                marker.close()


def main() -> int:
    args = parser().parse_args()
    if args.command != "cameras":
        args.profile = args.profile or PROFILES[args.mode]
    win.enable_dpi_awareness()
    try:
        {"cameras": lambda _: _cameras(), "calibrate": _calibrate, "run": _run}[args.command](args)
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        print(f"エラー: {error}", file=sys.stderr)
        return 1
    return 0
