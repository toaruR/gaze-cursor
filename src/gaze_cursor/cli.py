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
    cal = commands.add_parser("calibrate", help="校正する(約 30 秒、モニターが 1 台増えるごとに約 15 秒長くなる)")
    cal.add_argument("--camera", type=int, default=0)
    go = commands.add_parser("run", help="カーソルを動かす")
    for command in (cal, go):
        command.add_argument("--mode", choices=list(PROFILES), default="head",
                             help="head: 頭の向き(既定) / gaze: 視線だけ")
        command.add_argument("--primary-only", action="store_true", help="主モニターだけを使う(既定は全モニター)")
    # 次の 4 つは設定ファイルにもある。指定しなければ設定ファイルの値を使う
    go.add_argument("--marker", action=argparse.BooleanOptionalAction, help="推定位置に青い輪を表示する")
    go.add_argument("--jump", type=_within("jump"), metavar="%",
                    help="カーソルから画面高さの何%%離れたら動かすか(0 で常に追従)")
    go.add_argument("--glide", type=_within("glide"), metavar="秒",
                    help="カーソル移動のアニメーションの長さ(0 で瞬間移動)")
    go.add_argument("--fps", type=_within("fps"), metavar="回", help="1 秒に何回まで顔の向きを読み取るか")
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


def _saved(path: Path) -> GazeModel | None:
    """今の計算に使える校正結果。なければ None。"""
    model = GazeModel.load(path) if path.exists() else None
    return None if model is None or model.outdated else model


def _calibrate(args) -> None:
    from .calibrate import calibrate
    from .tracker import Tracker

    monitors = win.monitors()[:1] if args.primary_only else win.monitors()
    try:
        with Tracker(args.camera, shrink=args.mode == "head") as tracker:
            model, error = calibrate(tracker, monitors, args.camera, args.mode)
    except RuntimeError as error:
        if _saved(args.profile):
            raise RuntimeError(f"{error}\n校正は保存していません。`run` は前回の校正結果で動きます。") from error
        raise
    model.save(args.profile)
    print(f"校正完了(モニター {len(monitors)} 台中 {len(model.monitors)} 台)。平均誤差 {error:.0f}px(画面高さの {error / model.height:.0%})")
    print(f"保存先: {args.profile}")


def _run(args) -> None:
    from .calibrate import align_offset
    from .marker import Marker
    from .runner import run
    from .tracker import Tracker

    given = {f.name: getattr(args, f.name) for f in fields(settings.Settings)}
    config = replace(settings.load(), **{k: v for k, v in given.items() if v is not None})
    model = _saved(args.profile)
    if model is None:
        camera = GazeModel.load(args.profile).camera if args.profile.exists() else 0
        if args.mode == "head" and not args.no_align:
            print("今の計算方法での校正結果がないので、標準の感度で動かします。"
                  "動きすぎる、または足りないときは `gaze-cursor calibrate` を実行してください。", flush=True)
            model = GazeModel.default_head(win.monitors(), camera)
        else:
            print("使える校正結果がないので、先に校正します。", flush=True)
            _calibrate(argparse.Namespace(**vars(args), camera=camera))
            model = GazeModel.load(args.profile)
    if model.mode != args.mode:
        raise RuntimeError(f"この校正結果は {model.mode} 用です。`--mode {model.mode}` を付けてください。")
    monitors = win.monitors()
    if not set(model.monitors) <= set(monitors):
        raise RuntimeError("校正時とモニターの解像度か配置が違います。`gaze-cursor calibrate` をやり直してください。")
    if len(model.monitors) < len(monitors):
        # 頭モードは 1 次式なので、校正していないモニターへも延長できる。視線モードの 2 次式は外側で大きく外れる
        if model.mode == "head" and not args.primary_only:
            print("校正していないモニターへは、校正した範囲を延長して動かします。"
                  "ずれが気になるときは `gaze-cursor calibrate` で校正し直してください。", flush=True)
        elif model.mode == "gaze":
            print(f"モニター {len(monitors)} 台のうち、校正済みの {len(model.monitors)} 台だけで動きます。"
                  "全部で使うには `gaze-cursor calibrate --mode gaze` を実行してください。", flush=True)
    if args.primary_only:
        model.reach = tuple(monitors[:1])
    elif model.mode == "head":
        model.reach = tuple(monitors)
    with Tracker(model.camera, shrink=model.mode == "head") as tracker:
        if not args.no_align:
            print("中央の青い点に顔を向けてください(約 2 秒)。" if model.mode == "head"
                  else "中央・上・下に青い点が出ます。順に見つめてください(約 6 秒)。", flush=True)
        print("Ctrl+Alt+C: 位置合わせ  Ctrl+Alt+G: 一時停止/再開  Ctrl+Alt+Q: 終了", flush=True)
        print(f"設定ファイル: {settings.PATH}", flush=True)
        marker = Marker(model.height) if config.marker else None
        try:
            run(tracker, model, jump=config.jump / 100, glide=config.glide, fps=config.fps, tick=1 / 120, preview=args.preview,
                measure=None if args.no_align else align_offset, marker=marker)
        finally:
            if marker:
                marker.close()


def main() -> int:
    args = parser().parse_args(sys.argv[1:] or ["run"])  # exe のダブルクリックでも動くよう、省略時は run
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
