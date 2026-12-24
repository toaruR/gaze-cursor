"""設定ファイル(TOML)の読み込み。なければ説明付きで作る。"""

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

PATH = Path.home() / ".gaze-cursor" / "settings.toml"
LIMITS = {"jump": (0, 100), "glide": (0, 3), "fps": (5, 60)}
TEMPLATE = """\
# gaze-cursor の設定。変更したら gaze-cursor run を起動し直してください。

# トラックしている位置に青い輪を表示するか(true / false)
marker = true

# トラックしている位置がカーソルから(主モニターの)画面の高さの何 % 離れたら、カーソルを移動するか(0〜100、0 で常に追従)
jump = 15

# カーソルが移動するときのアニメーションの長さ(秒、0〜3、0 で瞬間移動)
glide = 0.35

# 1 秒に何回まで顔の向きを読み取るか(5〜60)。小さくすると CPU の負荷が減り、動きは粗くなる
fps = 30
"""


@dataclass(frozen=True)
class Settings:
    marker: bool = True
    jump: float = 15.0
    glide: float = 0.35
    fps: float = 30.0

    def __post_init__(self):
        if not isinstance(self.marker, bool):
            raise ValueError("marker は true か false にしてください")
        for name, (low, high) in LIMITS.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
                raise ValueError(f"{name} は {low} から {high} の数値にしてください")


def load(path: Path = PATH) -> Settings:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(TEMPLATE, encoding="utf-8")
    try:
        # メモ帳などが付ける BOM も受け入れる
        values = tomllib.loads(path.read_text(encoding="utf-8-sig"))
        unknown = values.keys() - {f.name for f in fields(Settings)}
        if unknown:
            raise ValueError(f"知らない項目があります: {', '.join(sorted(unknown))}")
        return Settings(**values)
    except ValueError as error:  # TOML の書式や文字コードの誤りも含む
        raise RuntimeError(f"設定ファイル {path} を読めません: {error}") from error
