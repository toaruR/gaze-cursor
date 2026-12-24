import pytest

from gaze_cursor.cli import parser
from gaze_cursor.settings import Settings, load


def test_missing_file_is_created_with_the_defaults(tmp_path):
    path = tmp_path / "sub" / "settings.toml"
    assert load(path) == Settings()
    assert path.exists() and load(path) == Settings()


def test_values_are_read_and_missing_ones_use_defaults(tmp_path):
    path = tmp_path / "settings.toml"
    path.write_text("marker = false\njump = 30\n", encoding="utf-8-sig")
    assert load(path) == Settings(marker=False, jump=30, glide=Settings().glide)


@pytest.mark.parametrize("text", [
    "marker = 1", "jump = 101", "jump = true", "glide = -1", "fps = 0", "jump = nan", 'glide = "a"', "speed = 1", "jump =",
])
def test_mistakes_are_reported_with_the_path(tmp_path, text):
    path = tmp_path / "settings.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(RuntimeError, match="settings.toml"):
        load(path)


def test_options_are_unset_unless_given():
    args = parser().parse_args(["run"])
    assert (args.marker, args.jump, args.glide) == (None, None, None)
    args = parser().parse_args(["run", "--no-marker", "--jump", "0", "--glide", "0"])
    assert (args.marker, args.jump, args.glide) == (False, 0, 0)
