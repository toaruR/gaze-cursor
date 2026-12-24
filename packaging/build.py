"""dist/ に gaze-cursor.exe と、同梱ライブラリのライセンス一覧を作る。

uv run --group build python packaging/build.py
"""

import re
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
UNUSED = {"jax", "jaxlib", "scipy", "matplotlib", "sentencepiece", "opt-einsum", "ml-dtypes"}  # exe に入れないもの


def bundled(name: str, found: dict) -> dict:
    """name と、それが必要とするパッケージをたどる。"""
    key = re.sub(r"[-_.]+", "-", name).lower()
    if key in found or key in UNUSED:
        return found
    found[key] = distribution(name)
    for need in found[key].requires or []:
        if "extra ==" not in need:
            try:
                bundled(re.match(r"[\w.-]+", need)[0], found)
            except ModuleNotFoundError:  # この環境では要らない依存
                pass
    return found


def licenses() -> str:
    python = Path(sys.base_prefix) / "LICENSE.txt"
    parts = [("Python " + sys.version.split()[0], [python.read_text(encoding="utf-8")])]
    packages = bundled("gaze-cursor", {})
    del packages["gaze-cursor"]  # 自分自身は LICENSE にある
    for name, package in sorted(packages.items()):
        files = [f for f in package.files or []
                 if re.match(r"(licen[cs]e|copying|notice|authors)", f.name, re.I) and f.suffix not in (".py", ".pyc")]
        texts = [f.locate().read_text(encoding="utf-8", errors="replace") for f in files]
        meta = package.metadata
        fallback = meta.get("License-Expression") or meta.get("License") or "; ".join(
            c for c in meta.get_all("Classifier", []) if c.startswith("License"))
        parts.append((f"{name} {package.version}", texts or [f"License: {fallback}\n{meta.get('Home-page', '')}"]))
    line = "=" * 78
    return "\n".join(f"{line}\n{title}\n{line}\n\n" + "\n\n".join(texts) + "\n" for title, texts in parts)


if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--log-level", "WARN",
                    "--distpath", DIST, "--workpath", ROOT / "build", ROOT / "packaging" / "gaze-cursor.spec"], check=True)
    (DIST / "THIRD_PARTY_LICENSES.txt").write_text(licenses(), encoding="utf-8")
    subprocess.run([DIST / "gaze-cursor.exe", "--self-test"], check=True)
    print(f"{DIST / 'gaze-cursor.exe'}  {(DIST / 'gaze-cursor.exe').stat().st_size / 1e6:.0f}MB")
