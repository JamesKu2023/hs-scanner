"""Shared matplotlib CJK font setup for GitHub Actions and local chart renders.

GitHub-hosted ubuntu-latest runners ship without a Chinese font, so matplotlib
falls back to DejaVu Sans and every Chinese label becomes a tofu box. This
module finds an installed CJK font file, registers it with matplotlib, puts
that family first in rcParams, and can verify the active face actually
contains the core Chinese glyphs used on live charts.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import matplotlib
from matplotlib import font_manager, rcParams
from matplotlib.font_manager import FontProperties

CJK_CORE_CHARS = "头肩顶做空倒多颈线官方止损右肩左末棒站回线量能形态"

CANDIDATE_FONT_FILES = (
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyh.ttf",
    "C:/Windows/Fonts/simhei.ttf",
)

_FONT_PATH: str | None = None
_FONT_NAME: str | None = None
_FONT_PROPS: FontProperties | None = None
_SETUP_DONE = False


def _existing_file(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(str(path).strip())
    try:
        if p.is_file():
            return str(p)
    except OSError:
        return None
    return None


def _fc_list_zh_files() -> list[str]:
    try:
        out = subprocess.check_output(
            ["fc-list", ":lang=zh", "file"],
            text=True,
            timeout=8,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for line in out.splitlines():
        raw = line.split(":", 1)[0].strip()
        path = _existing_file(raw)
        if path and path not in seen:
            seen.add(path)
            found.append(path)
    return found


def find_cjk_font_files() -> list[str]:
    """Return installed CJK font files, preferred faces first."""
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(path: str | None) -> None:
        if path and path not in seen:
            seen.add(path)
            ordered.append(path)

    env_path = _existing_file(os.environ.get("HS_CJK_FONT"))
    _add(env_path)
    for cand in CANDIDATE_FONT_FILES:
        _add(_existing_file(cand))
    for cand in _fc_list_zh_files():
        _add(cand)
    return ordered


def _glyph_missing(font_path: str, chars: str = CJK_CORE_CHARS) -> list[str]:
    missing: list[str] = []
    try:
        from matplotlib.ft2font import FT2Font
        face = FT2Font(font_path)
        for ch in chars:
            try:
                idx = int(face.get_char_index(ord(ch)))
            except Exception:
                idx = 0
            if idx == 0:
                missing.append(ch)
        return missing
    except Exception:
        pass
    try:
        from fontTools.ttLib import TTFont
        tt = TTFont(font_path, fontNumber=0)
        cmap = tt.getBestCmap() or {}
        for ch in chars:
            if ord(ch) not in cmap:
                missing.append(ch)
        return missing
    except Exception:
        return list(chars)


def _register_font(path: str) -> tuple[str, FontProperties] | None:
    try:
        font_manager.fontManager.addfont(path)
    except Exception:
        # addfont can fail on some collections; FontProperties(fname=) still works.
        pass
    try:
        props = FontProperties(fname=path)
        name = str(props.get_name() or "").strip()
    except Exception:
        return None
    if not name:
        return None
    return name, props


def ensure_cjk_font(*, force: bool = False) -> FontProperties:
    """Register the first usable CJK font and put it first in rcParams."""
    global _FONT_PATH, _FONT_NAME, _FONT_PROPS, _SETUP_DONE
    if _SETUP_DONE and _FONT_PROPS is not None and not force:
        return _FONT_PROPS

    chosen_path = None
    chosen_name = None
    chosen_props = None
    for path in find_cjk_font_files():
        if _glyph_missing(path):
            continue
        registered = _register_font(path)
        if not registered:
            continue
        chosen_name, chosen_props = registered
        chosen_path = path
        break

    rcParams["axes.unicode_minus"] = False
    if chosen_props is not None and chosen_name:
        current = [str(x) for x in (rcParams.get("font.sans-serif") or [])]
        rcParams["font.sans-serif"] = [chosen_name] + [x for x in current if x != chosen_name]
        rcParams["font.family"] = "sans-serif"
        _FONT_PATH = chosen_path
        _FONT_NAME = chosen_name
        _FONT_PROPS = chosen_props
    else:
        _FONT_PATH = None
        _FONT_NAME = None
        _FONT_PROPS = FontProperties()
    _SETUP_DONE = True
    return _FONT_PROPS


def font_properties() -> FontProperties:
    return ensure_cjk_font()


def active_font_path() -> str | None:
    ensure_cjk_font()
    return _FONT_PATH


def active_font_name() -> str | None:
    ensure_cjk_font()
    return _FONT_NAME


def verify_cjk_font_ready(chars: str = CJK_CORE_CHARS) -> bool:
    """Hard check: the active chart font must contain core Chinese glyphs.

    Raises RuntimeError when no CJK face is registered or any required
    character is missing from the glyph table.
    """
    props = ensure_cjk_font(force=True)
    path = _FONT_PATH
    name = _FONT_NAME
    if not path or not name:
        raise RuntimeError(
            "CJK font is not ready: no installed Chinese font file was registered with matplotlib"
        )
    missing = _glyph_missing(path, chars)
    if missing:
        raise RuntimeError(
            f"CJK font {name!r} ({path}) is missing glyphs for: {''.join(missing)}"
        )
    # Confirm matplotlib resolved the family we just registered.
    resolved = FontProperties(family=name)
    resolved_name = str(resolved.get_name() or "")
    if not resolved_name:
        raise RuntimeError(f"matplotlib could not resolve CJK family {name!r}")
    sans = [str(x) for x in (rcParams.get("font.sans-serif") or [])]
    if not sans or sans[0] != name:
        raise RuntimeError(
            f"matplotlib rcParams font.sans-serif does not start with CJK family {name!r}: {sans[:4]}"
        )
    if rcParams.get("axes.unicode_minus") is not False:
        raise RuntimeError("matplotlib rcParams axes.unicode_minus must be False for CJK charts")
    # Touch props so callers can reuse the verified FontProperties.
    _ = props.get_name()
    return True


# Import-time setup so every chart module that imports this helper is ready.
ensure_cjk_font()
