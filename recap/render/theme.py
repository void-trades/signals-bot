"""Colours, fonts and number formatting shared by every recap image."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, rcParams  # noqa: E402

from ..config import ROOT  # noqa: E402

FONT_DIR = ROOT / "assets" / "fonts"

THEMES = {
    "dark": {
        "bg": "#0A0E14", "panel": "#0E131A", "grid": "#18202A", "rule": "#222C38",
        "text": "#E8ECF2", "muted": "#8592A6", "faint": "#56627A",
        "up": "#2EBD85", "down": "#E5484D",
        "pool": "#5B8DEF", "entry": "#E8ECF2", "stop": "#E5484D", "target": "#2EBD85",
        "accent": "#C9A54C", "session": "#FFFFFF", "tag_text": "#0A0E14",
    },
    "light": {
        "bg": "#FFFFFF", "panel": "#FFFFFF", "grid": "#EEF1F5", "rule": "#DCE1E8",
        "text": "#0F1720", "muted": "#5B6676", "faint": "#98A2B3",
        "up": "#089981", "down": "#D93A3F",
        "pool": "#3366CC", "entry": "#0F1720", "stop": "#D93A3F", "target": "#089981",
        "accent": "#9A7B2F", "session": "#0F1720", "tag_text": "#FFFFFF",
    },
}

_fonts_loaded = False


def setup_fonts() -> str:
    """Register any TTFs in assets/fonts and return the family to use."""
    global _fonts_loaded
    if not _fonts_loaded:
        # assets/fonts: Satoshi (in the repo). assets/fonts/local: fonts that may not be committed
        # (Trebuchet MS, TradingView's chart font on Windows); Windows' own copy is used if present.
        paths = list(Path(FONT_DIR).glob("*.ttf")) + list((Path(FONT_DIR) / "local").glob("*.ttf"))
        paths += [Path(f"C:/Windows/Fonts/{n}") for n in ("trebuc.ttf", "trebucbd.ttf")]
        for path in paths:
            if path.exists():
                font_manager.fontManager.addfont(str(path))
        _fonts_loaded = True
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Satoshi", "Inter") if f in names), "DejaVu Sans")
    rcParams["font.family"] = family
    rcParams["font.weight"] = "normal"              # Regular by default; bold/light/italic set per text
    rcParams["axes.unicode_minus"] = False
    return family


def tv_font() -> str:
    """TradingView's chart font (Trebuchet MS on Windows), or the closest available fallback."""
    setup_fonts()
    names = {f.name for f in font_manager.fontManager.ttflist}
    return next((f for f in ("Trebuchet MS", "DejaVu Sans") if f in names), "sans-serif")


def compass_font() -> str:
    """Oxanium (assets/fonts, SIL OFL), the Quant X Compass's font, or the chart font if missing."""
    setup_fonts()
    names = {f.name for f in font_manager.fontManager.ttflist}
    return "Oxanium" if "Oxanium" in names else tv_font()


def theme(name: str) -> dict:
    return THEMES.get(name, THEMES["dark"])


def fmt_price(value: float, decimals: int) -> str:
    return f"{value:,.{decimals}f}"


def fmt_r(r: float) -> str:
    return f"{r:+.2f}R"


def fmt_usd(value: float | None) -> str:
    if value is None:
        return "—"
    sign = "+" if value > 0 else ("−" if value < 0 else "")
    return f"{sign}${abs(value):,.0f}"


OUTCOME_LABEL = {
    "target": "Target hit",
    "stop": "Stopped out",
    "session_close": "Closed at session end",
    "day_close": "Closed at day end",
    "data_end": "Open at data end",
}
