"""Training / message pictures: a TradingView-style 3-minute XAUUSD chart ending at a signal candle.

  render(df, ce, i, settings, out, signals_shown, context=None, current=None, caption="")
    df, ce        candles and signals/clear_edge.compute(df)
    i             the signal candle (the picture ends there: nothing after it is drawn)
    signals_shown [(bar, "buy"|"sell")] BUY/SELL labels to draw
    context       a signals/context.Book.context(...) dict: its standing pools (boxes with middle lines), the
                  session's high/low so far (dashed) and range levels (dotted) are drawn
    current       ("take"|"skip", side) for the signal candle on Claude's picture (a skip is a grey outline)
Also writes <out>.json mapping pixels to time and price (the labelling window's cursor readout).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mc  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from recap.config import to_display  # noqa: E402
from recap.render import session_chart as sc  # noqa: E402
from recap.render.theme import setup_fonts, tv_font  # noqa: E402

from .clear_edge import CLOUD_BEAR, CLOUD_BULL, Params, band_alpha  # noqa: E402

W, H = 16, 9
BARS = 130                  # candles shown, ending at the signal candle
RIGHT_PAD = 14              # empty bars to the right of the signal candle
POOL_BID = sc.POOL_BID
POOL_OFFER = sc.POOL_OFFER


def render(df: pd.DataFrame, ce: pd.DataFrame, i: int, settings: dict, out: Path, signals_shown: list,
           context: dict | None = None, current: tuple | None = None, caption: str = "",
           params: Params | None = None) -> Path:
    setup_fonts()
    font = tv_font()
    S = sc.UI_SCALE
    a = max(0, i - BARS + 1)
    w, e = df.iloc[a:i + 1], ce.iloc[a:i + 1]
    n = len(w)
    o, h, l, c = (w[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    W_px, H_px = W * sc.DPI, H * sc.DPI
    saved = sc.CHART_PANEL, sc.AX_RECT
    sc.CHART_PANEL = (0.0, 0.0, 1.0, 1.0)
    scale_w, time_h = 78 * S, 30 * S
    sc.AX_RECT = [0.0, time_h / H_px, 1 - scale_w / W_px, 1 - time_h / H_px]
    try:
        fig = plt.figure(figsize=(W, H), dpi=sc.DPI, facecolor=sc.TV["bg"])
        ax = fig.add_axes(sc.AX_RECT, facecolor=sc.TV["bg"])
        xs = np.arange(n)
        # EMA cloud: 5 bands from the 8 EMA to the 21 EMA, opacity from the proximity glow (the script's gradCol)
        e8, e21 = e["ema8"].to_numpy(), e["ema21"].to_numpy()
        bull, glow = e["bull"].to_numpy(), e["glow"].to_numpy()
        nb = (params or Params()).bands
        polys, cols = [], []
        for k in range(1, n):
            if np.isnan(bull[k]) or np.isnan(glow[k]):
                continue
            base = mc.to_rgb(CLOUD_BULL if bull[k] == 1 else CLOUD_BEAR)
            for b in range(nb):
                f0, f1 = b / nb, (b + 1) / nb
                polys.append([(k - 1, e8[k - 1] + (e21[k - 1] - e8[k - 1]) * f0), (k, e8[k] + (e21[k] - e8[k]) * f0),
                              (k, e8[k] + (e21[k] - e8[k]) * f1), (k - 1, e8[k - 1] + (e21[k - 1] - e8[k - 1]) * f1)])
                cols.append((*base, band_alpha(float(glow[k]), b, params)))
        ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors="none", zorder=2))
        lc = [CLOUD_BULL if v == 1 else CLOUD_BEAR for v in bull]
        for line in (e8, e21):
            for k in range(1, n):
                ax.plot([k - 1, k], [line[k - 1], line[k]], color=lc[k], lw=sc._px(1), alpha=0.9, zorder=3)
        ys = [l.min(), h.max()]
        # Context: pools standing at the signal candle, the session's high/low so far and its range levels
        if context:
            for q in context.get("_significant", context.get("_pools", [])):
                fill, edge = POOL_BID if q.side == "buy" else POOL_OFFER
                lo_, hi_ = sorted((float(q.first), float(q.far)))
                x0 = max(-0.5, int(q.extreme_idx) - a)
                x1 = n - 0.5 + RIGHT_PAD
                if x0 >= x1:
                    continue
                ax.add_patch(Rectangle((x0, lo_), x1 - x0, hi_ - lo_, facecolor=fill, alpha=0.30, edgecolor=edge,
                                       lw=sc._px(1), zorder=1))
                ax.plot([x0, x1], [q.mid] * 2, color=edge, lw=sc._px(1), alpha=0.5, ls=(0, (3, 2)), zorder=1)
            s = context.get("session") or {}
            for key, style in (("high_so_far", (0, (4, 3))), ("low_so_far", (0, (4, 3))),
                               ("upside_level", (0, (1, 2))), ("downside_level", (0, (1, 2)))):
                if s.get(key) is not None:
                    col = sc.TV["label"] if "so_far" in key else (sc.TV["up"] if "up" in key else sc.TV["down"])
                    ax.axhline(s[key], color=col, lw=sc._px(1), ls=style, alpha=0.8, zorder=1)
                    ax.text(n + RIGHT_PAD - 1, s[key], key.replace("_", " "), color=col, fontsize=sc._px(8),
                            ha="right", va="bottom", fontfamily=font, zorder=6)
        # Candles
        cc = np.where(c >= o, sc.TV["up"], sc.TV["down"])
        ax.vlines(xs, l, h, colors=cc, linewidth=sc._px(1), zorder=4)
        ax.bar(xs, np.maximum(np.abs(c - o), 0.01), bottom=np.minimum(o, c), width=0.62, color=cc, zorder=5)
        # BUY / SELL labels
        rng = float(max(ys) - min(ys)) or 1.0

        def tag(k, side, faded=False):
            buy = side == "buy"
            y = l[k] - (h[k] - l[k]) * 0.1 if buy else h[k] + (h[k] - l[k]) * 0.1
            col = sc.TV["up"] if buy else sc.TV["down"]
            ax.annotate("BUY" if buy else "SELL", (k, y), xytext=(0, -sc._px(7) if buy else sc._px(7)),
                        textcoords="offset points", ha="center", va="top" if buy else "bottom",
                        fontsize=sc._px(9), color="white" if not faded else sc.TV["label"], fontweight="bold",
                        fontfamily=font, zorder=7,
                        bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.25", fc=col if not faded else "none",
                                  ec="none" if not faded else sc.TV["label"], ls="--" if faded else "-"),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35",
                                        color=col if not faded else sc.TV["label"], lw=0, shrinkA=0, shrinkB=0))
        for k, side in signals_shown:
            if a <= k <= i:
                tag(k - a, side)
        if current is not None and current[0] == "skip":
            tag(n - 1, current[1], faded=True)
        top_room = 110 * S / (H_px - 2 * time_h)
        lo, hi = min(ys), max(ys)                    # the candles set the scale; pools beyond it are cut off
        ax.set_ylim(lo - rng * 0.06, hi + rng * (0.06 + top_room / (1 - top_room)))
        ax.set_xlim(-2, n + RIGHT_PAD)
        for sp in ax.spines.values():
            sp.set_visible(False)
        last_col = sc.TV["up"] if c[-1] >= o[-1] else sc.TV["down"]
        ax.axhline(c[-1], color=last_col, lw=sc._px(1), ls=(0, (1, 2.5)), zorder=1)
        sc._legend(ax, fig, w, "XAUUSD", font)
        sc._price_scale(ax, fig, float(c[-1]), last_col, font, countdown="00:00")
        sc._time_scale(ax, fig, sc._display_times(w, settings), font)
        sc._gear_icon(fig, ax)
        if caption:
            import textwrap
            for k, ln in enumerate(textwrap.wrap(caption, 150)[:3]):
                fig.text(0.01, 0.80 - k * 0.03, ln, fontsize=sc._px(10), color="white", fontfamily=font,
                         bbox=dict(fc=(0, 0, 0, 0.55), ec="none") if k == 0 else None)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=sc.DPI, facecolor=sc.TV["bg"])
        # pixel -> time / price map for the labelling window
        fig.canvas.draw()
        bb = ax.get_window_extent()
        Hfig = fig.get_size_inches()[1] * sc.DPI
        times = [f"{to_display(t, settings):%a %H:%M}" for t in w.index] + [""] * RIGHT_PAD
        iso = [t.isoformat() for t in w.index] + [""] * RIGHT_PAD
        Path(out).with_suffix(".json").write_text(json.dumps({
            "ax_px": [bb.x0, Hfig - bb.y1, bb.x1, Hfig - bb.y0], "xlim": list(ax.get_xlim()),
            "ylim": list(ax.get_ylim()), "times": times, "iso": iso}), encoding="utf-8")
        plt.close(fig)
    finally:
        sc.CHART_PANEL, sc.AX_RECT = saved
    return out
