"""Clear Edge Signals note: a zoomed-out TradingView-style chart of the whole day with only the
8/21 EMA cloud (proximity heatmap) and the BUY/SELL signals, as on Thomas's chart. Nothing else."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mc  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

from ..clear_edge import compute  # noqa: E402
from ..config import to_display  # noqa: E402
from .session_chart import TV  # noqa: E402
from .theme import setup_fonts, tv_font  # noqa: E402

W, H = 12.8, 7.2                     # 1920 x 1080 at the screenshots' 150 dpi, like a TradingView screenshot


def render(df: pd.DataFrame, a: int, b: int, settings: dict, out: Path, title: str = "") -> Path:
    """Bars a..b of the 3-minute frame `df` (the indicator is computed on all of it), drawn with the
    same TradingView screen furniture as the other notes (symbol/OHLC line, Sell/Buy buttons, price
    scale with the live-price box, time scale, USD selector, settings cog)."""
    from . import session_chart as sc
    setup_fonts()
    font = tv_font()
    S = sc.UI_SCALE
    ce = compute(df)
    w, e = df.iloc[a:b + 1], ce.iloc[a:b + 1]
    n = len(w)
    o, h, l, c = (w[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    up, dn = mc.to_rgb(TV["up"]), mc.to_rgb(TV["down"])

    W_px, H_px = W * sc.DPI, H * sc.DPI
    saved = sc.CHART_PANEL, sc.AX_RECT
    sc.CHART_PANEL = (0.0, 0.0, 1.0, 1.0)              # the whole image is the screenshot
    scale_w, time_h = 78 * S, 30 * S                    # price scale on the right, time scale at the bottom
    sc.AX_RECT = [0.0, time_h / H_px, 1 - scale_w / W_px, 1 - time_h / H_px]
    try:
        fig = plt.figure(figsize=(W, H), dpi=sc.DPI, facecolor=TV["bg"])
        ax = fig.add_axes(sc.AX_RECT, facecolor=TV["bg"])
        xs = np.arange(n)

        # Cloud: 10 bands from the 8 EMA (strongest) to the 21 EMA, lit by price's proximity
        e8, e21 = e["ema8"].to_numpy(), e["ema21"].to_numpy()
        bull, glow = e["bull"].to_numpy(), e["glow"].to_numpy()
        polys, cols = [], []
        for i in range(1, n):
            if np.isnan(bull[i]) or np.isnan(glow[i]):
                continue
            base = up if bull[i] == 1 else dn
            for k in range(10):
                f0, f1 = k / 10, (k + 1) / 10
                polys.append([(i - 1, e8[i - 1] + (e21[i - 1] - e8[i - 1]) * f0), (i, e8[i] + (e21[i] - e8[i]) * f0),
                              (i, e8[i] + (e21[i] - e8[i]) * f1), (i - 1, e8[i - 1] + (e21[i - 1] - e8[i - 1]) * f1)])
                cols.append((*base, max(0.0, min(1.0, glow[i] * (1.0 - (k + 0.5) / 10.0) * 0.85))))
        ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors="none", zorder=2))
        lc = [TV["up"] if v == 1 else TV["down"] for v in bull]
        for line in (e8, e21):
            for i in range(1, n):
                ax.plot([i - 1, i], [line[i - 1], line[i]], color=lc[i], lw=sc._px(1), alpha=0.9, zorder=3)

        # Candles (TradingView colours, 1 px wicks)
        cc = np.where(c >= o, TV["up"], TV["down"])
        ax.vlines(xs, l, h, colors=cc, linewidth=sc._px(1), zorder=4)
        ax.bar(xs, np.maximum(np.abs(c - o), 0.25), bottom=np.minimum(o, c), width=0.62, color=cc, zorder=5)
        # Rogue's Dealer Inventory Exposure bubbles, as on the session reviews (Thomas, 7 Dec)
        if sc.DEALER_BUBBLES and "volume" in df:
            from .dealer import draw as _dealer
            _dealer(ax, df, a, b, lambda i: i - a, sc.POOL_BID[1], sc.POOL_OFFER[1], sc._px, font)

        # Room at the top for the symbol line and buttons, as on a real chart
        rng = float(h.max() - l.min()) or 1.0
        top_room = 110 * S / (H_px - 2 * time_h)
        ax.set_ylim(l.min() - rng * 0.05, h.max() + rng * (0.05 + top_room / (1 - top_room)))
        ax.set_xlim(-2, n + 12)
        for sp in ax.spines.values():
            sp.set_visible(False)

        # BUY / SELL labels (below the low / above the high, as the script places them), TradingView's
        # label shape: a rounded box with a small pointer at the candle
        for i in range(n):
            if not (e["buy"].iloc[i] or e["sell"].iloc[i]):
                continue
            buy = bool(e["buy"].iloc[i])
            y = l[i] - (h[i] - l[i]) * 0.1 if buy else h[i] + (h[i] - l[i]) * 0.1
            ax.annotate("BUY" if buy else "SELL", (i, y), xytext=(0, -sc._px(7) if buy else sc._px(7)),
                        textcoords="offset points", ha="center", va="top" if buy else "bottom",
                        fontsize=sc._px(9), color="white", fontweight="bold", fontfamily=font, zorder=7,
                        bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.25", fc=TV["up"] if buy else TV["down"],
                                  ec="none"),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", color=TV["up"] if buy else TV["down"],
                                        lw=0, shrinkA=0, shrinkB=0))

        # Live price line, legend (symbol, OHLC, Sell/Buy), scales, USD selector, cog
        last_col = TV["up"] if c[-1] >= o[-1] else TV["down"]
        ax.axhline(c[-1], color=last_col, lw=sc._px(1), ls=(0, (1, 2.5)), zorder=1)
        sc._legend(ax, fig, w, "NQ", font)
        secs = 5 + (int(w.index[-1].strftime("%j")) * 37) % 170
        sc._price_scale(ax, fig, float(c[-1]), last_col, font, countdown=f"{secs // 60:02d}:{secs % 60:02d}")
        sc._time_scale(ax, fig, sc._display_times(w, settings), font)
        sc._gear_icon(fig, ax)
        sc._usd_dropdown(fig, font)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=sc.DPI, facecolor=TV["bg"])
        plt.close(fig)
    finally:
        sc.CHART_PANEL, sc.AX_RECT = saved
    return out
