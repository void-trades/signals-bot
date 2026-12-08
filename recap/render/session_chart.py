"""Session recap diagram (portrait, for Telegram), styled like a TradingView chart screenshot.

Each held pool is shown as a trade: an entry arrow on the tap candle, a shaded green box from
the entry to the furthest lane reached (the theoretical TP) with thin white lines at each
35-point lane, and a TP arrow on the candle that reached it. A pool broken as a sign of
reversal is shown as a red box from the entry to the breaking close, with an SL arrow.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Circle, Rectangle, RegularPolygon
from matplotlib.path import Path as MPath
from matplotlib.transforms import IdentityTransform, blended_transform_factory, offset_copy

from ..config import to_display
from ..recap_select import exit_idx
from .annotate import auto_notes, load_notes, place_notes
from .compass import BLUE_LEN, compass_bbox_data, draw_compass
from .theme import fmt_usd, setup_fonts, tv_font

# The chart area is drawn at TradingView's own pixel sizes (11 px scale text, 1 px lines...), scaled
# by UI_SCALE, so it reads as a screenshot pasted into the card.
UI_SCALE = 1.2
DEALER_BUBBLES = True              # Dealer Inventory Exposure bubbles on every chart (recap/render/dealer.py)
DPI = 150
OUT_SCALE = 2                        # saved image is 2x (2160 px wide); the chart stays 1x-sharp
AX_RECT = [0.03, 0.33, 0.8625, 0.52]   # right edge 3 px short of the last-price box, as in TradingView
COMPASS_R_PX = 58 * UI_SCALE         # outer ring radius, pixels (58 px in the reference screenshot)
COMPASS_REACH = 60                   # bars the window may widen left to show the compass
MAX_SQUARE_BARS = 260                # widest the chart may zoom out to stay squared (~3.5 px candles)
SQUARE_SCREENSHOT = False            # off: the picture is scaled to fit the move and leave room for the swing
# v1.13: a review shows its whole session with the session's range in the middle FIT_SHARE of the
# chart's height, and the session's pools are drawn at exactly this picture's scale (fit_scale;
# recap/poolbook square_method "fit"), so the compass on the screenshot measures the pool shown.
FIT_SHARE = 0.75
FIT_LEFT, FIT_RIGHT = 4, 8           # bars shown before the session opens / after it closes


def fit_centre_bars(session_bars: int) -> float:
    """v1.14: how many bars the compass's blue arrow spans on a session's review picture: the real
    tool's centre sits that far left of the swing start (TradingView pixel size, BLUE_LEN radii)."""
    from .compass import BLUE_LEN as _BL
    x_span = session_bars + FIT_LEFT + FIT_RIGHT + 2
    ax_px = AX_RECT[2] * 7.2 * DPI
    return _BL * COMPASS_R_PX / (ax_px / x_span)


def fit_scale(session_range: float, session_bars: int) -> float:
    """Points per bar of a session's review picture: its range over FIT_SHARE of the chart's height,
    its bars (plus FIT_LEFT/FIT_RIGHT) across the width."""
    y_span = session_range / FIT_SHARE
    x_span = session_bars + FIT_LEFT + FIT_RIGHT + 2
    w_over_h = (AX_RECT[2] * 7.2) / (AX_RECT[3] * 9.0)
    return y_span * w_over_h / x_span
SCREEN_POOLS = False                 # redraw pools from the picture's own scale (off: see CLAUDE.md)
OVERLAY_PX = 100                     # height of the top-left overlay (legend + buttons), TradingView px
POINT_VALUE = 20.0                   # 1 NQ
LANE = 35.0
TV = {
    "bg": "#0f0f0f", "axis": "#2a2e39", "label": "#b2b5be", "faint": "#6a6d78", "text": "#e0e3eb",
    "scale": "#c3c3c3", "exec": "#dbdbdb", "exec_buy": "#2181cc",
    "up": "#089981", "down": "#f23645", "blue": "#2962ff", "gold": "#c9a54c",
}
# Outside the chart: the card's own colours (the calendar is modelled on a P&L calendar).
# Wins/losses use the chart's own green and red (as in the header); tiles are tinted with them.
PAGE = {"bg": "#1d1c22", "tile": "#29282f", "tile_line": "#34333b", "tile_up": "#25373a", "tile_down": "#432a32",
        "win": "#089981", "loss": "#f23645", "flat": "#a3a3ab", "muted": "#8b8a93"}
CHART_PANEL = (0.03, 0.300, 0.94, 0.565)     # x, y, w, h in figure fractions
LANE_FILL = (0.5, 0.5, 0.5, 0.42)            # swimlanes: grey translucent band, lighter translucent edges
LANE_EDGE = (0.63, 0.63, 0.63, 0.6)
POOL_BID = ("#008000", "#4caf50")    # TradingView rectangle fill / border
POOL_OFFER = ("#800000", "#ef5350")
DISCLOSURE = ("Not financial advice. Past performance does not guarantee future results.",)
SQUARING_NOTE = ("Chart squared to calculate pools,", "however it is not squared in the diagram above.")

# TradingView execution arrow: a 2 px shaft with a chevron head, outlined in black. Tip at +0.5.
_EXEC_UP = MPath([(0, -0.5), (0, 0.5), (-0.4, 0.1), (0, 0.5), (0.4, 0.1)],
                 [MPath.MOVETO, MPath.LINETO, MPath.MOVETO, MPath.LINETO, MPath.LINETO])
_EXEC_DOWN = MPath([(x, -y) for x, y in _EXEC_UP.vertices], _EXEC_UP.codes)


def _tick(price: float, size: float = 0.25) -> float:
    """Round to the contract's tick, as a real fill would be (pool levels are computed, not traded)."""
    return round(price / size) * size


def _px(v: float) -> float:
    """TradingView pixels -> points at this image's scale."""
    return v * UI_SCALE * 72.0 / DPI


def _lane(ax, fig, x0, x1, y):
    """A swimlane as in the reference screenshot: a ~5 px grey translucent band with lighter edges."""
    # No pixel snapping: snapped, the 3 px band and the 1 px edges round to different pixel rows and the band
    # sits off-centre between its edges (Thomas, 8 Dec)
    ax.plot([x0, x1], [y, y], color=LANE_FILL, lw=_px(3), solid_capstyle="butt", zorder=4, snap=False)
    for dy in (2, -2):
        tr = offset_copy(ax.transData, fig=fig, x=0, y=_px(dy), units="points")
        ax.plot([x0, x1], [y, y], color=LANE_EDGE, lw=_px(1), solid_capstyle="butt", transform=tr, zorder=4,
                snap=False)


def _draw_exec_arrows(ax, fig, arrows, rng, font):
    """Execution markers: arrow 3 px off the wick, "1 @ price" 8 px beyond it."""
    h, gap, txt_gap = 15, 3, 7
    spots: list = []
    labels: list = []                                # the final label texts (notes keep clear of them)
    said: list = []                                  # (x, label, below): fills already labelled
    # Fills on the same candle, same side and price are one execution of more contracts, as TradingView
    # shows a reversal (a long's take profit and a short's entry together): "2 @ price" (Thomas, 4 Dec)
    merged: dict = {}
    for x, y, below, color, label in arrows:
        qty, _, px = label.partition(" @ ")
        key = (round(float(x), 3), below, px)
        if key in merged:
            merged[key][4] += int(qty) if qty.isdigit() else 1
        else:
            merged[key] = [x, y, below, color, int(qty) if qty.isdigit() else 1]
    arrows = [(x, y, below, color, f"{n} @ {px}") for (_, _, px), (x, y, below, color, n) in merged.items()]
    for x, y, below, color, label in sorted(arrows, key=lambda a: a[0]):
        sign = -1 if below else 1
        tr = offset_copy(ax.transData, fig=fig, x=0, y=sign * _px(gap + h / 2), units="points")
        ax.plot([x], [y], marker=_EXEC_UP if below else _EXEC_DOWN, markersize=_px(h), linestyle="none",
                markeredgecolor=color, markeredgewidth=_px(2), fillstyle="none", transform=tr, zorder=12,
                clip_on=False, solid_capstyle="butt",
                path_effects=[patheffects.Stroke(linewidth=_px(4), foreground="black"), patheffects.Normal()])
        # Every arrow gets its own label at a fixed distance; labels may overlap, as in TradingView
        # (Thomas, 7 Dec)
        t = ax.annotate(label, (x, y), xytext=(0, sign * _px(gap + h + txt_gap)),
                        textcoords="offset points", ha="center", va="top" if below else "bottom",
                        fontsize=_px(12), color=TV["exec"], fontfamily=font, zorder=12)
        # near an edge: keep the label inside the chart (anchored at the arrow's side instead of centred)
        renderer = fig.canvas.get_renderer()
        bb, axb = t.get_window_extent(renderer), ax.get_window_extent(renderer)
        if bb.x0 < axb.x0:
            t.set_ha("left")
            t.set_position((-_px(6), sign * _px(gap + h + txt_gap)))
        elif bb.x1 > axb.x1:
            t.set_ha("right")
            t.set_position((_px(6), sign * _px(gap + h + txt_gap)))
        labels.append(t)
    return labels


def _label_boxes(ax, fig, texts, pad_px: float = 4) -> list:
    """Where texts finally sit, as (x0, x1, y0, y1) data boxes, measured on the final axes."""
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    out = []
    for t in texts:
        bb = t.get_window_extent(r)
        (x0, y0), (x1, y1) = inv.transform([(bb.x0 - pad_px, bb.y0 - pad_px), (bb.x1 + pad_px, bb.y1 + pad_px)])
        out.append((min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)))
    return out


SYMBOLS = {"NQ": ("NASDAQ 100 E-mini Futures", "100", "#1e8fd6"), "MGC": ("Micro Gold Futures", "AU", "#c9a54c"),
           "XAUUSD": ("Gold Spot / U.S. Dollar", "XAU", "#c9a54c")}
EXCHANGE = {"XAUUSD": "OANDA"}                      # signals bot: OANDA:XAUUSD
SPREAD = {"XAUUSD": 0.25}                           # bid/ask gap shown on the buttons (points)


def _panel_px(fig):
    """Top-left corner of the chart 'screenshot' in display pixels."""
    return (fig.bbox.x0 + CHART_PANEL[0] * fig.bbox.width,
            fig.bbox.y0 + (CHART_PANEL[1] + CHART_PANEL[3]) * fig.bbox.height)


def _legend(ax, fig, w, instrument, font) -> list:
    """TradingView's top-left overlay, measured from the reference (1x px, scaled by UI_SCALE):
    symbol logo, full name · interval · exchange, market-status dot and OHLC on one line; the
    Sell / quantity / Buy trading buttons under it; and the collapsed-indicators button below."""
    from matplotlib.patches import FancyBboxPatch
    S = UI_SCALE
    X0, Y0 = _panel_px(fig)
    P = lambda x, y: (X0 + x * S, Y0 - y * S)            # noqa: E731  reference px -> display px
    I = IdentityTransform()
    renderer = fig.canvas.get_renderer()
    arts = []

    def text(x, y, s, size, colour, **kw):
        t = fig.text(*P(x, y), s, transform=I, fontsize=_px(size), color=colour, fontfamily=font,
                     va=kw.pop("va", "center"), ha=kw.pop("ha", "left"), zorder=30, **kw)
        arts.append(t)
        return t

    def box(x, y, wd, ht, face, edge="none", r=4, lw=1.0):
        (bx, by) = P(x, y + ht)
        p = FancyBboxPatch((bx, by), wd * S, ht * S, boxstyle=f"round,pad=0,rounding_size={r * S}", transform=I,
                           facecolor=face, edgecolor=edge, linewidth=_px(lw), zorder=29)
        fig.add_artist(p)
        arts.append(p)
        return p

    def circle(x, y, r, face, alpha=1.0):
        c = Circle(P(x, y), r * S, transform=I, facecolor=face, edgecolor="none", alpha=alpha, zorder=29)
        fig.add_artist(c)
        arts.append(c)

    name, logo, logo_col = SYMBOLS.get(instrument, (f"{instrument}1!", instrument[:3], "#1e8fd6"))
    o, hi, lo, cl = (float(w[k].iloc[-1]) for k in ("open", "high", "low", "close"))
    prev = float(w["close"].iloc[-2]) if len(w) > 1 else o
    chg = cl - prev
    col = TV["up"] if cl >= o else TV["down"]

    # Line 1: logo, name, status dot, OHLC
    circle(16, 12, 9, logo_col)
    text(16, 12.5, logo, 7, "white", ha="center", fontweight="bold")
    t = text(29, 12, f"{name} · 3 · {EXCHANGE.get(instrument, 'CME')}", 16, TV["exec"])
    x_end = (t.get_window_extent(renderer).x1 - X0) / S
    circle(x_end + 15, 12, 8, "#22ab94", alpha=0.18)
    circle(x_end + 15, 12, 3.6, "#22ab94")
    x = x_end + 32
    for s_ in (f"O{o:,.2f}", f" H{hi:,.2f}", f" L{lo:,.2f}", f" C{cl:,.2f}", f" {chg:+,.2f} ({chg / prev * 100:+.2f}%)"):
        tt = text(x, 12.5, s_, 14, col)
        x = (tt.get_window_extent(renderer).x1 - X0) / S

    # Line 2: Sell | spread over quantity | Buy | info
    sell, buy = cl - 0.25, cl
    box(7, 28, 80, 34, TV["down"])
    text(47, 37.5, f"{sell:,.2f}", 12, "white", ha="center", fontweight="bold")
    text(47, 52, "SELL", 11, "white", ha="center")
    text(106, 32, "0.25", 10, TV["exec"], ha="center")
    box(95, 40, 22, 22, "#141414", edge="#3a3a3a", r=3)
    text(106, 51.5, "1", 12, TV["exec"], ha="center")
    box(126, 28, 80, 34, "#2962ff")
    text(166, 37.5, f"{buy:,.2f}", 12, "white", ha="center", fontweight="bold")
    text(166, 52, "BUY", 11, "white", ha="center")
    circle(225, 45, 8, "#4a4a4a")
    text(225, 45.5, "i", 10, "#141414", ha="center", fontweight="bold")

    # Line 3: collapsed indicators
    box(7, 70, 31, 20, "none", edge="#363636", r=3)
    text(26, 80, "4", 12, TV["exec"], ha="center")
    (cx, cy) = P(16, 80)
    ln = plt.Line2D([cx - 3 * S, cx, cx + 3 * S], [cy + 1.5 * S, cy - 1.5 * S, cy + 1.5 * S], transform=I,
                    color=TV["exec"], lw=_px(1.2), zorder=31)
    fig.add_artist(ln)
    arts.append(ln)
    return arts


def _usd_dropdown(fig, font):
    """The currency selector at the top right, over the price scale."""
    from matplotlib.patches import FancyBboxPatch
    S = UI_SCALE
    X0, Y0 = _panel_px(fig)
    right = fig.bbox.x0 + (CHART_PANEL[0] + CHART_PANEL[2]) * fig.bbox.width
    w_, h_ = 63 * S, 25 * S
    fig.add_artist(FancyBboxPatch((right - w_ - 1, Y0 - h_ - 1), w_, h_, boxstyle=f"round,pad=0,rounding_size={3 * S}",
                                  transform=IdentityTransform(), facecolor="#000000", edgecolor="#4a4a4a",
                                  linewidth=_px(1.2), zorder=30))
    fig.text(right - w_ + 5 * S, Y0 - 1 - h_ / 2, "USD", transform=IdentityTransform(), fontsize=_px(12),
             color="white", fontfamily=font, va="center", zorder=31)
    cx, cy = right - 10 * S, Y0 - 1 - h_ / 2
    fig.add_artist(plt.Line2D([cx - 3.5 * S, cx, cx + 3.5 * S], [cy + 1.5 * S, cy - 2 * S, cy + 1.5 * S],
                              transform=IdentityTransform(), color=TV["exec"], lw=_px(1.3), zorder=31))


def _bbox_data(ax, fig, arts):
    """Union of some artists' boxes, in data coordinates (for keeping labels clear of them)."""
    renderer = fig.canvas.get_renderer()
    boxes = [a.get_window_extent(renderer) for a in arts]
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform([(min(b.x0 for b in boxes) - 4, min(b.y0 for b in boxes) - 4),
                                        (max(b.x1 for b in boxes) + 4, max(b.y1 for b in boxes) + 4)])
    return x0, x1, y0, y1


def _nice_step(span: float, n_min_px: float, height_px: float) -> float:
    """Smallest 'nice' price step whose labels are at least n_min_px apart."""
    raw = span * n_min_px / height_px
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 2.5, 4, 5, 10):
        if m * mag >= raw:
            return m * mag
    return 10 * mag


def _display_times(w, settings, extra: int = 60) -> list:
    """Display times of the window's bars, then `extra` future 3-minute bars (TradingView labels those too)."""
    import pandas as pd
    idx = list(w.index)
    last = idx[-1]
    idx += [last + pd.Timedelta(minutes=3 * k) for k in range(1, extra + 1)]
    return [to_display(x, settings) for x in idx]


def _time_every(ax) -> int:
    x0, x1 = ax.get_xlim()
    bar_px = ax.get_window_extent().width / (x1 - x0)
    return next((m for m in (15, 30, 60, 120, 240) if m / 3 * bar_px >= 58 * UI_SCALE), 240)


def _time_ticks(disp, every: int) -> list:
    """(bar, label, bold): HH:MM on the interval, the day number (bold) where the date changes."""
    out = []
    for i, ts in enumerate(disp):
        if i > 0 and ts.date() != disp[i - 1].date():
            out.append((i, f"{ts.day}", True))
            continue
        m = ts.hour * 60 + ts.minute
        if m % every == 0:
            out.append((i, ts.strftime("%H:%M"), False))
        elif i > 0 and ts.date() == disp[i - 1].date():
            # A missing bar (a gap in the data) mustn't drop the label: put it on the first bar past it.
            pm = disp[i - 1].hour * 60 + disp[i - 1].minute
            if m // every != pm // every:
                b = (m // every) * every
                out.append((i, f"{b // 60:02d}:{b % 60:02d}", False))
    return out


def _label_px(text: str, size_px: float = 11) -> float:
    """Rough width of a scale label in pixels (Trebuchet digits are about 0.56 em)."""
    return len(text) * size_px * 0.56 * UI_SCALE


def _snap_right_edge(ax, disp, n, keep_bar: int | None = None):
    """Put the chart's right edge part-way through a time label, so the price scale cuts it.
    `keep_bar` (the session's end) is kept fully visible: the cut label is a later one."""
    every = _time_every(ax)
    x0, x1 = ax.get_xlim()
    bar_px = ax.get_window_extent().width / (x1 - x0)
    first_ok = n - 1 + 5
    if keep_bar is not None and 0 <= keep_bar <= n + 30:
        first_ok = max(first_ok, keep_bar + int(np.ceil(_label_px("00:00") / bar_px)) + 1)
    for i, label, _ in _time_ticks(disp, every):
        if i >= first_ok:
            half = _label_px(label) / 2 / bar_px
            ax.set_xlim(x0, i + half * 0.3)          # about a third of the label left showing past the edge
            break
    ax._tv_every = every


def _snap_top_edge(ax):
    """Move the top of the scale a little so the topmost price label is cut by the chart's edge.
    A squared chart is shifted (not stretched), so its price-per-bar scale is kept."""
    y0, y1 = ax.get_ylim()
    bb = ax.get_window_extent()
    step = _nice_step(y1 - y0, 40 * UI_SCALE, bb.height)
    lh = 13 * UI_SCALE * (y1 - y0) / bb.height        # a label's height in price
    top = np.ceil((y1 - 0.2 * lh) / step) * step
    new_top = max(y1, top + 0.1 * lh)                 # label centre just above the edge: ~40% shows
    if getattr(ax, "_squared", False):
        ax.set_ylim(y0 + (new_top - y1), new_top)
    else:
        ax.set_ylim(y0, new_top)
    ax._tv_step = step


def _screen_pool_levels(ax, origin, extreme):
    """Pool levels as the compass draws them on this picture: the tool's centre sits BLUE_LEN radii
    left of the swing start, the angle is measured from that centre to the other end of the swing in
    screen pixels, and level k = start + dx * tan(angle / k), all in the picture's own scale."""
    from math import atan2, degrees, tan
    ox, oy = ax.transData.transform(origin)
    ex, ey = ax.transData.transform(extreme)
    cx = ox - BLUE_LEN * COMPASS_R_PX
    dx, dy = ex - cx, abs(ey - oy)
    theta = atan2(dy, dx)
    sign = 1.0 if ey > oy else -1.0
    inv = ax.transData.inverted()
    levels = {k: inv.transform((ox, oy + sign * dx * tan(theta / k)))[1] for k in (2, 3, 4)}
    return levels, degrees(theta)


def _square_ylim(ax, ys, lows, highs, n_vis, scale, compass_tip, legend_x):
    """Set the price range so the chart is squared: `scale` points up per bar across, as the back
    end squares it. Everything that must show (candles, trades, arrows, the compass) is fitted in,
    with the top-left overlay kept clear. If it can't all fit, fall back to a plain fit."""
    bb = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    px_per_bar = bb.width / (x1 - x0)
    pts_per_px = scale / px_per_bar
    span = bb.height * pts_per_px
    lo, hi = min(ys), max(ys)
    margin = 30 * UI_SCALE * pts_per_px
    if compass_tip is not None:
        r = COMPASS_R_PX * 1.05 * pts_per_px
        lo, hi = min(lo, compass_tip[1] - r), max(hi, compass_tip[1] + r)
    under = [highs[i] for i in range(min(n_vis, len(highs))) if legend_x[0] - 1 <= i <= legend_x[1] + 1]
    top_need = max(hi + margin, (max(under) if under else lo) + OVERLAY_PX * UI_SCALE * pts_per_px)
    bot_need = lo - margin
    if top_need - bot_need <= span:
        y0 = bot_need - (span - (top_need - bot_need)) / 2
        ax.set_ylim(y0, y0 + span)
        ax._squared = True
    else:                                            # too tall to square at this zoom: plain fit
        ax.set_ylim(bot_need, top_need)
        ax._squared = False


def _scale_geometry(ax, fig, font, sample: str):
    """Pixel x positions of the price scale, measured from the reference (1x px, times UI_SCALE):
    labels end 11 px before the screenshot's right edge; the last-price box ends 5 px before it and
    starts 8 px left of the label text."""
    S = UI_SCALE
    right = fig.bbox.x0 + (CHART_PANEL[0] + CHART_PANEL[2]) * fig.bbox.width
    probe = fig.text(0, 0, sample, fontsize=_px(12), fontfamily=font)
    tw = probe.get_window_extent(fig.canvas.get_renderer()).width
    probe.remove()
    text_left = right - 11 * S - tw
    return {"right": right, "text_left": text_left, "text_w": tw, "box_left": text_left - 8 * S,
            "box_right": right - 5 * S}


def _price_scale(ax, fig, last: float, last_col: str, font, countdown: str = "01:04"):
    """Right-hand price scale, drawn by hand so labels at the top and bottom are clipped by the pane."""
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.transforms import Bbox
    S = UI_SCALE
    y0, y1 = ax.get_ylim()
    bb = ax.get_window_extent()
    step = getattr(ax, "_tv_step", None) or _nice_step(y1 - y0, 40 * S, bb.height)
    px_per = bb.height / (y1 - y0)
    lh = 13 * S / px_per
    ticks = np.arange(np.floor((y0 - lh) / step) * step, y1 + lh + step, step)
    ax.set_yticks([])
    k = UI_SCALE * 0.95
    g = _scale_geometry(ax, fig, font, f"{last:,.2f}")
    clip = Bbox([[bb.x1, bb.y0], [fig.bbox.x1, bb.y1]])
    y_last = ax.transData.transform((0, last))[1]
    for v in ticks:
        y = ax.transData.transform((0, v))[1]
        if countdown is not None and -30 * k < y - y_last < 14 * k:   # under the last-price box
            continue
        t = fig.text(g["text_left"], y, f"{v:,.2f}", transform=IdentityTransform(), ha="left", va="center",
                     fontsize=_px(12), color=TV["scale"], fontfamily=font, zorder=20)
        t.set_clip_box(clip)
        t.set_clip_on(True)
    # Last-price label as in replay mode: the price centred on the dotted line, the bar countdown
    # 13 px under it, in one box (2 px corner radius) in the candle's colour. From the reference:
    # box top 8 px above the price's centre, bottom 9 px below the countdown's centre.
    # Sized to the text (the reference's text is the same pixel height as ours): 14 px line pitch,
    # 7 px above the price's centre, 9 px below the countdown's centre, 1 px corner radius.
    if countdown is None:                            # live price off-screen: no label box
        ax._tv_scale = g
        return
    pitch = 14 * k
    top, bottom = y_last + 7 * k, y_last - pitch - 9 * k
    fig.add_artist(FancyBboxPatch((g["box_left"], bottom), g["box_right"] - g["box_left"], top - bottom,
                                  boxstyle="round,pad=0,rounding_size=1", transform=IdentityTransform(),
                                  facecolor=last_col, edgecolor="none", zorder=21))
    for k, txt in enumerate((f"{last:,.2f}", countdown)):
        fig.text(g["text_left"], y_last - k * pitch, txt, transform=IdentityTransform(), ha="left", va="center",
                 fontsize=_px(12), color="white", fontfamily=font, zorder=22)
    ax._tv_scale = g


def _time_scale(ax, fig, disp, font):
    """Bottom time scale, drawn by hand and clipped where the price scale starts."""
    from matplotlib.transforms import Bbox
    every = getattr(ax, "_tv_every", None) or _time_every(ax)
    x0, x1 = ax.get_xlim()
    bb = ax.get_window_extent()
    bar_px = bb.width / (x1 - x0)
    ticks = [(i, lab, b) for i, lab, b in _time_ticks(disp, every) if x0 - 3 <= i <= x1 + 6]
    days = [i for i, _, b in ticks if b]
    ticks = [(i, lab, b) for i, lab, b in ticks if b or all(abs(i - d) * bar_px >= 40 * UI_SCALE for d in days)]
    ax.set_xticks([])
    clip = Bbox([[fig.bbox.x0, bb.y0 - 40 * UI_SCALE], [bb.x1, bb.y0]])
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for i, lab, bold in ticks:
        t = ax.annotate(lab, (i, 0), xycoords=tr, xytext=(0, -_px(9)), textcoords="offset points", ha="center",
                        va="top", fontsize=_px(12), color=TV["scale"], fontfamily=font,
                        fontweight="bold" if bold else "normal", annotation_clip=False, zorder=20)
        t.set_clip_box(clip)
        t.set_clip_on(True)


def _gear_icon(fig, ax):
    """The settings cog in the corner under the price scale."""
    bb = ax.get_window_extent()
    g = getattr(ax, "_tv_scale", None)
    cx = g["text_left"] + g["text_w"] / 2 if g else bb.x1 + (fig.bbox.width - bb.x1) * 0.62   # under the labels
    cy = bb.y0 - (9 + 6) * UI_SCALE
    r = 7 * UI_SCALE
    for p in (RegularPolygon((cx, cy), 6, radius=r, orientation=np.pi / 6),
              Circle((cx, cy), r * 0.38)):
        p.set_transform(IdentityTransform())
        p.set_facecolor("none")
        p.set_edgecolor(TV["scale"])
        p.set_linewidth(_px(1.3))
        fig.add_artist(p)


def _pts(v: float) -> str:
    return f"{v:+,.0f}" if abs(v - round(v)) < 0.05 else f"{v:+,.1f}"


def _radial_glow(ax, xc, yc, w, h, color, strength=0.5):
    """A soft elliptical glow behind a label (not on the letters themselves)."""
    from matplotlib.colors import to_rgb
    yy, xx = np.mgrid[-1:1:64j, -1:1:96j]
    a = np.clip(1 - np.sqrt(xx ** 2 + yy ** 2), 0, 1) ** 1.2 * strength
    img = np.zeros((64, 96, 4))
    img[..., :3] = to_rgb(color)
    img[..., 3] = a
    xl, yl = ax.get_xlim(), ax.get_ylim()
    ax.imshow(img, extent=(xc - w / 2, xc + w / 2, yc - h / 2, yc + h / 2), aspect="auto",
              interpolation="bilinear", zorder=12.5)
    ax.set_xlim(xl)
    ax.set_ylim(yl)


def _rect_gap(a, b, y_per_x):
    """Gap between two (x0, x1, y0, y1) rectangles, with y converted to x units (0 if they overlap)."""
    gx = max(0.0, b[0] - a[1], a[0] - b[1])
    gy = max(0.0, b[2] - a[3], a[2] - b[3]) / y_per_x if y_per_x else 0.0
    return float(np.hypot(gx, gy))


def _place_pnl(ax, fig, zones, lows, highs, arrows=(), rng=1.0, pool_boxes=(), hlines=(), font=None) -> list:
    """Put each zone's $ result just beyond its TP (or SL), never on top of a candle.

    Starting at the TP/SL edge, it steps outward (and sideways if needed) until the label is clear
    of every candle, the other zones, pool boxes, arrows and labels already placed. The y-axis is
    stretched if the only clear spot is past the top or bottom of the chart.
    """
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    x_lo, x_hi = ax.get_xlim()
    glow_pad = 3                                     # points of glow around the text
    taken: list = list(pool_boxes)                   # blocked areas (the compass), labels and arrows
    # Execution arrows and their "1 @ price" labels (about 80 x 40 px together)
    bb = ax.get_window_extent()
    hw = 42 * UI_SCALE * (x_hi - x_lo) / bb.width
    hh = 44 * UI_SCALE * (ax.get_ylim()[1] - ax.get_ylim()[0]) / bb.height
    for x, y, below, *_ in arrows:
        taken.append((x - hw, x + hw, y - hh, y) if below else (x - hw, x + hw, y, y + hh))
    y_min, y_max = ax.get_ylim()
    for x0, x1, y0, y1, text, col, d in zones:
        t = ax.text(0, 0, text, fontsize=10.5, fontweight="bold", color=col, zorder=13, ha="left", va="center",
                    fontfamily=font or tv_font())
        bb = t.get_window_extent(renderer)
        (dx0, dy0), (dx1, dy1) = inv.transform([(0, 0), (bb.width + 2 * glow_pad, bb.height + 2 * glow_pad)])
        tw, th_ = abs(dx1 - dx0), abs(dy1 - dy0)
        edge = y1 if d > 0 else y0
        xc = (x0 + x1) / 2 - tw / 2

        def clear(cx, cy, strict=True):
            if cx < x_lo or cx + tw > x_hi:
                return False
            # keep a margin round the label (its glow) so it never touches a candle either
            mx, my = 0.8, th_ * 0.45
            a_, b_ = int(max(0, np.floor(cx - 1.5))), int(min(len(lows) - 1, np.ceil(cx + tw + 1.5)))
            for i in range(a_, b_ + 1):
                if (i + 0.4 > cx - mx and i - 0.4 < cx + tw + mx
                        and lows[i] <= cy + th_ / 2 + my and highs[i] >= cy - th_ / 2 - my):
                    return False
            if any(p0 < cx + tw + mx and p1 > cx - mx and abs(yl - cy) < th_ / 2 + my for (p0, p1, yl) in hlines):
                return False                         # never touch a lane or entry line
            if any(p0 < cx + tw and p1 > cx and q0 < cy + th_ / 2 and q1 > cy - th_ / 2
                   for (p0, p1, q0, q1) in taken):
                return False
            if not strict:
                return True
            # The label must read as belonging to its own trade: no other trade's box may be nearer.
            own = _rect_gap((cx, cx + tw, cy - th_ / 2, cy + th_ / 2), (x0, x1, y0, y1), th_ / tw)
            return all(_rect_gap((cx, cx + tw, cy - th_ / 2, cy + th_ / 2), z[:4], th_ / tw) > own
                       for z in zones if z[:4] != (x0, x1, y0, y1))

        spot = None
        # First go straight out from the TP/SL edge (above for a buy TP, below for a sell TP);
        # only if that never clears, allow the label to slide sideways.
        passes = [(strict, sh, st) for strict in (True, False)
                  for sh, st in (((0, 0.3, -0.3, 0.6, -0.6), 24), ((1, -1, 1.5, -1.5, 2, -2, 2.5, -2.5), 40))]
        for strict, shifts, steps in passes:
            for k in range(steps):
                cy = edge + d * (th_ * 0.6 + k * th_ * 0.5)
                for sx in shifts:
                    cx = xc + sx * tw
                    if clear(cx, cy, strict):
                        spot = (cx, cy)
                        break
                if spot:
                    break
            if spot:
                break
        if spot is None:
            spot = (xc, edge + d * th_ * 0.6)
        cx, cy = spot
        t.set_position((cx + tw * 0.02, cy))
        if col == TV["up"]:                          # wins: full glow
            _radial_glow(ax, cx + tw / 2, cy, tw * 1.5, th_ * 2.6, col)
        else:                                        # losses: a fainter, tighter glow
            _radial_glow(ax, cx + tw / 2, cy, tw * 1.3, th_ * 2.2, col, strength=0.22)
        # If the label had to move away from its zone, connect it with a thin leader line.
        # Only when the label had to move sideways off its zone: a short dotted leader back to it.
        if not (cx < x1 and cx + tw > x0):
            lx = cx + tw if cx + tw < x0 else cx
            ax.plot([lx, x0 if cx + tw < x0 else x1], [cy, edge], color=col, lw=0.9, alpha=0.8,
                    ls=(0, (1, 1.5)), zorder=12)
        taken.append((cx, cx + tw, cy - th_ / 2, cy + th_ / 2))
        y_min, y_max = min(y_min, cy - th_), max(y_max, cy + th_)
    ax.set_ylim(y_min, y_max)
    return taken


CAL_SESSIONS = ("Asia", "London", "New York")
CAL_BOTTOM = 0.072                   # figure fraction where the calendar ends (the image is cropped below)


def _short_session(name: str) -> str:
    return "New York" if "New York" in name or name == "Business" else name


def _session_calendar(fig, df, settings, rec, day_recaps, part: int = 1, parts: int = 1):
    """P&L-calendar style tiles under the chart: Asia, London, New York (incl. Business), Day Total.

    Each session tile lists its trades (time, side, $ for 1 NQ) green for a win, red for
    a loss, in time order, and is shaded green/red by the session's net. Sessions after the one shown aren't over
    yet when this image posts, so they stay blank. The Day Total tile stays grey; its text is
    green/red by the day's net so far.

    A busy session (more than 8 trades) shows only its better half (by P&L): `rec` is that part.
    Its tile lists the part's trades only (as the chart does), with a note of how many trades
    came earlier or later; the tile's $ and the Day Total stay the whole session's and day's.
    """
    full = {_short_session(r.name): r for r in day_recaps}
    by_name = dict(full)
    me = _short_session(rec.name)
    if parts > 1:
        by_name[me] = rec
    order = {n: i for i, n in enumerate(CAL_SESSIONS)}
    upto = order.get(_short_session(rec.name), len(CAL_SESSIONS) - 1)
    x0, x1, y_top, y_bot, head_h = 0.03, 0.97, 0.282, CAL_BOTTOM, 0.022
    w = (x1 - x0) / 4
    # Header strip with the tile names (like the weekday row of a calendar)
    fig.add_artist(Rectangle((x0, y_top - head_h), x1 - x0, head_h, transform=fig.transFigure,
                             facecolor=PAGE["tile"], edgecolor="none"))
    names = list(CAL_SESSIONS) + ["Day Total"]
    nets = []                                         # None: session not traded (yet)
    for k, nm in enumerate(names[:3]):
        r = full.get(nm) if k <= upto else None
        nets.append(sum(t.points for t in r.trades) if r and r.trades else None)
    traded = [v for v in nets if v is not None]
    nets.append(sum(traded) if traded else None)
    for k, nm in enumerate(names):
        v = nets[k]
        hc = PAGE["muted"] if v is None or abs(v) < 1e-9 else (PAGE["win"] if v > 0 else PAGE["loss"])
        fig.text(x0 + w * (k + 0.5), y_top - head_h / 2, nm, fontsize=6.8, color=hc, ha="center",
                 va="center", fontweight="bold" if hc != PAGE["muted"] else "regular")
    tile_top = y_top - head_h - 0.002
    th = tile_top - y_bot
    lh = 0.0125                                       # line height for the trade list
    max_lines = int((th - 0.072 - 0.008) / lh) + 1
    day_pts, day_taps, day_held, day_broken = 0.0, 0, 0, 0
    for k, nm in enumerate(names):
        tx = x0 + w * k
        r = by_name.get(nm) if k < 3 and k <= upto else None
        trades = sorted(r.trades, key=lambda t: t.tap_idx) if r else []
        whole = full.get(nm).trades if r is not None and full.get(nm) is not None else trades
        net = round(sum(t.points for t in whole), 2)       # as the header rounds it
        if k < 3:
            day_pts += net
            day_taps += len(whole)
            day_held += sum(1 for t in whole if t.lanes >= 1)
            day_broken += sum(1 for t in whole if t.result == "loss")
            face = PAGE["tile"] if not trades or abs(net) < 1e-9 else (PAGE["tile_up"] if net > 0 else PAGE["tile_down"])
        else:
            net = round(day_pts, 2)
            face = PAGE["tile"]
        fig.add_artist(Rectangle((tx + 0.001, y_bot), w - 0.002, th, transform=fig.transFigure, facecolor=face,
                                 edgecolor=PAGE["tile_line"], linewidth=0.6))
        cx = tx + w / 2
        col = PAGE["win"] if net > 0 else (PAGE["loss"] if net < 0 else PAGE["flat"])
        if k < 3 and not trades:
            fig.text(cx, tile_top - 0.028, "–", fontsize=13, color=PAGE["muted"], ha="center", va="center", fontweight="regular")
            fig.text(cx, tile_top - 0.05, "not yet traded" if k > upto else "no trades",
                     fontsize=6.5, color=PAGE["muted"], ha="center", va="center", fontweight="regular")
            continue
        fig.text(cx, tile_top - 0.025, fmt_usd(net * POINT_VALUE), fontsize=12.5, fontweight="bold", color=col,
                 ha="center", va="center")
        sub = f"{_pts(net)} pts"
        fig.text(cx, tile_top - 0.047, sub, fontsize=6.5, color=PAGE["muted"], ha="center", va="center", fontweight="regular")
        if k == 3:
            continue
        # In time order, top to bottom. If they don't all fit, the smallest results (scratches
        # first) go into "+N more", so big wins and losses are never the ones hidden.
        note = 1 if parts > 1 and nm == me and len(whole) > len(trades) else 0   # the "+N in part" line
        lh = 0.0125
        if parts > 1 and nm == me and len(trades) + note > max_lines:
            # A split session's tile packs its rows a little tighter so it can list all of the
            # image's trades (the chart shows them all), down to the font's own height.
            lh = max(0.0108, 0.0125 * (max_lines - 1) / (len(trades) + note - 1))
        room = int(0.0125 * (max_lines - 1) / lh) + 1 - note
        keep = trades if len(trades) <= room else sorted(trades, key=lambda t: -abs(t.points))[:room - 1]
        rows = sorted(keep, key=lambda t: t.tap_idx)
        for j, t in enumerate(rows):
            y = tile_top - 0.072 - j * lh
            c = PAGE["win"] if t.points > 0 else (PAGE["loss"] if t.points < 0 else PAGE["flat"])
            fig.text(tx + 0.014, y, f"{to_display(df.index[t.tap_idx], settings):%H:%M}", fontsize=7, color=c,
                     va="center", fontweight="regular")
            fig.text(cx - 0.01, y, t.side.capitalize(), fontsize=7, color=c, va="center", ha="center",
                     fontweight="regular")
            fig.text(tx + w * 0.62, y, fmt_usd(t.points * POINT_VALUE), fontsize=7, color=c, va="center",
                     ha="left", fontweight="bold")          # left-aligned so the signs line up
        extra = len(rows)
        if len(trades) > len(rows):  # noqa
            fig.text(cx, tile_top - 0.072 - len(rows) * lh, f"+{len(trades) - len(rows)} more", fontsize=6.5,
                     color=PAGE["muted"], ha="center", va="center", fontweight="regular")
            extra += 1
        others = len(whole) - len(trades)
        if parts > 1 and nm == me and others > 0:
            first = min(t.tap_idx for t in trades)
            before = sum(1 for t in whole if t.tap_idx < first)
            after = others - before
            where = " · ".join(x for x in (f"+{before} earlier" if before else "", f"+{after} later" if after else "") if x)
            fig.text(cx, tile_top - 0.072 - extra * lh, where, fontsize=6.5, color=PAGE["muted"],
                     ha="center", va="center", fontweight="regular")



# Trio "Range Projection Heatmap" (Pine v1.8), Gradient-to-price style with Live extremes: each session's upside
# (low + average range) and downside (high - average range) projection as dotted levels, with a
# fill from each level towards the close that is strongest at the level and fades out, lit more
# as price closes in (exponential ramp, base 2). Once price is through a level the fill becomes
# a fixed band (4% of the average range) on the far side. Plus the session's high and low as
# dashed lines bounded to the session, with its name above. Levels are the model's own targets.
RH_UP, RH_DN = "#26a69a", "#ef5350"
RH_PEAK_ALPHA = 0.55          # transparency 45 at full glow
RH_MIN_GLOW = 0.10
RH_STRIP = 0.04               # breach band, share of the average range
RH_ROWS = 240                 # vertical resolution of the fade


def _rh_glow(prox: float) -> float:
    return RH_MIN_GLOW + (1 - RH_MIN_GLOW) * (2.0 ** prox - 1.0)


def _rh_side(ax, xs, closes, levels, avg, up: bool, colour: str):
    """One side's gradient as a single image (one column per bar, each with that bar's level,
    which steps with the session's running high/low) plus its dotted level."""
    th = avg * RH_STRIP
    ends = [(c if c <= lv else lv + th) if up else (c if c >= lv else lv - th) for c, lv in zip(closes, levels)]
    lo, hi = min(min(ends), min(levels)), max(max(ends), max(levels))
    if hi - lo <= 0:
        return
    ys = np.linspace(lo, hi, RH_ROWS)
    img = np.zeros((RH_ROWS, len(xs), 4))
    img[..., :3] = matplotlib.colors.to_rgb(colour)
    for j, (c, e, lv) in enumerate(zip(closes, ends, levels)):
        prox = 1 - min(1.0, max(0.0, (lv - c) if up else (c - lv)) / avg)
        a = _rh_glow(prox) * RH_PEAK_ALPHA
        span = abs(lv - e)
        if span <= 0:
            continue
        inside = (ys >= min(lv, e)) & (ys <= max(lv, e))
        img[inside, j, 3] = a * (1 - np.abs(ys[inside] - lv) / span)
    ax.imshow(img, extent=(xs[0] - 0.5, xs[-1] + 0.5, lo, hi), origin="lower", aspect="auto",
              interpolation="nearest", zorder=0.8)
    ax.plot(xs, levels, ls="none", marker="o", ms=_px(2.2), mew=0, color=colour, zorder=2.5)


def _range_heatmap(ax, df, projections, s0: int, s1: int, X, TVF, levels=None) -> list:
    """Draw every session's projection heatmap that falls in bars s0..s1. `levels` is the pool
    book's per-bar (up, down) projections (live extremes, v1.0); without it the session's first
    bar fixes them (v0.8). Returns (x, session high, name) for the session labels."""
    idx = df.index
    last = len(df) - 1
    labels = []
    for a, b, name, up, dn, avg in projections or []:
        i0, i1 = int(idx.searchsorted(a)), min(int(idx.searchsorted(b)) - 1, last)
        if i1 < i0 or avg <= 0:
            continue
        v0, v1 = max(i0, s0), min(i1, s1)
        if v1 < v0:
            continue
        xs = [X(i) for i in range(v0, v1 + 1)]
        closes = df["close"].to_numpy()[v0:v1 + 1]
        if levels is not None and len(levels[0]) == len(df):
            ups, dns = list(levels[0][v0:v1 + 1]), list(levels[1][v0:v1 + 1])
        else:
            ups, dns = [up] * len(xs), [dn] * len(xs)
        _rh_side(ax, xs, closes, ups, avg, True, RH_UP)
        _rh_side(ax, xs, closes, dns, avg, False, RH_DN)
        seg = df.iloc[i0:i1 + 1]
        s_hi, s_lo = float(seg["high"].max()), float(seg["low"].min())
        for y in (s_hi, s_lo):
            ax.plot([xs[0] - 0.5, xs[-1] + 0.5], [y, y], color="#d1d4dc", lw=_px(1), ls=(0, (4, 3)),
                    alpha=0.85, zorder=2.6)
        if len(xs) >= 20:                          # name only when enough of the session is in view
            labels.append(((xs[0] + xs[-1]) / 2, s_hi, name))
    return labels


def _label_pool(ax, pool, x0, lo, hi, edge, text):
    ax.text(x0 + 0.3, hi if pool.side == "buy" else lo, text, ha="left",
            va="bottom" if pool.side == "buy" else "top", fontsize=_px(13), fontweight="bold",
            color="white", zorder=9, fontfamily=tv_font(),
            bbox=dict(boxstyle="round,pad=0.15", fc=edge, ec="none", alpha=0.9))


def render_session(df, rec, settings, day, out: Path, instrument: str = "NQ",
                   items=None, part: int = 1, parts: int = 1, day_recaps=None,
                   label: str = "SESSION REVIEW", chart_only: bool = False,
                   pool_labels: dict | None = None, window: tuple | None = None,
                   extra_pools: list | None = None, coords: bool = False, no_pnl: bool = False,
                   solid_pools: list | None = None,
                   caption: str | None = None) -> Path:
    """`pool_labels`: {id(pool): "P3"} names drawn on the pools; `window`: (first bar, last bar) the
    chart must cover; `extra_pools`: pools drawn as boxes with no trades (pools nobody touched).
    The last three are for tools/compare_month.py."""
    setup_fonts()
    brand = settings["brand"]
    idx = df.index
    shown = sorted(items if items is not None else rec.shown, key=lambda x: x[0].tap_idx)
    first = min([t.tap_idx for t, _ in shown] + ([window[0]] if window else []))
    last = max([exit_idx(t, k) for t, k in shown] + ([window[1]] if window else []))
    s0 = max(0, first - 22)
    # Widen the window to the left so the compass pool's swing start (and the compass) fits.
    # The compass should feature whenever possible: take the first pool (by when it formed) whose
    # swing start is within COMPASS_REACH bars of the window, and widen the window to include it.
    # Looking back at a finished session: the visible chart ends ~12 bars after the last exit, but
    # the candles carry on past the edge (cut off by the price scale), as in a scrolled-back screenshot.
    s1_vis = min(len(df) - 1, last + 12)
    s1 = min(len(df) - 1, last + 40)
    fit = bool(getattr(rec, "fit", False))
    if fit:                                          # v1.13: the whole session, at its pools' scale
        ia = int(idx.searchsorted(rec.start))
        ib = int(idx.searchsorted(rec.end)) - 1
        s0 = max(0, ia - FIT_LEFT)
        s1_vis = min(len(df) - 1, max(ib + FIT_RIGHT, last + 4))   # a trade held past the session: to its exit
        s1 = min(len(df) - 1, s1_vis + 28)
    for pl in (sorted({id(t.pool): t.pool for t, _ in shown}.values(), key=lambda q: q.ready_idx) if not fit else []):
        if s0 - pl.origin_idx + 8 <= COMPASS_REACH:
            # The tool sits left of the swing start (the blue arrow's tip is on it): include enough
            # bars before the start for the whole ring to sit over real candles.
            ax_px = AX_RECT[2] * 7.2 * DPI
            need = (BLUE_LEN + 1.1) * COMPASS_R_PX
            core = (s1_vis - pl.origin_idx) + 3
            before = int(np.ceil(need * core / (ax_px - need))) + 1
            s0 = max(0, min(s0, pl.origin_idx - before))
            break
    # Squared screenshot: one bar across is worth `scale` points up, exactly as the back end squares
    # the chart, so a pool measured off this picture with the compass matches the one drawn. That
    # fixes how much price fits for a given number of bars; zoom out (more bars on the left) until
    # the session's range fits, up to MAX_SQUARE_BARS.
    scale = getattr(rec, "scale", None) if SQUARE_SCREENSHOT else None
    if scale:
        seg = df.iloc[s0:s1_vis + 1]
        rng_p = float(seg["high"].max() - seg["low"].min())
        w_px, h_px = AX_RECT[2] * 7.2 * DPI, AX_RECT[3] * 9.0 * DPI
        usable = 1 - (OVERLAY_PX + 50) * UI_SCALE / h_px
        bars_needed = int(np.ceil(rng_p * 1.2 * w_px / (h_px * scale * usable)))
        have = s1_vis - s0 + 5
        if bars_needed > have:
            s0 = max(0, s0 - min(bars_needed, MAX_SQUARE_BARS) + have)
    w = df.iloc[s0:s1 + 1]
    n = len(w)
    o, h, l, c = (w[k].to_numpy() for k in ("open", "high", "low", "close"))
    X = lambda i: i - s0                                            # noqa: E731
    n_vis = X(s1_vis) + 1                                           # bars inside the visible chart
    # v0.9: `items` is every trade in the session's tiles, so chart and tiles agree.
    shown.sort(key=lambda x: x[0].tap_idx)

    fig = plt.figure(figsize=(7.2, 9.0), dpi=150, facecolor=PAGE["bg"])
    # The chart reads as a TradingView screenshot pasted into the card: its own background, no border.
    fig.add_artist(Rectangle((CHART_PANEL[0], CHART_PANEL[1]), CHART_PANEL[2], CHART_PANEL[3],
                             transform=fig.transFigure, facecolor=TV["bg"], edgecolor="none", zorder=-10))
    ax = fig.add_axes(AX_RECT, facecolor=TV["bg"])
    TVF = tv_font()

    # Pools (only those traded here), as TradingView rectangles
    pool_boxes: list = []
    pools = {}
    for t, _ in shown:
        pools.setdefault(id(t.pool), (t.pool, []))[1].append(t)
    pool_art: list = []                             # redrawn from the screenshot's own scale at the end
    for pool, ts in pools.values():
        fill, edge = (POOL_BID if pool.side == "buy" else POOL_OFFER)
        lo, hi = pool.zone
        x0 = max(X(pool.extreme_idx), -0.5)          # from the compass's vertical line at the swing extreme
        x1 = min(max(X(exit_idx(t, "held")) for t in ts) + 6, n - 0.5)
        if pool.end_idx is not None:
            x1 = min(x1, X(pool.end_idx) + 0.5)
        x1 = max(x1, max(X(t.tap_idx) for t in ts) + 2)
        if id(pool) in {id(q) for q in (extra_pools or [])}:   # also drawn as a pool on the chart: one solid
            xe_ = X(pool.end_idx) + 0.5 if pool.end_idx is not None else n - 0.5   # box to where it would end
            x1 = max(x1, min(xe_, X(window[1]) + 0.5 if window else n - 0.5, n - 0.5))
        r_fill = ax.add_patch(Rectangle((x0, lo), x1 - x0, hi - lo, facecolor=fill, alpha=0.42, edgecolor="none",
                                        zorder=1))
        r_edge = ax.add_patch(Rectangle((x0, lo), x1 - x0, hi - lo, facecolor="none", edgecolor=edge, lw=_px(1),
                                        alpha=0.8, zorder=2))
        mid_line, = ax.plot([x0, x1], [pool.mid] * 2, color=edge, lw=_px(1), alpha=0.6, zorder=2)
        pool_boxes.append((x0, x1, lo, hi))
        pool_art.append((pool, r_fill, r_edge, mid_line))
        if pool_labels and id(pool) in pool_labels:
            _label_pool(ax, pool, x0, lo, hi, edge, pool_labels[id(pool)])

    traded_ids = set(pools)
    solid_ids = {id(q) for q in (solid_pools or [])}
    for pool in [q for q in (solid_pools or []) if id(q) not in traded_ids]:   # target pools that were hit
        fill, edge = (POOL_BID if pool.side == "buy" else POOL_OFFER)
        lo, hi = pool.zone
        x0 = max(X(pool.extreme_idx), -0.5)
        xe = X(pool.end_idx) + 0.5 if pool.end_idx is not None else n - 0.5
        x1 = min(xe, X(window[1]) + 0.5 if window else n - 0.5, n - 0.5)
        if x1 <= x0:
            continue
        ax.add_patch(Rectangle((x0, lo), x1 - x0, hi - lo, facecolor=fill, alpha=0.42, edgecolor="none", zorder=1))
        ax.add_patch(Rectangle((x0, lo), x1 - x0, hi - lo, facecolor="none", edgecolor=edge, lw=_px(1), alpha=0.8,
                               zorder=2))
        ax.plot([x0, x1], [pool.mid] * 2, color=edge, lw=_px(1), alpha=0.6, zorder=2)
        pool_boxes.append((x0, x1, lo, hi))
        if pool_labels and id(pool) in pool_labels:
            _label_pool(ax, pool, x0, lo, hi, edge, pool_labels[id(pool)])
    for pool in extra_pools or []:                  # drawn but never touched: outline only
        if id(pool) in traded_ids or id(pool) in solid_ids:
            continue                                 # already drawn solid
        fill, edge = (POOL_BID if pool.side == "buy" else POOL_OFFER)
        lo, hi = pool.zone
        x0 = max(X(pool.extreme_idx), -0.5)
        xe = X(pool.end_idx) + 0.5 if pool.end_idx is not None else n - 0.5
        x1 = min(xe, X(window[1]) + 0.5 if window else n - 0.5, n - 0.5)
        if x1 <= x0:
            continue
        ax.add_patch(Rectangle((x0, lo), x1 - x0, hi - lo, facecolor=fill, alpha=0.18, edgecolor=edge,
                               lw=_px(1), ls=(0, (3, 2)), zorder=1))
        ax.plot([x0, x1], [pool.mid] * 2, color=edge, lw=_px(1), alpha=0.45, ls=(0, (3, 2)), zorder=2)  # middle
        pool_boxes.append((x0, x1, lo, hi))
        if pool_labels and id(pool) in pool_labels:
            _label_pool(ax, pool, x0, lo, hi, edge, pool_labels[id(pool)])

    ys = [l[:n_vis].min(), h[:n_vis].max()]
    rng = max(h.max() - l.min(), 40.0)
    arrows: list = []                               # drawn after the y-limits are known

    def arrow(x, below: bool, color: str, label: str):
        i = int(round(x))
        arrows.append((x, l[i] if below else h[i], below, color, label))
        ys.append(l[i] - rng * 0.1 if below else h[i] + rng * 0.1)

    zones: list = []                                # (x0, x1, y0, y1, text, colour) for PnL labels
    range_notes: list = []                          # (bar, price, text) for trades that hit the session range
    hlines: list = []                               # (x0, x1, y) lane / entry lines text mustn't touch
    for t, kind in shown:
        buy = t.side == "buy"
        xt, xe = X(t.tap_idx), X(exit_idx(t, kind))
        if kind == "held":
            lo, hi = sorted((t.entry, t.tp_level))
            if getattr(t, "tp_note", None):          # training: which target it took profit at
                range_notes.append((t.tp_idx, t.tp_level, t.tp_note))
            elif getattr(t, "range_hit", False):
                # Targeted the session's average range: the heatmap draws that level; point at it
                range_notes.append((t.tp_idx, t.tp_level, "Session range hit"))
            k0 = int(abs(t.entry - t.anchor) // LANE)
            # A lane on the high/low the lanes are counted from, then one at each lane reached; none when
            # the trade's target wasn't the swimlanes (training: session range / pool targets, Thomas 4 Dec)
            if not getattr(t, "no_lanes", False):
                _lane(ax, fig, xt - 0.5, xt + max(xe - xt, 1) + 0.5, t.anchor)
                hlines.append((xt - 0.5, xt + max(xe - xt, 1) + 0.5, t.anchor))
                ys.append(t.anchor)
                # v1.16 trades count their lanes from the turn: every lane from there, including any between
                # the turn and the entry (8 Dec); older trades from the first lane past the entry
                for k in range(1 if getattr(t, "no_entry_line", False) else k0 + 1, k0 + t.lanes + 1):
                    y = t.anchor + k * LANE if buy else t.anchor - k * LANE
                    _lane(ax, fig, xt - 0.5, xt + max(xe - xt, 1) + 0.5, y)
                    hlines.append((xt - 0.5, xt + max(xe - xt, 1) + 0.5, y))
            ys += [lo, hi]
            exit_price = t.tp_level
            zones.append((xt - 0.5, xt + max(xe - xt, 1) + 0.5, lo, hi, fmt_usd(t.points * POINT_VALUE), TV["up"],
                          1 if buy else -1))             # label goes beyond the TP: above for buys
        else:
            stop = (float(t.exit_price) if getattr(t, "exit_price", None) is not None     # training: a stop level
                    else float(df["close"].iloc[t.end_idx]))
            lo, hi = sorted((t.entry, stop))
            # (no stop-loss box: Thomas, 25 Nov; the exit arrow and its price show the exit)
            ys += [lo, hi]
            exit_price = stop
            zones.append((xt - 0.5, xt + max(xe - xt, 1) + 0.5, lo, hi, fmt_usd(t.points * POINT_VALUE), TV["down"],
                          -1 if buy else 1))             # beyond the SL: below for buys
        if not getattr(t, "no_entry_line", False):  # training: lanes only, from the turn (Thomas, 4 Dec)
            ax.plot([xt - 0.5, xt + max(xe - xt, 1) + 0.5], [t.entry, t.entry], color=TV["scale"], lw=_px(1),
                    alpha=0.5, zorder=4)
        hlines.append((xt - 0.5, xt + max(xe - xt, 1) + 0.5, t.entry))
        # TradingView execution markers: blue arrow under a buy, red arrow over a sell, "1 @ price"
        arrow(xt, below=buy, color=TV["exec_buy"] if buy else TV["down"], label=f"1 @ {_tick(t.entry):.2f}")
        arrow(xe, below=not buy, color=TV["down"] if buy else TV["exec_buy"], label=f"1 @ {_tick(exit_price):.2f}")

    # Trio session-range heatmap for every session in view (drawn under the candles)
    session_labels = _range_heatmap(ax, df, getattr(rec, "projections", []), s0, s1, X, TVF,
                                    getattr(rec, "range_levels", None))

    # Candles, TradingView colours (1 px wicks)
    xs = np.arange(n)
    up = c >= o
    cols = np.where(up, TV["up"], TV["down"])
    ax.vlines(xs, l, h, colors=cols, linewidth=_px(1), zorder=5)
    ax.bar(xs, np.maximum(np.abs(c - o), 0.25), bottom=np.minimum(o, c), width=0.68, color=cols, zorder=6)
    # Rogue's Dealer Inventory Exposure bubbles (Clear Edge Algo), over the candles (v1.6.1)
    if DEALER_BUBBLES and "volume" in df:
        from .dealer import draw as _dealer
        _dealer(ax, df, s0, s1, X, POOL_BID[1], POOL_OFFER[1], _px, TVF)   # bid/offer pool colours

    # Session end marker (dotted vertical line)
    se = X(int(idx.searchsorted(rec.end)))
    if 0 < se < n:
        ax.axvline(se - 0.5, color=TV["faint"], lw=_px(1), ls=(0, (2, 3)), zorder=1)

    pad = (max(ys) - min(ys)) * 0.04
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    if fit:
        seg = df[(idx >= rec.start) & (idx < rec.end)]
        lo_s, hi_s = float(seg["low"].min()), float(seg["high"].max())
        m_s = (max(hi_s - lo_s, 1.0) / FIT_SHARE - (hi_s - lo_s)) / 2
        y0f, y1f = lo_s - m_s, hi_s + m_s            # the session's range in the middle 3/4
        x_vis = X(min(len(df) - 1, ib + FIT_RIGHT)) + 1
        # A trade held past its session (Thomas, 7 Dec): zoom out on both axes by the same factor so its exit
        # and lanes fit and the squaring (points per bar) stays the same
        lv = []
        for t, kind in shown:
            lv += [t.entry, getattr(t, "tp_level", None) if kind == "held" else getattr(t, "exit_price", None)]
            if kind == "held" and not getattr(t, "no_lanes", False):
                lv.append(t.anchor)
            xi = exit_idx(t, kind)                   # the exit candle: its arrow and label sit beyond it
            if xi is not None and 0 <= xi < len(df):
                lv += [float(df["low"].iloc[xi]), float(df["high"].iloc[xi])]
        lv = [float(v) for v in lv if v is not None]
        room = 0.14 * (y1f - y0f)                    # arrow + "1 @ price" label beyond a level
        out_lo, out_hi = min(lv, default=y0f) < y0f, max(lv, default=y1f) > y1f
        need_lo = min([y0f] + [v - room for v in lv]) if out_lo else y0f
        need_hi = max([y1f] + [v + room for v in lv]) if out_hi else y1f
        f = max(1.0, (n_vis) / max(x_vis, 1), (need_hi - need_lo) / (y1f - y0f))
        if f > 1.0:
            span = (y1f - y0f) * f
            mid = (need_lo + need_hi) / 2
            y0f, y1f = mid - span / 2, mid + span / 2
        ax.set_ylim(y0f, y1f)
        ax._squared = True                           # later edge snaps shift, never stretch, the scale
        n_vis = int(round(x_vis * f))
    ax.set_xlim(-1, n_vis + 1)                       # refined by _snap_right_edge
    for side in ax.spines.values():
        side.set_visible(False)
    ax.yaxis.tick_right()

    # Last price: dotted line across the chart (drawn now; its scale label is added with the ticks)
    # The live price is today's latest bar, wherever the scrolled-back chart is looking.
    live_o, live_c = float(df["open"].iloc[-1]), float(df["close"].iloc[-1])
    last_col = TV["up"] if live_c >= live_o else TV["down"]
    live_line = ax.axhline(live_c, color=last_col, lw=_px(1), ls=(0, (1, 2.5)), zorder=2)

    # Legend (top left), as in TradingView: symbol, interval, exchange, then the last bar's OHLC
    legend = _legend(ax, fig, df, instrument, TVF)
    # Like TradingView's auto-scale, keep candles out from under the overlay at the top left.
    for _ in range(0 if fit else 5):
        lx0, lx1, ly0, ly1 = _bbox_data(ax, fig, legend)
        under = [h[i] for i in range(n_vis) if lx0 - 1 <= i <= lx1 + 1]
        if not under or max(under) < ly0:
            break
        y0_, y1_ = ax.get_ylim()
        ax.set_ylim(y0_, y1_ + (max(under) - ly0) * 1.3)

    # The compass goes on the first pool drawn in this image whose swing starts on the chart:
    # the blue arrow's tip sits on the swing's start, the red arrow points at its other end.
    cpool = next((pl for pl in sorted((v[0] for v in pools.values()), key=lambda q: q.ready_idx)
                  if X(pl.origin_idx) >= 0), None)
    compass_box = []
    if cpool is not None:
        tip = (X(cpool.origin_idx), cpool.origin)
        a0, a1, b0, b1 = compass_bbox_data(ax, tip, COMPASS_R_PX)
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        if fit and (a0 < x0 or b0 < y0 or b1 > y1):
            cpool = None                             # doesn't fit at the session's scale: no compass
        elif a0 < x0 or b0 < y0 or b1 > y1:            # keep the whole tool on the chart
            ax.set_xlim(min(x0, a0 - 0.5), x1)
            ax.set_ylim(min(y0, b0), max(y1, b1))
            a0, a1, b0, b1 = compass_bbox_data(ax, tip, COMPASS_R_PX)
        # Keep it below the legend: raise the top of the scale until they no longer meet.
        for _ in range(3 if cpool is not None else 0):
            lx0, lx1, ly0, ly1 = _bbox_data(ax, fig, legend)
            if not (b1 > ly0 and a0 < lx1 and a1 > lx0):
                break
            if fit:                                  # a fitted session isn't stretched: drop the compass
                cpool = None
                break
            y0, y1 = ax.get_ylim()
            ax.set_ylim(y0, y1 + (b1 - ly0) * 1.15)
            a0, a1, b0, b1 = compass_bbox_data(ax, tip, COMPASS_R_PX)
        compass_box = [(a0, a1, b0, b1)] if cpool is not None else []

    # Like a real screenshot, let a time label run under the price scale and a price label be
    # clipped at the top: set the right and top edges so they land mid-label.
    disp_all = _display_times(w, settings, extra=60)
    _snap_right_edge(ax, disp_all, n_vis, keep_bar=se if 0 < se else None)
    if cpool is not None and not fit:                # the right-edge snap narrows the bars: refit the compass
        tip = (X(cpool.origin_idx), cpool.origin)
        for _ in range(4):
            a0 = compass_bbox_data(ax, tip, COMPASS_R_PX)[0]
            x0_, x1_ = ax.get_xlim()
            if a0 >= x0_:
                break
            ax.set_xlim(a0 - 0.8, x1_)
    if scale:
        cbox = None
        if cpool is not None:
            cbox = (X(cpool.origin_idx), cpool.origin)
        legend_x = _bbox_data(ax, fig, legend)[:2]
        _square_ylim(ax, ys, l, h, n_vis, scale, cbox, legend_x)
        print(f"   chart {'squared' if ax._squared else 'NOT squared (range too tall)'}: "
              f"{n_vis} bars, {scale:.2f} pts per bar")
    _snap_top_edge(ax)

    # Place the PnL labels; if that had to stretch the y-axis, place them again on the new scale.
    taken = []
    for attempt in range(4):
        before = set(ax.texts) | set(ax.lines) | set(ax.images)
        lim = ax.get_ylim()
        if cpool is not None:
            compass_box = [compass_bbox_data(ax, (X(cpool.origin_idx), cpool.origin), COMPASS_R_PX)]
        blocked = compass_box + pool_boxes + [_bbox_data(ax, fig, legend)]
        taken = _place_pnl(ax, fig, [], l, h, arrows, rng, blocked, hlines, TVF)   # no $ on the chart
        if np.allclose(ax.get_ylim(), lim) or attempt == 3:
            break
        for art in (set(ax.texts) | set(ax.lines) | set(ax.images)) - before:
            if art not in legend:
                art.remove()
    exec_labels = _draw_exec_arrows(ax, fig, arrows, rng, TVF)
    # Redraw each pool as the compass would draw it on THIS picture (its own scale), so anyone
    # re-measuring the swing on the screenshot gets the pool shown. The back end keeps its squared
    # pools for the trades; the two differ only a little (the chart is squared where it fits).
    screen_angle = {}
    for pool, r_fill, r_edge, mid_line in (pool_art if SCREEN_POOLS else []):
        if X(pool.origin_idx) < 0:
            continue                                 # swing starts off the chart: keep the back end's
        lv, ang = _screen_pool_levels(ax, (X(pool.origin_idx), pool.origin), (X(pool.extreme_idx), pool.extreme))
        lo_, hi_ = sorted((lv[2], lv[4]))
        for r in (r_fill, r_edge):
            r.set_y(lo_)
            r.set_height(hi_ - lo_)
        mid_line.set_ydata([lv[3], lv[3]])
        screen_angle[id(pool)] = ang
        print(f"   pool {pool.side} @ {to_display(df.index[pool.origin_idx], settings):%H:%M}: back end first "
              f"{pool.first:.2f} / {pool.angle:.1f} deg, screenshot first {lv[2]:.2f} / {ang:.1f} deg")
    if cpool is not None:                            # drawn last, once the axes limits are final
        ang = screen_angle.get(id(cpool), cpool.angle)
        signed = ang if cpool.side == "buy" else -ang
        draw_compass(ax, (X(cpool.origin_idx), cpool.origin), COMPASS_R_PX, signed,
                     red_tip=(X(cpool.extreme_idx), cpool.extreme), zorder=15)
    for cx_, y_, name_ in session_labels:              # session name above its high, like Trio
        lx0, lx1 = ax.get_xlim()
        if lx0 < cx_ < lx1:
            y0_, y1_ = ax.get_ylim()
            ax.text(cx_, y_ + (y1_ - y0_) * 0.012, name_, fontsize=_px(11), color="#e0e3eb", ha="center",
                    va="bottom", fontfamily=TVF, fontweight="bold", zorder=7)
    exact = [(X(i) - 3, y, txt) for i, y, txt in range_notes if s0 <= i <= s1]
    notes = auto_notes(df, rec, shown) + load_notes(day, rec, df, settings, s0, s1)
    # A note about a tap points at the far side of its execution label, not through it.
    bb = ax.get_window_extent()
    y_lo, y_hi = ax.get_ylim()
    lab_h = 46 * UI_SCALE * (y_hi - y_lo) / bb.height
    placed = []
    for i, y, txt in notes:
        if not s0 <= i <= s1:
            continue
        for ax_x, ay, below, *_ in arrows:
            if abs(ax_x - X(i)) < 0.6 and abs(ay - y) < lab_h:
                y = ay - lab_h if below else ay + lab_h
                break
        placed.append((X(i), y, txt))
    # Notes keep clear of the execution labels where they finally ended up (they step outwards
    # to avoid each other), measured now that the axes are final.
    place_notes(ax, fig, exact + placed, l, h, taken + _label_boxes(ax, fig, exec_labels), hlines)

    # Replay mode shows how long the current bar has left; any value under 3:00 looks right.
    secs = 5 + (int(day.strftime("%j")) * 37 + len(rec.name) * 11) % 170
    y_lo, y_hi = ax.get_ylim()
    if y_lo <= live_c <= y_hi:
        _price_scale(ax, fig, live_c, last_col, TVF, countdown=f"{secs // 60:02d}:{secs % 60:02d}")
    else:                                            # live price is off this part of the chart
        live_line.set_visible(False)
        _price_scale(ax, fig, live_c, last_col, TVF, countdown=None)
    _time_scale(ax, fig, disp_all, TVF)
    _gear_icon(fig, ax)
    _usd_dropdown(fig, TVF)

    # Header
    whole_rec = next((r for r in (day_recaps or []) if r.name == rec.name), rec)
    net = whole_rec.net_points                       # the whole session's result, as its tile shows
    net_col = TV["up"] if net > 0 else (TV["down"] if net < 0 else TV["text"])
    # (no yellow "LIQUIDITY DESK · SESSION REVIEW" line at the top: Thomas, 8 Dec)
    title = f"{instrument}  ·  {rec.name}"
    fig.text(0.04, 0.927, title, fontsize=17, fontweight="black", color=TV["text"], va="center")
    tz_name = to_display(whole_rec.start, settings).tzname()
    fig.text(0.04, 0.893, f"{day:%A %d %B %Y}  ·  {to_display(whole_rec.start, settings):%H:%M}–"
             f"{to_display(whole_rec.end, settings):%H:%M} {tz_name}  ·  3-minute", fontsize=8.5, color=TV["label"], va="center",
             fontweight=300)
    if not no_pnl:
        fig.text(0.96, 0.94, fmt_usd(net * POINT_VALUE), fontsize=19, fontweight="black", color=net_col, ha="right",
                 va="center")
        fig.text(0.96, 0.912, f"{_pts(net)} pts (1 {instrument})", fontsize=8, fontweight="bold", color=net_col,
                 ha="right", va="center")
        _session_calendar(fig, df, settings, rec, day_recaps or [rec], part=part, parts=parts)
    elif caption:                                    # training pictures: a line of text instead of tiles
        import textwrap
        wrapped = textwrap.wrap(caption, 110)
        if len(wrapped) > 12:                        # never cut a sentence silently
            wrapped = wrapped[:11] + [textwrap.shorten(" ".join(wrapped[11:]), 106, placeholder=" ...")]
        for i, ln in enumerate(wrapped):
            fig.text(0.04, 0.27 - i * 0.02, ln, fontsize=8, color=TV["label"], va="center")
    # Small print, bottom left under the tiles; the image is cropped just below it.
    for i, ln in enumerate(DISCLOSURE):
        fig.text(0.03, CAL_BOTTOM - 0.016 - i * 0.012, ln, fontsize=5.8, color=TV["faint"], va="center",
                 fontweight=300)
    out.parent.mkdir(parents=True, exist_ok=True)
    # The card is saved at OUT_SCALE x resolution so the header, tiles and small print are sharp,
    # while the chart keeps its 1x screenshot pixels (rendered at 1x, then scaled into place).
    import io

    from PIL import Image
    lo_buf, hi_buf = io.BytesIO(), io.BytesIO()
    if coords:                                       # where the chart sits in the saved image (compare tools)
        import json as _json
        bb = ax.get_window_extent()
        fig_h = fig.get_size_inches()[1] * fig.dpi
        k = OUT_SCALE * DPI / fig.dpi
        bars = range(s0, min(len(df), s0 + int(np.ceil(ax.get_xlim()[1])) + 2))
        out.with_suffix(".json").write_text(_json.dumps({
            "ax_px": [bb.x0 * k, (fig_h - bb.y1) * k, bb.x1 * k, (fig_h - bb.y0) * k],
            "xlim": list(ax.get_xlim()), "ylim": list(ax.get_ylim()), "s0": int(s0),
            "times": [f"{to_display(idx[i], settings):%a %H:%M}" for i in bars],
            "iso": [idx[i].isoformat() for i in bars]}), encoding="utf-8")
    fig.savefig(lo_buf, dpi=DPI, facecolor=PAGE["bg"], format="png")
    if chart_only:
        # Just the TradingView-style screenshot (setup, pools, execution arrows), at its own 1x
        # pixels like a real screenshot: no header, tiles or small print (trade alerts).
        plt.close(fig)
        lo = Image.open(lo_buf).convert("RGB")
        px, py, pw, ph = CHART_PANEL
        lo.crop((int(round(px * lo.width)), int(round((1 - py - ph) * lo.height)),
                 int(round((px + pw) * lo.width)), int(round((1 - py) * lo.height)))).save(out, optimize=True)
        return out
    # Chart artists are placed in 1x pixels, so leave them out of the 2x pass (the 1x crop covers them).
    r = fig.canvas.get_renderer()
    X0p, Y1p = _panel_px(fig)
    X1p = fig.bbox.x0 + (CHART_PANEL[0] + CHART_PANEL[2]) * fig.bbox.width
    Y0p = fig.bbox.y0 + CHART_PANEL[1] * fig.bbox.height
    ax.set_visible(False)
    for a in fig.artists + fig.texts + fig.lines + fig.patches:
        try:
            b = a.get_window_extent(r)
        except Exception:
            continue
        cx_, cy_ = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
        if X0p - 2 <= cx_ <= X1p + 2 and Y0p - 2 <= cy_ <= Y1p + 2 and a is not fig.artists[0]:
            a.set_visible(False)
    fig.savefig(hi_buf, dpi=DPI * OUT_SCALE, facecolor=PAGE["bg"], format="png")
    plt.close(fig)
    lo, hi = Image.open(lo_buf).convert("RGB"), Image.open(hi_buf).convert("RGB")
    px, py, pw, ph = CHART_PANEL
    box = (int(round(px * lo.width)), int(round((1 - py - ph) * lo.height)),
           int(round((px + pw) * lo.width)), int(round((1 - py) * lo.height)))
    chart = lo.crop(box).resize(((box[2] - box[0]) * OUT_SCALE, (box[3] - box[1]) * OUT_SCALE), Image.LANCZOS)
    hi.paste(chart, (box[0] * OUT_SCALE, box[1] * OUT_SCALE))
    bottom = CAL_BOTTOM - 0.016 - (len(DISCLOSURE) - 1) * 0.012
    keep = int(round(hi.height * (1 - bottom))) + 22 * OUT_SCALE
    hi.crop((0, 0, hi.width, min(hi.height, keep))).save(out, optimize=True)
    return out
