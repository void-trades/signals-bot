"""Per-setup chart: session pool, protection pool, target pool and the trade.

`blind=True` draws the chart as it looked when the order was placed: no bars after
the signal and no outcome. Used for labelling and for the replay experiments.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory

from ..config import session_instances, to_display
from ..strategy import Pool, Trade
from .theme import OUTCOME_LABEL, fmt_price, fmt_r, fmt_usd, setup_fonts, theme

W, H, DPI = 12.8, 7.2, 150          # 1920 x 1080 px
CHART_RECT = [0.035, 0.215, 0.865, 0.6]
MAX_BARS = 150
PAD_BEFORE = 12
PAD_AFTER = 15
BLIND_SPACE = 28                    # empty bars to the right of a blind chart


def _window(trade: Trade, n: int, blind: bool) -> tuple[int, int]:
    end = trade.signal_idx if blind else min(n - 1, trade.exit_idx + PAD_AFTER)
    start = min(trade.target_pool.origin_idx, trade.protection_pool.origin_idx) - PAD_BEFORE
    sp = trade.session_pool
    if end - sp.origin_idx <= MAX_BARS - PAD_BEFORE:
        start = min(start, sp.origin_idx - 4)
    start = max(0, start)
    if end - start + 1 > MAX_BARS:
        start = max(0, end - MAX_BARS + 1)
    return start, end


def render_setup(df5: pd.DataFrame, trade: Trade, inst: dict, settings: dict, day_label: str,
                 index: int, total: int, out_path: Path, blind: bool = False) -> Path:
    setup_fonts()
    th = theme(settings.get("theme", "dark"))
    brand = settings["brand"]
    dec = int(inst.get("price_decimals", 2))
    tick = float(inst["tick_size"])

    s, e = _window(trade, len(df5), blind)
    win = df5.iloc[s:e + 1]
    n_win = len(win)
    x_max = n_win - 1 + (BLIND_SPACE if blind else 0)
    o, h, l, c = (win[k].to_numpy() for k in ("open", "high", "low", "close"))

    def X(i: int) -> float:
        return i - s

    right_x = x_max + 0.5
    trade_end_x = right_x if blind else X(trade.exit_idx) + 0.5

    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=th["bg"])
    ax = fig.add_axes(CHART_RECT, facecolor=th["panel"])
    fig.text(0.47, 0.52, brand["name"].upper(), ha="center", va="center", fontsize=54,
             fontweight="bold", color=th["text"], alpha=0.025, zorder=0)

    # Session bands
    trans_top = blended_transform_factory(ax.transData, ax.transAxes)
    tf = win.index[1] - win.index[0] if n_win > 1 else timedelta(minutes=5)
    last_label_x, row = -99.0, 0
    for name, ss, se in session_instances(settings, win.index[0].to_pydatetime(), (win.index[-1] + tf).to_pydatetime()):
        mask = (win.index >= ss) & (win.index < se)
        if mask.sum() >= 2:
            xs = np.flatnonzero(mask)
            ax.axvspan(xs[0] - 0.5, xs[-1] + 0.5, color=th["session"], alpha=0.022, lw=0, zorder=0)
            row = row + 1 if xs[0] - last_label_x < 14 else 0     # stack labels that would collide
            last_label_x = xs[0]
            ax.text(xs[0] + 0.4, 0.985 - 0.035 * row, name.upper(), transform=trans_top, fontsize=7,
                    color=th["faint"], va="top", ha="left", fontweight="semibold", clip_on=True)

    def pool_colour(pool: Pool) -> str:
        return th["up"] if pool.side == "buy" else th["down"]

    def draw_pool(pool: Pool, x0: float, x1: float, alpha: float, label: str, strong: bool) -> None:
        lo, hi = pool.zone
        col = pool_colour(pool)
        x0 = max(x0, -0.5)
        if x1 <= x0:
            return
        ax.add_patch(Rectangle((x0, lo), x1 - x0, hi - lo, facecolor=col, alpha=alpha, lw=0, zorder=1))
        ax.plot([x0, x1], [pool.first] * 2, color=col, lw=1.1 if strong else 0.8, alpha=0.95, zorder=2)
        ax.plot([x0, x1], [pool.mid] * 2, color=col, lw=0.6, alpha=0.6, ls=(0, (3, 3)), zorder=2)
        ax.plot([x0, x1], [pool.far] * 2, color=col, lw=0.8, alpha=0.75, zorder=2)
        inside_top = pool.side == "buy"
        y = hi if inside_top else lo
        ax.annotate(label, (x0, y), xytext=(4, 3 if inside_top else -3), textcoords="offset points",
                    fontsize=7, color=col, fontweight="semibold",
                    va="bottom" if inside_top else "top", zorder=7, clip_on=True)

    def draw_swing(pool: Pool, style, alpha: float) -> None:
        if X(pool.origin_idx) < 0:
            return
        ax.plot([X(pool.origin_idx), X(pool.extreme_idx)], [pool.origin, pool.extreme],
                color=th["muted"], lw=0.9, ls=style, alpha=alpha, zorder=3)

    sp, pp, tp = trade.session_pool, trade.protection_pool, trade.target_pool
    draw_pool(sp, X(sp.ready_idx) + 0.5, trade_end_x, 0.07,
              f"{sp.label.upper()} SESSION POOL  ·  {sp.angle:.0f}°", False)
    draw_pool(tp, X(tp.extreme_idx) + 0.5, trade_end_x, 0.10, "TARGET POOL", False)
    draw_pool(pp, X(pp.extreme_idx) + 0.5, trade_end_x, 0.17, f"PROTECTION  ·  {pp.angle:.0f}°", True)
    draw_swing(sp, (0, (2, 3)), 0.6)
    draw_swing(tp, (0, (2, 3)), 0.8)
    draw_swing(pp, "-", 0.9)

    # Trade lines
    ex0 = X(trade.entry_idx) - 0.5 if not blind else X(trade.signal_idx) + 0.5
    if not blind:
        ax.axvspan(ex0, trade_end_x, color=th["session"], alpha=0.03, lw=0, zorder=0)
    ax.plot([ex0, trade_end_x], [trade.entry] * 2, color=th["entry"], lw=1.0, alpha=0.9, zorder=3)
    ax.plot([ex0, trade_end_x], [trade.stop] * 2, color=th["stop"], lw=1.0, ls=(0, (3, 2)), zorder=3)
    ax.plot([ex0, trade_end_x], [trade.target] * 2, color=th["target"], lw=1.0, ls=(0, (3, 2)), zorder=3)

    # Candles
    up = c >= o
    body_lo = np.minimum(o, c)
    body_h = np.maximum(np.abs(c - o), tick * 0.5)
    colors = np.where(up, th["up"], th["down"])
    xs = np.arange(n_win)
    ax.vlines(xs, l, h, colors=colors, linewidth=0.8, zorder=4)
    ax.bar(xs, body_h, bottom=body_lo, width=0.62, color=colors, linewidth=0, zorder=5)

    # Tap marker (ring on the candle that first reached the session pool)
    if X(trade.tap_idx) >= 0 and trade.tap_idx <= e:
        ty = l[X(trade.tap_idx)] if sp.side == "buy" else h[X(trade.tap_idx)]
        ax.scatter(X(trade.tap_idx), ty, s=150, facecolor="none", edgecolor=th["accent"], lw=1.3, zorder=8)

    if not blind:
        ax.scatter(X(trade.entry_idx), trade.entry, marker="^" if trade.direction == "long" else "v",
                   s=55, color=th["entry"], edgecolor=th["panel"], linewidth=0.8, zorder=9)
        exit_col = th["target"] if trade.r > 0 else (th["stop"] if trade.r < 0 else th["muted"])
        ax.scatter(X(trade.exit_idx), trade.exit_price, marker="o", s=60, color=exit_col,
                   edgecolor=th["panel"], linewidth=1.2, zorder=9)

    # Axes
    lo = min(l.min(), trade.stop, trade.target)
    hi = max(h.max(), trade.stop, trade.target)
    pad = (hi - lo) * 0.08
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(-1, x_max + 1)
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(th["rule"])
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", colors=th["muted"], labelsize=8, length=0, pad=6)
    ax.tick_params(axis="x", colors=th["muted"], labelsize=8, length=3, color=th["rule"])
    ax.grid(axis="y", color=th["grid"], lw=0.7)
    ax.set_axisbelow(True)
    y_lo, y_hi = ax.get_ylim()
    yt = [v for v in ax.get_yticks() if y_lo <= v <= y_hi]
    axis_dec = 0 if all(float(v).is_integer() for v in yt) else dec
    tag_fracs = [(p - y_lo) / (y_hi - y_lo) for p in (trade.entry, trade.stop, trade.target)]
    ax.set_yticks(yt)
    ax.set_yticklabels(["" if any(abs((v - y_lo) / (y_hi - y_lo) - f) < 0.045 for f in tag_fracs)
                        else fmt_price(v, axis_dec) for v in yt])
    ax.set_ylim(y_lo, y_hi)
    disp = [to_display(ts, settings) for ts in win.index]
    step = 6 if n_win <= 72 else 12                       # every 30 or 60 minutes on 5m bars
    ticks = [i for i, ts in enumerate(disp) if (ts.hour * 60 + ts.minute) % (step * 5) == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([disp[i].strftime("%H:%M") for i in ticks])

    _price_tags(ax, th, trade, dec)
    _header(fig, th, brand, inst, trade, day_label, blind)
    _footer(fig, th, brand, inst, trade, dec, index, total, blind, settings)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor=th["bg"])
    plt.close(fig)
    return out_path


def _price_tags(ax, th, trade: Trade, dec: int) -> None:
    tags = [("TP", trade.target, th["target"]), ("ENTRY", trade.entry, th["entry"]),
            ("SL", trade.stop, th["stop"])]
    y0, y1 = ax.get_ylim()
    frac = sorted(((p - y0) / (y1 - y0), name, p, col) for name, p, col in tags)
    placed = []
    for f, name, p, col in frac:
        if placed and f - placed[-1][0] < 0.055:
            f = placed[-1][0] + 0.055
        placed.append((f, name, p, col))
    trans = blended_transform_factory(ax.transAxes, ax.transAxes)
    for f, name, p, col in placed:
        ax.text(1.008, f, f" {name}  {fmt_price(p, dec)} ", transform=trans, fontsize=7.8,
                fontweight="semibold", color=th["tag_text"], va="center", ha="left", zorder=10,
                bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.15", fc=col, ec="none"), clip_on=False)


def _header(fig, th, brand, inst, trade: Trade, day_label: str, blind: bool) -> None:
    kicker = "SETUP REVIEW · OUTCOME HIDDEN" if blind else "END-OF-DAY RECAP"
    fig.text(0.035, 0.945, f"{brand['name'].upper()}  ·  {kicker}", fontsize=8.5,
             color=th["accent"], fontweight="semibold", va="center")
    code = fig.text(0.035, 0.895, inst["code"], fontsize=22, fontweight="bold", color=th["text"], va="center")
    bbox = code.get_window_extent(renderer=fig.canvas.get_renderer())
    name_x = fig.transFigure.inverted().transform((bbox.x1, 0))[0] + 0.01
    fig.text(name_x, 0.893, inst["name"], fontsize=12, color=th["muted"], va="center")
    side = "Long" if trade.direction == "long" else "Short"
    fig.text(0.035, 0.857, f"{side}  ·  {trade.session_pool.label} pool protection  ·  "
                           f"{trade.session} session", fontsize=9.5, color=th["muted"], va="center")

    fig.text(0.965, 0.945, day_label, fontsize=9, color=th["muted"], ha="right", va="center")
    if blind:
        fig.text(0.965, 0.885, f"{trade.features.get('planned_r', 0):.1f}R planned", fontsize=18,
                 fontweight="bold", color=th["text"], ha="right", va="center")
        fig.text(0.965, 0.847, "Take or skip?", fontsize=9, color=th["muted"], ha="right", va="center")
        return
    col = th["target"] if trade.r > 0 else (th["stop"] if trade.r < 0 else th["muted"])
    fig.text(0.965, 0.885, fmt_r(trade.r), fontsize=20, fontweight="bold", color=col, ha="right", va="center")
    fig.text(0.965, 0.847, OUTCOME_LABEL.get(trade.exit_reason, trade.exit_reason),
             fontsize=9, color=th["muted"], ha="right", va="center")


def _footer(fig, th, brand, inst, trade: Trade, dec: int, index: int, total: int,
            blind: bool, settings: dict) -> None:
    tick = float(inst["tick_size"])
    f = trade.features
    entry_time = to_display(trade.times.get("entry", trade.times.get("signal")), settings)
    if blind:
        cols = [
            ("ENTRY (LIMIT)", fmt_price(trade.entry, dec), "first protection level"),
            ("STOP", fmt_price(trade.stop, dec), f"{trade.risk:,.{dec}f} pts risk"),
            ("TARGET", fmt_price(trade.target, dec), "target pool first level"),
            ("SESSION POOL", trade.session_pool.label, f"level {f.get('session_pool_level_reached', '–')} reached"),
            ("PROTECTION", f"attempt {f.get('attempt', 1)}",
             f"reversal {f.get('reversal_vs_session_pool', 0):.1f}× session pool"),
            ("CANDIDATE", f"{index} of {total}", trade.id),
        ]
    else:
        dur = trade.times["exit"] - trade.times["entry"]
        mins = int(dur.total_seconds() // 60)
        duration = f"{mins // 60}h {mins % 60:02d}m" if mins >= 60 else f"{mins}m"
        result = f"{trade.pnl_ticks * tick:+,.{dec}f} pts"
        if trade.pnl_usd is not None:
            result += f"  ({fmt_usd(trade.pnl_usd)}/ct)"
        cols = [
            ("ENTRY", fmt_price(trade.entry, dec), entry_time.strftime("%H:%M")),
            ("STOP", fmt_price(trade.stop, dec), f"{trade.risk:,.{dec}f} pts risk"),
            ("TARGET", fmt_price(trade.target, dec), f"{abs(trade.target - trade.entry) / trade.risk:.1f}R"),
            ("EXIT", fmt_price(trade.exit_price, dec), to_display(trade.times["exit"], settings).strftime("%H:%M")),
            ("RESULT", result, fmt_r(trade.r)),
            ("DURATION", duration, f"Setup {index} of {total}"),
        ]
    fig.add_artist(plt.Line2D([0.035, 0.965], [0.165, 0.165], color=th["rule"], lw=0.8))
    for i, (label, value, sub) in enumerate(cols):
        x = 0.035 + i * 0.155
        fig.text(x, 0.138, label, fontsize=7.5, color=th["faint"], fontweight="semibold", va="center")
        fig.text(x, 0.107, value, fontsize=11.5, color=th["text"], fontweight="semibold", va="center")
        fig.text(x, 0.078, sub, fontsize=8, color=th["muted"], va="center")
    fig.add_artist(plt.Line2D([0.035, 0.965], [0.052, 0.052], color=th["rule"], lw=0.8))
    tz_name = to_display(trade.times.get("entry", trade.times.get("signal")), settings).tzname()
    fig.text(0.035, 0.028, f"Times in {tz_name}.  " + brand["disclaimer"], fontsize=6.8, color=th["faint"], va="center")
    fig.text(0.965, 0.028, f"{brand['model_name']} {brand.get('model_version', '')}".strip(),
             fontsize=6.8, color=th["faint"], va="center", ha="right")
