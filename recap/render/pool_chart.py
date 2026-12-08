"""Blind chart for rating a pool: the chart exactly as it looked when the pool was drawn."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from ..config import to_display
from .theme import setup_fonts, theme

LOOKBACK = 110
SPACE = 30


def render_pool_blind(df, pool, pid, pools, trades, info, settings, out: Path) -> Path:
    setup_fonts()
    th = theme(settings.get("theme", "dark"))
    t = pool.ready_idx
    s0 = max(0, t - LOOKBACK)
    w = df.iloc[s0:t + 1]
    n = len(w)
    o, h, l, c = (w[k].to_numpy() for k in ("open", "high", "low", "close"))
    X = lambda i: i - s0                                       # noqa: E731
    fig = plt.figure(figsize=(12.8, 7.2), dpi=140, facecolor=th["bg"])
    ax = fig.add_axes([0.03, 0.1, 0.88, 0.8], facecolor=th["panel"])
    right = n - 1 + SPACE

    # Other pools alive at this moment, faint
    for q in pools:
        if q is pool or not (q.ready_idx < t and (q.end_idx is None or q.end_idx > t)):
            continue
        col = th["up"] if q.side == "buy" else th["down"]
        lo, hi = q.zone
        x0 = max(X(q.ready_idx) + 0.5, -0.5)
        ax.add_patch(Rectangle((x0, lo), right - x0, hi - lo, facecolor=col, alpha=0.06, lw=0, zorder=1))
        ax.plot([x0, right], [q.first] * 2, color=col, lw=0.6, alpha=0.5, zorder=2)

    # The pool being rated
    col = th["up"] if pool.side == "buy" else th["down"]
    lo, hi = pool.zone
    x0 = X(t) + 0.5
    ax.add_patch(Rectangle((x0, lo), right - x0, hi - lo, facecolor=col, alpha=0.2, lw=0, zorder=2))
    for lvl, lw_, ls in ((pool.first, 1.3, "-"), (pool.mid, 0.7, (0, (3, 3))), (pool.far, 1.0, "-")):
        ax.plot([x0, right], [lvl, lvl], color=col, lw=lw_, ls=ls, zorder=3)
    if X(pool.origin_idx) >= 0:
        ax.plot([X(pool.origin_idx), X(pool.extreme_idx)], [pool.origin, pool.extreme], color=col, lw=1.6, zorder=6)
    ax.annotate(f"P{pid}", (X(pool.extreme_idx), pool.extreme), xytext=(0, 8 if pool.side == "buy" else -8),
                textcoords="offset points", ha="center", va="bottom" if pool.side == "buy" else "top",
                fontsize=9, fontweight="bold", color=col, zorder=8)

    # Trades already finished before this moment (results known), in this window
    for tr in trades:
        if tr.end_idx is None or tr.end_idx > t or tr.tap_idx < s0:
            continue
        rc = th["target"] if tr.lanes >= 1 else (th["stop"] if tr.result == "loss" else th["muted"])
        ax.scatter(X(tr.tap_idx), tr.entry, marker="^" if tr.side == "buy" else "v", s=40, color=rc, zorder=7,
                   alpha=0.5 if tr.shadow else 1)
        res = f"+{tr.lanes}" if tr.lanes else ("loss" if tr.result == "loss" else "0")
        ax.annotate(f"P{tr.pool_id} {res}", (X(tr.tap_idx), tr.entry), xytext=(0, -11 if tr.side == "buy" else 11),
                    textcoords="offset points", ha="center", va="top" if tr.side == "buy" else "bottom",
                    fontsize=6.5, color=rc, alpha=0.6 if tr.shadow else 1, zorder=8)

    xs = np.arange(n)
    cols = np.where(c >= o, th["up"], th["down"])
    ax.vlines(xs, l, h, colors=cols, linewidth=0.8, zorder=4)
    ax.bar(xs, np.maximum(np.abs(c - o), 0.25), bottom=np.minimum(o, c), width=0.62, color=cols, zorder=5)

    disp = [to_display(x, settings) for x in w.index]
    ticks = [i for i, x in enumerate(disp) if x.minute in (0, 30)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([disp[i].strftime("%H:%M") for i in ticks])
    ax.yaxis.tick_right()
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=th["muted"], labelsize=8)
    ax.grid(axis="y", color=th["grid"], lw=0.6)
    ax.set_xlim(-1, right + 1)
    pad = (h.max() - l.min()) * 0.1 + 20
    ax.set_ylim(min(l.min(), lo) - pad, max(h.max(), hi) + pad)
    ax.axvline(n - 0.5, color=th["muted"], lw=0.8, ls=(0, (2, 3)), zorder=1)
    fig.text(0.03, 0.955, f"P{pid}  ·  {pool.label} {'bid' if pool.side == 'buy' else 'offer'} pool  ·  drawn "
             f"{to_display(df.index[t], settings):%a %d %b %H:%M}  ·  what happens next is hidden",
             fontsize=12.5, color=th["text"], fontweight="bold")
    fig.text(0.03, 0.04, "Bright band = the pool being rated (top solid = first level).  Faint bands = other live pools.  "
             "Markers = earlier trades, labelled with their pool and result.  Dashed line = now.  Times UK.",
             fontsize=8.5, color=th["muted"])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=th["bg"])
    plt.close(fig)
    return out
