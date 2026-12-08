"""Short white chart notes with a thin white line to the price they explain.

Two sources, both drawn the same way:
  - auto_notes(): rule-based notes the recap always knows how to write
    (a reversal break, a second/third touch of a pool, a protection pool holding or failing,
    an over and under / under and over entry);
  - data/annotations/<YYYY-MM-DD>.json: notes written by Claude (or Thomas) for a day,
    e.g. [{"time": "17:33", "price": 26880, "text": "Offer pool break, bias longs"}].
    Times are chart times (UTC); "price" is optional (defaults to the candle's high/low).
Wording: buy pools are "bid pools", sell pools are "offer pools".
"""
from __future__ import annotations

from .theme import tv_font

import json

import numpy as np
import pandas as pd

from ..config import ROOT, display_tz

NOTES_DIR = ROOT / "data" / "annotations"
MAX_NOTES = 3
ORD = {2: "2nd", 3: "3rd"}


def auto_notes(df, rec, shown) -> list[tuple[int, float, str]]:
    H, L, C = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    out: list[tuple[int, int, float, str]] = []          # (priority, idx, price, text)
    for t, kind in shown:
        buy = t.side == "buy"
        # training (tools/relevance_loop.py) marks what the pool is by where it sits (is_protection);
        # otherwise the script's own label
        protection = getattr(t.pool, "is_protection", getattr(t.pool, "label", None) == "protection")
        if getattr(t, "kind", "tap") == "ou":
            # v1.5: the pool broke, then price closed back on its side: point at that close (the entry)
            out.append((0, t.tap_idx, float(C[t.tap_idx]), "Under and over" if buy else "Over and under"))
            continue
        if kind == "reversal":
            text = ("Failed protection, bias " + ("shorts" if buy else "longs")) if protection else \
                ("Bid pool break, bias shorts" if buy else "Offer pool break, bias longs")
            out.append((0, t.end_idx, float(C[t.end_idx]), text))
        elif protection and t.tap_number == 1 and (t.lanes >= 1 or t.points < 0):
            # A low/high is only protected if its protection pool holds: the note points at the
            # pool where it was tapped, never at the swing low/high itself (v1.2.1).
            lo, hi = t.pool.zone
            held = t.lanes >= 1
            text = ("Low protected" if buy else "High protected") if held else "Failed protection"
            out.append((1, t.tap_idx, float(hi if buy else lo) if held else float((lo + hi) / 2), text))
        elif t.tap_number >= 2:
            out.append((2, t.tap_idx, float(L[t.tap_idx] if buy else H[t.tap_idx]),
                        f"{ORD.get(t.tap_number, str(t.tap_number) + 'th')} touch"))
    out.sort(key=lambda x: (x[0], x[1]))
    return [(i, p, txt) for _, i, p, txt in out[:MAX_NOTES]]


def load_notes(day, rec, df, settings, s0, s1) -> list[tuple[int, float, str]]:
    path = NOTES_DIR / f"{day}.json"
    if not path.exists():
        return []
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    out = []
    tz = display_tz(settings)
    for it in items:
        ts = pd.Timestamp(f"{day} {it['time']}", tz=tz)
        i = int(df.index.searchsorted(ts.tz_convert(df.index.tz)))
        if not (s0 <= i <= s1) or i >= len(df):
            continue
        price = it.get("price")
        if price is None:
            price = float(df["high"].iloc[i])
        out.append((i, float(price), str(it["text"])[:40]))
    return out


def place_notes(ax, fig, notes, lows, highs, taken, hlines=()) -> None:
    """Put each note in clear space near its point, with a thin white line to it."""
    if not notes:
        return
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    taken = list(taken)
    for x, y, text in notes:
        t = ax.text(0, 0, text, fontsize=8, color="white", zorder=14, ha="left", va="center", fontfamily=tv_font())
        bb = t.get_window_extent(renderer)
        # 14 px of clear space on each side of the text, so its leader line starts away from it
        (a0, b0), (a1, b1) = inv.transform([(0, 0), (bb.width + 28, bb.height + 6)])
        tw, th = abs(a1 - a0), abs(b1 - b0)
        span = y_hi - y_lo

        def clear(cx, cy):
            if cx < x_lo or cx + tw > x_hi or cy - th / 2 < y_lo or cy + th / 2 > y_hi:
                return False
            a_, b_ = int(max(0, np.floor(cx - 1))), int(min(len(lows) - 1, np.ceil(cx + tw + 1)))
            for i in range(a_, b_ + 1):
                if i + 0.5 > cx and i - 0.5 < cx + tw and lows[i] <= cy + th * 0.8 and highs[i] >= cy - th * 0.8:
                    return False
            if any(p0 < cx + tw + 0.5 and p1 > cx - 0.5 and abs(yl - cy) < th * 0.9 for (p0, p1, yl) in hlines):
                return False                         # text never touches a lane or entry line
            return not any(p0 < cx + tw and p1 > cx and q0 < cy + th / 2 and q1 > cy - th / 2
                           for (p0, p1, q0, q1) in taken)

        def line_clear(cx, cy, side):
            """The leader line must not cut through candles (except right at the point it marks)."""
            lx = cx if side > 0 else cx + tw
            for f in np.linspace(0.0, 0.8, 18):
                px, py = lx + (x - lx) * f, cy + (y - cy) * f
                i = int(round(px))
                if 0 <= i < len(lows) and abs(px - i) < 0.45 and lows[i] <= py <= highs[i]:
                    return False
                if any(p0 <= px <= p1 and q0 <= py <= q1 for (p0, p1, q0, q1) in taken):
                    return False                     # the line mustn't run through other labels
            return True

        best = None
        # Close to its point or not at all: a note with a long line across the chart reads worse
        # than no note (it's dropped when there's no room nearby).
        for r in (4, 7, 10, 14):
            for dy in (0.10, -0.10, 0.18, -0.18, 0.05, -0.05):
                for side in (1, -1):
                    cx = x + side * r if side > 0 else x - r - tw
                    cy = y + dy * span
                    if clear(cx, cy) and line_clear(cx, cy, side):
                        best = (cx, cy, side)
                        break
                if best:
                    break
            if best:
                break
        if best is None:
            t.remove()
            continue
        cx, cy, side = best
        t.set_position((cx + tw / 2, cy))
        t.set_ha("center")
        lx = cx if side > 0 else cx + tw
        ax.plot([lx, x], [cy, y], color="white", lw=0.6, alpha=0.9, zorder=14, solid_capstyle="round")
        taken.append((cx, cx + tw, cy - th / 2, cy + th / 2))
