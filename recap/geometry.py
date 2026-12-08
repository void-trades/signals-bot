"""Pool geometry and chart squaring.

Pool levels (the compass method)
--------------------------------
On a squared chart, draw the angle from the swing's origin (e.g. swing low) to its
extreme (swing high). Split the angle into 1/2, 1/3 and 1/4. Drop a vertical line from
the extreme; where it crosses those three angle lines are the pool's levels.

With the chart squared at `scale` points per bar:

    dx = bars(origin -> extreme) * scale          # horizontal distance, in points
    dy = |extreme - origin|
    theta = atan(dy / dx)
    level(k) = origin ± dx * tan(theta / k)       # k = 2 (first), 3 (middle), 4 (far)

Squaring
--------
Take a swing of size R. A circle of radius R centred on the swing's end touches its
right-hand side R "points" of time later, i.e. R / scale bars later. The chart is
squared when that point lines up with the next reversal.

Two ways to estimate the scale, chosen with `square_method`:

  atr     (default)  scale = square_atr_mult x median 5-minute ATR over the
                     look-back days. Fitted to Thomas's compass drawings
                     (tools/scale_fit.py): 0.15 x ATR, typical error ~13%.
  zigzag             scale = R / bars(swing -> next reversal) for each major swing
                     in the look-back window, then a median (or other statistic).
"""
from __future__ import annotations

from math import atan2, degrees, tan

import numpy as np
import pandas as pd

LEVELS = (2, 3, 4)


def pool_levels(origin: float, extreme: float, bars: int, scale: float,
                centre_bars: float = 0.0) -> tuple[dict, float]:
    """Return ({2: first, 3: middle, 4: far}, angle in degrees).
    v1.14: `centre_bars` puts the compass's centre that many bars left of the swing start, as the
    real tool sits (the blue arrow runs from the centre to the start): the angle and the levels are
    measured from the centre, level k = start + dx * tan(angle / k)."""
    dy = abs(extreme - origin)
    dx = (max(int(bars), 1) + float(centre_bars)) * float(scale)
    theta = atan2(dy, dx)
    sign = 1.0 if extreme > origin else -1.0
    return {k: origin + sign * dx * tan(theta / k) for k in LEVELS}, degrees(theta)


def atr(df: pd.DataFrame, period: int) -> np.ndarray:
    """Simple-average true range, using only bars up to and including each bar."""
    h, l, c = (df[k].to_numpy() for k in ("high", "low", "close"))
    prev_c = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    out = pd.Series(tr).rolling(period, min_periods=1).mean().to_numpy()
    return out


def zigzag(high: np.ndarray, low: np.ndarray, threshold: float) -> list[tuple[int, float, str]]:
    """Alternating swing pivots: a pivot is confirmed once price reverses by `threshold`."""
    n = len(high)
    if n < 2:
        return []
    pivots: list[tuple[int, float, str]] = []
    trend = 0
    hi_i = lo_i = 0
    for i in range(1, n):
        if trend == 0:
            if high[i] > high[hi_i]:
                hi_i = i
            if low[i] < low[lo_i]:
                lo_i = i
            if high[hi_i] - low[lo_i] >= threshold:
                if hi_i > lo_i:
                    pivots.append((lo_i, float(low[lo_i]), "L"))
                    trend = 1
                else:
                    pivots.append((hi_i, float(high[hi_i]), "H"))
                    trend = -1
        elif trend == 1:
            if high[i] > high[hi_i]:
                hi_i = i
            if high[hi_i] - low[i] >= threshold:
                pivots.append((hi_i, float(high[hi_i]), "H"))
                trend, lo_i = -1, i
        else:
            if low[i] < low[lo_i]:
                lo_i = i
            if high[i] - low[lo_i] >= threshold:
                pivots.append((lo_i, float(low[lo_i]), "L"))
                trend, hi_i = 1, i
    return pivots


def estimate_scale(df: pd.DataFrame, p: dict) -> tuple[float, int]:
    """Points per bar that squares the chart, from the bars in `df` (history only).

    Returns (scale, number of swings or bars it was based on).
    """
    if p.get("scale_override"):
        return float(p["scale_override"]), 0
    if len(df) < 20:
        raise ValueError("Not enough history to square the chart.")
    a = atr(df, int(p["atr_period"]))
    if p.get("square_method", "atr") in ("atr", "fit"):     # fit: this is its fallback
        return float(p.get("square_atr_mult", 0.15)) * float(np.median(a)), len(df)
    threshold = float(np.median(a)) * float(p["zigzag_atr_mult"])
    piv = zigzag(df["high"].to_numpy(), df["low"].to_numpy(), threshold)
    samples = []
    for k in range(1, len(piv) - 1):
        size = abs(piv[k][1] - piv[k - 1][1])
        start = piv[k][0] if p.get("square_from", "end") == "end" else piv[k - 1][0]
        bars = piv[k + 1][0] - start
        if bars > 0:
            samples.append(size / bars)
    if len(samples) < 3:
        return float(np.median(a)), len(samples)          # fallback: about one ATR per bar
    stat = p.get("square_stat", "median")
    value = {"median": np.median, "mean": np.mean,
             "p25": lambda x: np.percentile(x, 25), "p75": lambda x: np.percentile(x, 75)}[stat](samples)
    return float(value), len(samples)
