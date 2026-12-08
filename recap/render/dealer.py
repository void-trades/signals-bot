"""Rogue's Dealer Inventory Exposure (Thomas's Pine script, Clear Edge Algo), on the screenshots.

Same maths as the Pine version: volume vs its SMA picks the bubble size (tiny/small/normal/large
circles, a huge diamond above 3x the threshold), the bar's buy/sell split (wicks vs body, by candle
direction) picks bullish or bearish. Bubbles sit at hl2.
Thomas's settings (26 Nov): threshold multiplier 1.3, volume SMA 130; only normal, large and huge
are drawn (no tiny or small bubbles); colours are the bid and offer pool colours (green buyers, red
sellers) with the script's transparency steps; huge-diamond labels (volume, ratio to average,
delta) in opaque white. The extension zones/lines are left out for now.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

THRESHOLD = 1.3          # dp_threshold (Pine default 1.5)
SMA_PERIOD = 130         # dp_sma_period (Pine default 50)
DIAMOND_ALPHA = 0.35     # huge diamonds' fill opacity at most this
OUTLINE_REL = 0.55       # outline opacity relative to the fill
LABEL_GAP = 12           # bars between huge-diamond labels
MIN_TIER = 3             # draw normal, large and huge only (no tiny/small bubbles)
BUY_COL, SELL_COL = "#4caf50", "#ef5350"   # the bid / offer pool colours (session_chart POOL_BID/POOL_OFFER)
# TradingView plotshape sizes, in chart pixels (tiny, small, normal, large, huge)
SIZES_PX = [7, 11, 16, 23, 34]


def exposure(df: pd.DataFrame) -> pd.DataFrame:
    """Per bar: ratio to the volume SMA, delta, tier (0 none, 1..5) and alpha, as in the Pine script."""
    o, h, l, c, v = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close", "volume"))
    sma = pd.Series(v).rolling(SMA_PERIOD, min_periods=SMA_PERIOD).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(sma > 0, v / sma, np.nan)
    top = h - np.maximum(o, c)
    bottom = np.minimum(o, c) - l
    rng = h - l
    bull = (c - o) > 0
    buy_r = np.where(bull, rng, top + bottom)
    sell_r = np.where(bull, top + bottom, rng)
    tot = rng + top + bottom
    buy = np.round(np.where(tot > 0, buy_r / np.where(tot > 0, tot, 1), 0.5) * v)
    sell = np.round(np.where(tot > 0, sell_r / np.where(tot > 0, tot, 1), 0.5) * v)
    delta = buy - sell
    t = THRESHOLD
    tier = np.select([ratio >= t * 3, ratio >= t * 2, ratio >= t * 1.5, ratio >= t, ratio > 1.0],
                     [5, 4, 3, 2, 1], default=0)
    tier = np.where(np.isnan(ratio), 0, tier)
    # Colour strength (Pine transparency 80/60/40/20/0 -> opacity), by the colour thresholds
    alpha = np.select([ratio > t * 3, ratio > t * 2, ratio > t * 1.5, ratio > t], [1.0, 0.8, 0.6, 0.4], default=0.2)
    return pd.DataFrame({"ratio": ratio, "delta": delta, "tier": tier, "alpha": alpha, "vol": v,
                         "mid": (h + l) / 2}, index=df.index)


def _fmt_vol(x: float) -> str:
    return f"{x / 1000:.2f}K" if x >= 1000 else f"{x:.0f}"


def draw(ax, df: pd.DataFrame, s0: int, s1: int, X, up_col: str = BUY_COL, down_col: str = SELL_COL,
         px=lambda v: v, font=None) -> list:
    """Bubbles for bars s0..s1 (computed on the whole frame so the SMA has its history).
    Returns (x, y, text) of the huge-diamond labels, for the caller to keep clear of."""
    e = exposure(df).iloc[s0:s1 + 1]
    import matplotlib.colors as mc
    labels = []
    # Huge-diamond labels: when diamonds cluster (e.g. the New York open against a quiet overnight
    # average) only the biggest in each LABEL_GAP-bar stretch is labelled; every diamond is still drawn.
    big = e[e["tier"] == 5]
    keep: list[int] = []
    for t in big.sort_values("ratio", ascending=False).index:
        j = int(e.index.get_loc(t))
        if all(abs(j - k) > LABEL_GAP for k in keep):
            keep.append(j)
    keep_set = set(keep)
    for i, r in enumerate(e.itertuples()):
        if r.tier < MIN_TIER:
            continue
        x = X(s0 + i)
        base = up_col if r.delta > 0 else down_col
        fill_a = min(r.alpha, DIAMOND_ALPHA) if r.tier == 5 else r.alpha   # price stays visible behind diamonds
        size = px(SIZES_PX[r.tier - 1])
        # thin outline in the same colour, fainter than the fill (as on TradingView)
        ax.plot([x], [r.mid], ls="none", marker="D" if r.tier == 5 else "o", ms=size * (0.75 if r.tier == 5 else 1),
                mfc=mc.to_rgba(base, fill_a), mec=mc.to_rgba(base, fill_a * OUTLINE_REL), mew=px(1.2), zorder=6.5)
        if r.tier == 5 and i in keep_set:
            txt = f"{_fmt_vol(r.vol)}\n{r.ratio:.2f}x avg\nΔ: {'-' if r.delta < 0 else ''}{_fmt_vol(abs(r.delta))}"
            ax.text(x, r.mid, txt, ha="center", va="center", fontsize=px(9), color="#ffffff", zorder=6.6,
                    fontfamily=font, linespacing=1.1)
            labels.append((x, r.mid, txt))
    return labels


TIER_NAMES = {1: "tiny", 2: "small", 3: "normal", 4: "large", 5: "huge diamond"}


def volume_at(df: pd.DataFrame, t, after: int = 3) -> dict | None:
    """The strongest Dealer Exposure bubble from the bar that tapped the pool to `after` bars later:
    its size, how many times average volume, and whether its delta was on the trade's side
    (sellers for a short off an offer pool). None if there's no bubble there."""
    if not {"open", "high", "low", "close", "volume"} <= set(df.columns):
        return None
    e = exposure(df)
    i0, i1 = t.tap_idx, min(len(df) - 1, t.tap_idx + after)
    seg = e.iloc[i0:i1 + 1]
    seg = seg[seg["tier"] >= MIN_TIER]                 # only bubbles the chart shows
    if seg.empty:
        return None
    r = seg.loc[seg["ratio"].idxmax()]
    buy = t.side == "buy"
    return {"bubble": TIER_NAMES[int(r["tier"])], "tier": int(r["tier"]), "x_avg_volume": round(float(r["ratio"]), 1),
            "side": "buyers" if r["delta"] > 0 else "sellers",
            "with_the_trade": bool((r["delta"] > 0) == buy),
            "bars_after_entry": int(df.index.get_loc(seg["ratio"].idxmax()) - t.tap_idx)}
