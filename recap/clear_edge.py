"""Clear Edge Signals (the FOMOMOMO part of Clear Edge Algo), from Thomas's Pine script, defaults.

  signal:  BUY  when close > EMA21, low < previous low, close > open   (a pullback bought back)
           SELL when close < EMA21, high > previous high, close < open
  filters: on by default in the script: 1) regime: close above EMA89 for buys / below for sells;
           2) slope: EMA21 now vs 3 bars ago, per bar, > 0 for buys / < 0 for sells.
           (HTF lock and session filter are off by default.)
  cloud:   8/21 EMA cloud; direction latch: bull while close is above both EMAs, bear below both,
           held inside. Proximity heatmap: distance from close to the nearest edge, over 2 x ATR14;
           exponential ramp base 2; full glow 15% transparency; 15% minimum glow; 10 bands fading
           from the 8 EMA to the 21 EMA.

Also: did each signal work? (a pullback entry that ran) and a day's summary for the notes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def _atr(h, l, c, n=14) -> np.ndarray:
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()      # Pine's RMA


def compute(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    ema8, ema21, ema89 = _ema(c, 8), _ema(c, 21), _ema(c, 89)
    ph = np.concatenate([[np.nan], h[:-1]])
    pl = np.concatenate([[np.nan], l[:-1]])
    bull = (c > ema21) & (l < pl) & (c > o)
    bear = (c < ema21) & (h > ph) & (c < o)
    slope_ema = _ema(c, 21)
    rate = (slope_ema - np.concatenate([[np.nan] * 3, slope_ema[:-3]])) / 3
    buy = bull & (c > ema89) & (rate > 0)
    sell = bear & (c < ema89) & (rate < 0)
    # cloud latch
    latch = np.full(len(c), np.nan)
    state = np.nan
    for i in range(len(c)):
        if c[i] > max(ema8[i], ema21[i]):
            state = 1.0
        elif c[i] < min(ema8[i], ema21[i]):
            state = 0.0
        latch[i] = state
    top, bot = np.maximum(ema8, ema21), np.minimum(ema8, ema21)
    dist = np.where(c > top, c - top, np.where(c < bot, bot - c, 0.0))
    span = _atr(h, l, c, 14) * 2.0
    prox = np.where(span > 0, 1.0 - np.minimum(1.0, dist / np.where(span > 0, span, 1)), np.nan)
    glow = 0.15 + 0.85 * (2.0 ** prox - 1.0)
    return pd.DataFrame({"ema8": ema8, "ema21": ema21, "buy": buy, "sell": sell, "bull": latch,
                         "glow": glow, "atr": span / 2}, index=df.index)


def outcomes(df: pd.DataFrame, ce: pd.DataFrame, horizon: int = 20, target_atr: float = 1.0,
             stop_atr: float | None = 1.0) -> pd.DataFrame:
    """Each signal: entry at its close; it 'worked' if price ran target_atr x ATR in its direction
    within `horizon` bars before going stop_atr x ATR against it (None: the signal candle's low/high)."""
    h, l, c = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    rows = []
    for i in np.flatnonzero(ce["buy"].to_numpy() | ce["sell"].to_numpy()):
        buy = bool(ce["buy"].iloc[i])
        entry = c[i]
        a_ = ce["atr"].iloc[i]
        stop = (l[i] if buy else h[i]) if stop_atr is None else entry - stop_atr * a_ * (1 if buy else -1)
        tgt = entry + target_atr * ce["atr"].iloc[i] * (1 if buy else -1)
        res, j_end = "open", min(len(c) - 1, i + horizon)
        for j in range(i + 1, j_end + 1):
            if (l[j] <= stop) if buy else (h[j] >= stop):
                res = "failed"
                break
            if (h[j] >= tgt) if buy else (l[j] <= tgt):
                res = "worked"
                break
        else:
            res = "worked" if ((c[j_end] - entry) * (1 if buy else -1)) > 0 else "failed"
        rows.append({"time": df.index[i], "side": "buy" if buy else "sell", "result": res, "i": i})
    return pd.DataFrame(rows)


def day_summary(oc: pd.DataFrame) -> dict:
    n = len(oc)
    if not n:
        return {"signals": 0}
    w = int((oc["result"] == "worked").sum())
    side = oc["side"].value_counts()
    main = side.idxmax()
    return {"signals": n, "worked": w, "rate": round(w / n, 3), "main_side": main,
            "main_share": round(side.max() / n, 3),
            "main_worked": int(((oc["side"] == main) & (oc["result"] == "worked")).sum())}
