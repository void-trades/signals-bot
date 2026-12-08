"""How a signal played out: entry at the signal candle's close, stop and target(s) in ATR multiples.

Walks the candles after the signal: a candle reaching both the stop and a target counts as the stop (the safe
reading of a candle). Targets are hit in order; the trade ends at the last target, the stop, or max_hours.
Used by training (stored next to the labels, never shown while labelling) and by optimisation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def levels(side: str, entry: float, atr_: float, stop_atr: float, targets_atr: list[float]) -> tuple[float, list[float]]:
    d = 1 if side == "buy" else -1
    return round(entry - d * stop_atr * atr_, 2), [round(entry + d * t * atr_, 2) for t in targets_atr]


def play(df: pd.DataFrame, i: int, side: str, entry: float, stop: float, targets: list[float],
         max_hours: float = 8) -> dict:
    H, L, C = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    buy = side == "buy"
    end_t = df.index[i] + pd.Timedelta(hours=max_hours)
    hit, k, j = [], 0, i
    for j in range(i + 1, len(df)):
        if df.index[j] > end_t:
            j -= 1
            break
        if (L[j] <= stop) if buy else (H[j] >= stop):
            return {"result": "stop", "exit": stop, "exit_time": df.index[j], "targets_hit": hit,
                    "points": round((stop - entry) if buy else (entry - stop), 2)}
        while k < len(targets) and ((H[j] >= targets[k]) if buy else (L[j] <= targets[k])):
            hit.append(df.index[j])
            k += 1
        if k == len(targets):
            last = targets[-1]
            return {"result": "target", "exit": last, "exit_time": df.index[j], "targets_hit": hit,
                    "points": round((last - entry) if buy else (entry - last), 2)}
    px = float(C[j]) if j > i else entry
    return {"result": "time" if j < len(df) - 1 else "open", "exit": px, "exit_time": df.index[j],
            "targets_hit": hit, "points": round((px - entry) if buy else (entry - px), 2)}
