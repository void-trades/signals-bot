"""Signal detection as a spec: the menu the optimisation loop (and Claude, inside it) can choose from.

A spec is a dict. Every key is optional; a missing key takes DEFAULT (the Pine script as it stands, with the slope in
points). MENU lists every key, what it does and the values it may take; `clean()` clamps a spec to the menu so a
proposal can never run something that doesn't exist. New detection ideas are added here as new keys (with their
default being "off"), so older specs keep meaning the same thing.

Entry is always the signal candle's close. Nothing here looks ahead: every input is known at that close.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from signals.clear_edge import atr as rma_atr, ema, htf_ema

MENU = {
    "trigger": {"values": ["pullback", "reclaim", "cross", "breakout"],
                "help": "pullback: the script's own (close beyond the EMA, low under the previous low for buys, bullish "
                        "candle); reclaim: the candle traded through the EMA and closed back beyond it in the signal's "
                        "direction; cross: close crosses the EMA; breakout: close beyond the EMA and above the highest "
                        "high of the previous `break_bars` candles (below the lowest low for sells)"},
    "ema_period": {"range": [5, 89], "int": True, "help": "the trigger EMA"},
    "break_bars": {"range": [2, 20], "int": True, "help": "breakout trigger only: candles to break"},
    "slope_len": {"range": [8, 89], "int": True, "help": "the EMA whose slope is measured"},
    "slope_bars": {"range": [1, 20], "int": True, "help": "slope measured over this many candles"},
    "slope_atr": {"range": [0.0, 0.5], "off": True,
                  "help": "minimum slope per candle as a multiple of ATR(14), in the signal's direction (null: off)"},
    "slope_pts": {"range": [0.0, 2.0], "off": True,
                  "help": "minimum slope per candle in points, as the Pine script (null: off; ignored if slope_atr set)"},
    "regime_len": {"range": [20, 400], "int": True, "off": True,
                   "help": "close above EMA(regime_len) for buys, below for sells (null: off)"},
    "htf_minutes": {"values": [None, 15, 30, 60, 240], "help": "higher-timeframe lock: close beyond EMA(htf_len) of this "
                                                              "timeframe (null: off)"},
    "htf_len": {"range": [10, 200], "int": True, "help": "higher-timeframe EMA length"},
    "max_ext_atr": {"range": [0.2, 5.0], "off": True,
                    "help": "skip when the close is more than this x ATR away from the trigger EMA (chasing) (null: off)"},
    "min_body": {"range": [0.0, 0.9], "help": "candle body / candle range at least this (0: off)"},
    "vol_min": {"range": [0.0, 3.0], "help": "ATR(14) / its average over the last day (480 candles) at least this (0: off)"},
    "vol_max": {"range": [0.5, 10.0], "off": True, "help": "... and at most this (null: off)"},
    "sessions": {"subset": ["Asia", "London", "New York", "Other"],
                 "help": "signals only in these sessions (ET: Asia 19:00-00:00, London 01:00-06:30, New York "
                         "08:30-15:00; Other: the gaps between)"},
    "cooldown": {"range": [0, 60], "int": True,
                 "help": "after a signal, no further signal the same way for this many candles"},
}

DEFAULT = {"trigger": "pullback", "ema_period": 21, "break_bars": 5, "slope_len": 21, "slope_bars": 3,
           "slope_atr": None, "slope_pts": 0.3, "regime_len": 89, "htf_minutes": None, "htf_len": 89,
           "max_ext_atr": None, "min_body": 0.0, "vol_min": 0.0, "vol_max": None,
           "sessions": ["Asia", "London", "New York", "Other"], "cooldown": 0}


def clean(spec: dict) -> dict:
    """The spec with defaults filled in and every value forced inside the menu. Unknown keys are dropped."""
    out = dict(DEFAULT)
    for k, v in (spec or {}).items():
        m = MENU.get(k)
        if m is None:
            continue
        if "values" in m:
            out[k] = v if v in m["values"] else DEFAULT[k]
        elif "subset" in m:
            vals = [s for s in (v or []) if s in m["subset"]]
            out[k] = vals or DEFAULT[k]
        else:
            if v is None:
                out[k] = None if m.get("off") else DEFAULT[k]
                continue
            try:
                x = float(v)
            except (TypeError, ValueError):
                continue
            x = min(max(x, m["range"][0]), m["range"][1])
            out[k] = int(round(x)) if m.get("int") else round(x, 4)
    if out["slope_atr"] is not None:
        out["slope_pts"] = None
    return out


def key(spec: dict) -> str:
    return json.dumps(clean(spec), sort_keys=True)


def session_of(idx: pd.DatetimeIndex) -> np.ndarray:
    m = idx.tz_convert("America/New_York")
    hm = np.asarray(m.hour * 60 + m.minute)
    return np.select([hm >= 19 * 60, (hm >= 60) & (hm < 6 * 60 + 30), (hm >= 8 * 60 + 30) & (hm < 15 * 60)],
                     ["Asia", "London", "New York"], "Other")


class Detector:
    """Caches EMAs, ATR and higher-timeframe EMAs for one price frame; `alerts(spec)` → (buy, sell) bool arrays."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.o, self.h, self.l, self.c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
        self.atr = rma_atr(self.h, self.l, self.c, 14)
        self.vol = self.atr / pd.Series(self.atr).rolling(480, min_periods=100).mean().to_numpy()
        rng = self.h - self.l
        self.body = np.where(rng > 0, np.abs(self.c - self.o) / np.where(rng > 0, rng, 1), 0)
        self.sess = session_of(df.index)
        self.ph = np.concatenate([[np.nan], self.h[:-1]])
        self.pl = np.concatenate([[np.nan], self.l[:-1]])
        self._e, self._htf, self._brk = {}, {}, {}

    def E(self, n: int) -> np.ndarray:
        if n not in self._e:
            self._e[n] = ema(self.c, n)
        return self._e[n]

    def alerts(self, spec: dict) -> tuple[np.ndarray, np.ndarray]:
        s = clean(spec)
        c, o, h, l = self.c, self.o, self.h, self.l
        e = self.E(s["ema_period"])
        pe = np.concatenate([[np.nan], e[:-1]])
        pc = np.concatenate([[np.nan], c[:-1]])
        t = s["trigger"]
        if t == "pullback":
            buy, sell = (c > e) & (l < self.pl) & (c > o), (c < e) & (h > self.ph) & (c < o)
        elif t == "reclaim":
            buy, sell = (l <= e) & (c > e) & (c > o), (h >= e) & (c < e) & (c < o)
        elif t == "cross":
            buy, sell = (c > e) & (pc <= pe), (c < e) & (pc >= pe)
        else:
            n = s["break_bars"]
            if n not in self._brk:
                self._brk[n] = (pd.Series(h).shift(1).rolling(n).max().to_numpy(),
                                pd.Series(l).shift(1).rolling(n).min().to_numpy())
            hh, ll = self._brk[n]
            buy, sell = (c > e) & (c > hh), (c < e) & (c < ll)
        se = self.E(s["slope_len"])
        k = s["slope_bars"]
        rate = (se - np.concatenate([[np.nan] * k, se[:-k]])) / k
        if s["slope_atr"] is not None:
            thr = s["slope_atr"] * self.atr
            buy, sell = buy & (rate > thr), sell & (rate < -thr)
        elif s["slope_pts"] is not None:
            buy, sell = buy & (rate > s["slope_pts"]), sell & (rate < -s["slope_pts"])
        if s["regime_len"]:
            r = self.E(s["regime_len"])
            buy, sell = buy & (c > r), sell & (c < r)
        if s["htf_minutes"]:
            kk = (s["htf_minutes"], s["htf_len"])
            if kk not in self._htf:
                self._htf[kk] = htf_ema(self.df, *kk)
            buy, sell = buy & (c > self._htf[kk]), sell & (c < self._htf[kk])
        if s["max_ext_atr"] is not None:
            near = np.abs(c - e) <= s["max_ext_atr"] * self.atr
            buy, sell = buy & near, sell & near
        if s["min_body"] > 0:
            buy, sell = buy & (self.body >= s["min_body"]), sell & (self.body >= s["min_body"])
        if s["vol_min"] > 0:
            ok = self.vol >= s["vol_min"]
            buy, sell = buy & ok, sell & ok
        if s["vol_max"] is not None:
            ok = self.vol <= s["vol_max"]
            buy, sell = buy & ok, sell & ok
        if len(s["sessions"]) < 4:
            ok = np.isin(self.sess, s["sessions"])
            buy, sell = buy & ok, sell & ok
        prev = lambda x: np.concatenate([[False], x[:-1]])  # noqa: E731
        buy, sell = buy & ~prev(buy), sell & ~prev(sell)       # back-to-back signal candles fire once (the alert)
        if s["cooldown"]:
            buy, sell = _cool(buy, s["cooldown"]), _cool(sell, s["cooldown"])
        return np.nan_to_num(buy).astype(bool), np.nan_to_num(sell).astype(bool)


def _cool(x: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros_like(x)
    last = -10 ** 9
    for i in np.flatnonzero(x):
        if i - last > n:
            out[i] = True
            last = i
    return out
