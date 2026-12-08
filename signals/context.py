"""What Claude knows when a signal candle closes: only candles up to and including it (no hindsight).

A Book runs the recap bot's pool book (swings -> liquidity pools, sessions, session-range projections) over a
window of candles once; context(i, side, entry) then describes the market as of candle i:
  - the session now, its open, high and low so far, the average-range projections (upside / downside levels);
  - every pool drawn before i that is still standing at i (not broken by a close through its far level, not
    expired), with its size, type and where it sits relative to the entry; protection of the session high/low,
    pools from a small pullback or drawn to a candle inside a bigger swing (as trained on the recap bot);
  - the nearest pool against the trade (an offer pool above a buy, a bid pool below a sell) and the nearest
    one behind it (support under a buy, resistance over a sell);
  - recent price as 15-minute candles.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from recap.config import instrument_config, to_display
from recap.geometry import atr
from recap.poolbook import run_pool_book, session_blocks
from recap.recap_select import block_name
from recap.swings import DEFAULTS as SW_DEFAULTS

CODE = "XAUUSD"
PROT_EXTREME_ATR = 0.25      # a pool's swing starts at the session's high/low so far (within this many ATR)
SMALL_PULLBACK = 0.35        # a dip giving back at most this share of the bigger swing is a small pullback
POOL_HOURS = 24              # a pool stands this long after it's drawn unless price breaks it


def swing_params(S: dict) -> dict:
    return {**SW_DEFAULTS, **(S.get("swings") or {}), "swing_units": "atr", "label_by_bars": True}


SIG_SWING_ATR = 4.0          # a pool from a swing this big (or bigger) counts as one of the bigger pools


def significant(pools: list) -> list:
    """The bigger pools, where price is more likely to react: protecting the session high/low, a major swing, or a
    swing of SIG_SWING_ATR+, and not from a small pullback / drawn to a candle inside a bigger swing. Near-identical
    zones (redraws of one swing) count once."""
    out, seen = [], []
    for q, f in sorted(pools, key=lambda x: -x[1]["swing_atr"]):
        if f["from_small_pullback_in_bigger_swing"] or f["drawn_to_a_candle_inside_bigger_swing"]:
            continue
        if not (f["protects"] or f["type"] == "major swing" or f["swing_atr"] >= SIG_SWING_ATR):
            continue
        lo, hi = f["zone"]
        if any(q.side == s_ and abs(lo - l2) + abs(hi - h2) < 0.5 * (hi - lo) for s_, l2, h2 in seen):
            continue
        seen.append((q.side, lo, hi))
        out.append(q)
    return out


class Book:
    def __init__(self, df: pd.DataFrame, S: dict, history_days: int = 3):
        self.df, self.S = df, S
        _, p = instrument_config(S, CODE)
        start = df.index[0] + timedelta(days=history_days)
        _, self.pools, self.info = run_pool_book(df, S, p, swing_params(S), start.to_pydatetime())
        self.A = np.asarray(atr(df, 14), dtype=float)
        self.H, self.L, self.O, self.C = (df[k].to_numpy(dtype=float) for k in ("high", "low", "open", "close"))
        self.blocks = session_blocks(self.info["sessions"])
        self.UP, self.DN = self.info.get("projection_levels") or (None, None)
        self.expiry = self.info.get("expiry") or {}

    def hm(self, i: int) -> str:
        return f"{to_display(self.df.index[i], self.S):%a %H:%M}"

    def session_at(self, i: int):
        ts = self.df.index[i]
        for a, b in self.blocks:
            if a <= ts < b:
                return block_name(a, self.info["sessions"]), int(self.df.index.searchsorted(a)), a, b
        return None, None, None, None

    def standing(self, i: int) -> list:
        """Pools drawn before candle i and still standing at its close."""
        out = []
        for q in self.pools:
            r = int(q.ready_idx)
            if r >= i:
                continue
            # Around the clock: a pool stands until a close through it, or for POOL_HOURS (the recap bot's session
            # expiry would leave almost nothing standing between sessions)
            if self.df.index[i] - self.df.index[r] > pd.Timedelta(hours=POOL_HOURS):
                continue
            lo, hi = sorted((float(q.first), float(q.far)))
            seg = self.C[r + 1:i + 1]
            if len(seg) and ((seg < lo).any() if q.side == "buy" else (seg > hi).any()):
                continue                                  # a close through its far level: broken
            out.append(q)
        return out

    def pool_facts(self, q, i: int, entry: float, s0: int | None, standing: list) -> dict:
        a_ = float(self.A[i]) or 1.0
        lo, hi = sorted((float(q.first), float(q.far)))
        r = int(q.ready_idx)
        touched = 0
        inside = False
        for k in range(r + 1, i + 1):
            t = self.L[k] <= hi if q.side == "buy" else self.H[k] >= lo
            touched += t and not inside
            inside = t
        size = abs(float(q.extreme) - float(q.origin))
        up = q.side == "buy"
        prot = None
        if s0 is not None and q.label == "protection" and int(q.origin_idx) >= s0:
            seg = slice(s0, i + 1)
            if up and q.origin <= self.L[seg].min() + PROT_EXTREME_ATR * a_:
                prot = "the session low so far"
            if not up and q.origin >= self.H[seg].max() - PROT_EXTREME_ATR * a_:
                prot = "the session high so far"
        # inside a bigger swing (both pools drawn by now, so no hindsight)
        pullback = partial = None
        for q2 in standing + [x for x in self.pools if int(x.ready_idx) < i]:
            if q2 is q or q2.side != q.side:
                continue
            big = abs(float(q2.extreme) - float(q2.origin))
            if big <= size:
                continue
            if int(q2.origin_idx) < int(q.origin_idx) < int(q2.extreme_idx):
                s_ = slice(int(q2.origin_idx), int(q.origin_idx) + 1)
                dip = (self.H[s_].max() - q.origin) if up else (q.origin - self.L[s_].min())
                if 0 <= dip / big <= SMALL_PULLBACK:
                    pullback = round(dip / big, 2)
            if int(q2.origin_idx) <= int(q.origin_idx) and int(q2.extreme_idx) > int(q.extreme_idx) and \
                    ((q2.extreme > q.extreme) if up else (q2.extreme < q.extreme)):
                s_ = slice(int(q.extreme_idx) + 1, int(q2.extreme_idx) + 1)
                bounce = (q.extreme - self.L[s_].min()) if up else (self.H[s_].max() - q.extreme)
                if 0 <= bounce / big <= SMALL_PULLBACK:
                    partial = round(bounce / big, 2)
        where = ("above the entry" if lo > entry else "below the entry" if hi < entry else "around the entry")
        dist = (lo - entry) if lo > entry else (entry - hi) if hi < entry else 0.0
        return {"side": "bid (buyers, support)" if up else "offer (sellers, resistance)",
                "type": "protection" if q.label == "protection" else ("major swing" if q.label == "major" else "swing"),
                "zone": [round(lo, 2), round(hi, 2)], "where": where, "distance_points": round(dist, 2),
                "distance_atr": round(dist / a_, 2), "swing_points": round(size, 2), "swing_atr": round(size / a_, 1),
                "drawn_at": self.hm(r + 1 if r + 1 < len(self.df) else r), "times_touched_so_far": int(touched),
                "protects": prot, "from_small_pullback_in_bigger_swing": pullback,
                "drawn_to_a_candle_inside_bigger_swing": partial}

    def context(self, i: int, side: str, entry: float) -> dict:
        a_ = float(self.A[i])
        name, s0, a, b = self.session_at(i)
        st = self.standing(i)
        pools = [(q, self.pool_facts(q, i, entry, s0, st)) for q in st]
        buy = side == "buy"
        against = [(q, f) for q, f in pools if (q.side == "sell" and f["where"] != "below the entry") if buy] if buy else \
            [(q, f) for q, f in pools if q.side == "buy" and f["where"] != "above the entry"]
        behind = [(q, f) for q, f in pools if q.side == "buy" and f["where"] != "above the entry"] if buy else \
            [(q, f) for q, f in pools if q.side == "sell" and f["where"] != "below the entry"]
        near = lambda xs: sorted(xs, key=lambda x: x[1]["distance_points"])     # noqa: E731
        sess = {}
        if s0 is not None:
            seg = slice(s0, i + 1)
            sess = {"name": name, "open": round(float(self.O[s0]), 2),
                    "high_so_far": round(float(self.H[seg].max()), 2), "low_so_far": round(float(self.L[seg].min()), 2),
                    "minutes_in": int((self.df.index[i] - a).total_seconds() // 60) + 3,
                    "points_from_open": round(float(self.C[i] - self.O[s0]), 2)}
        if self.UP is not None and not np.isnan(self.UP[i]):
            sess["upside_level"] = round(float(self.UP[i]), 2)
            sess["downside_level"] = round(float(self.DN[i]), 2)
            sess["room_to_target_level_points"] = round(float((self.UP[i] - entry) if buy else (entry - self.DN[i])), 2)
        lo_t = self.df.index[i] - pd.Timedelta(hours=6)
        w = self.df[(self.df.index > lo_t) & (self.df.index <= self.df.index[i])]
        r15 = w.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        return {
            "signal": {"side": "long" if buy else "short", "time": self.hm(i), "entry": round(entry, 2),
                       "atr_3m": round(a_, 2)},
            "session": sess,
            "nearest_pool_against": near(against)[0][1] if against else None,
            "nearest_pool_behind": near(behind)[0][1] if behind else None,
            "pools_standing": [f for _, f in near(pools)][:14],
            "recent_15m": [f"{to_display(t, self.S):%H:%M} O {o:.2f} H {h:.2f} L {l:.2f} C {c:.2f}"
                           for t, (o, h, l, c) in zip(r15.index, r15[["open", "high", "low", "close"]].to_numpy())],
            "_pools": [q for q, _ in pools],
            "_significant": significant(pools),
        }
