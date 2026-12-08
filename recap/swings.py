"""Swing detection for pool drawing.

A swing is a leg between two structural turning points: price has to reverse by at least
`minor_points` (default 70, two swimlanes on NQ) before a high or low counts as a turn.
That reproduced every swing Thomas drew on his 11-12 Nov calibration chart, including legs
that chop on the way (e.g. 01:10 -> 02:20) while ignoring the noise inside them.

A second, larger reversal size (`major_points`) adds the big legs that contain smaller ones.

Whole swings (v1.3): a minor swing from a lower high to a lower low (or a higher low to a higher
high) is one move from the first high/low of the run, and is drawn from there, as Thomas would
draw it, not from the lower high inside it. See whole_swing_start.

Protection swings: the first clean move away from a structural high/low, drawn live as soon as
price pulls back a little from the move (and redrawn if the move extends). They protect that
high/low and appear well before the structural turn is confirmed. See find_protection_swings.

Every swing must span more than two candles (`min_bars`).

Each swing is also scored (size in points and ATRs, deepest internal pullback, efficiency).
These scores are recorded for Claude to learn from; by default they don't filter anything.
The thresholds in `classify` can be switched on later if the data says they help.

Lookahead: a swing is only known once its end pivot is confirmed, i.e. price has reversed
by the threshold. `confirm_idx` is that bar; nothing may use the swing before it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .geometry import atr

DEFAULTS = {
    "minor_points": 70.0,     # reversal needed for a turning point (2 lanes)
    "major_points": 150.0,    # bigger reversal size, for legs that contain smaller swings
    "min_points": 70.0,       # filters below are off by default (scores are still recorded)
    "min_size_atr": 0.0,
    "max_retrace": 1.0,
    "min_efficiency": 0.0,
    "min_bars": 2,            # a swing must span more than two candles (start to end >= 2 bars)
    "protection": True,       # also find protection swings (see find_protection_swings)
    "protection_reversal": 35.0,   # a pullback this big (1 lane) ends the protection move
    "protection_confirm_points": 15.0,   # pullback that's enough to draw the pool live
    "protection_min_points": 50.0,
    "protection_max_bars": 20,     # protection moves are fast: at most this many candles
    "atr_period": 14,
    "whole_swing": True,      # v1.3: a swing that continues the previous one is drawn from its start
    # v1.13: sizes in multiples of recent volatility instead of points, so a quiet Asia and a fast
    # New York are judged alike. `swing_units: atr` uses the multipliers below on the 3-minute ATR
    # (14 bars) averaged over the last `atr_ref_bars` bars; "points" keeps the point sizes above.
    "swing_units": "points",
    "atr_ref_bars": 40,
    "minor_atr": 3.0,              # reversal that makes a turning point
    "major_atr": 7.0,              # big legs
    "protection_min_atr": 2.0,     # a protection move is at least this big...
    "protection_confirm_atr": 0.8, # ...drawn once price pulls back this much...
    "protection_reversal_atr": 1.8,  # ...and over once it pulls back this much
    # A swing of at most `protection_max_bars` candles is a protection pool (a fast move off a
    # high/low); a longer one is a swing pool (v1.13, Thomas: tell them apart by candles, not size).
    "label_by_bars": False,
    # Drop pools drawn from part of a swing (Thomas, 1 Dec; tools/train_loop.py tunes it):
    #   "end": a swing whose end stops short of the bigger swing from the same start
    #   "start": a swing whose start is inside a bigger move to the same end
    #   "either": both; "none": off. Decided once the bigger swing is known (hindsight, reviews only).
    "drop_partial": "none",
    # v1.15: a protection pool needs a swing of at least this many candles (Thomas's labels, 1 Dec:
    # 2-candle protections were "not enough of a swing"). 2 = the old rule (min_bars).
    "protection_min_bars": 2,
    # v1.15: how big a reversal makes a low/high a structural one that a protection pool can start
    # from, in ATR (swing_units atr). None = the same as a turning point (minor_atr), the old rule:
    # with small turning points, protections were drawn from insignificant pullbacks inside a move.
    "protection_origin_atr": None,
    "bar_order": True,        # v1.15: a candle's own low/high can't reverse the extreme it made (see _same_bar_ok)
    # v1.15: rules proposed by Claude from Thomas's labels and kept only if they fit the labels
    # better (tools/train_loop.py). Each drops a swing when all its conditions hold:
    #   {"id": "...", "when": [["type", "==", "protection"], ["candles", "<=", "$v"]], "v": 4}
    # "$v" is the rule's adjustable value; v None switches the rule off. Features: RULE_FEATURES.
    "rules": [],
}

# What a rule can test about a swing, all measured from candles up to the one that confirms it.
RULE_FEATURES = {
    "type": "protection | minor | major",
    "direction": "up | down (the swing's direction)",
    "candles": "candles from the swing's start to its end",
    "size_atr": "size in multiples of recent volatility (3-minute ATR)",
    "size_points": "size in points",
    "pullback": "deepest pullback inside the swing, as a share of it (0-1)",
    "straightness": "1 = one clean push, near 0 = choppy / sideways",
    "trend_before_atr": "the move over the 40 candles before the swing's start, in ATR, signed: + = same way "
                        "as the swing, - = the swing goes against it",
    "start_is_extreme": "true if the swing starts at the lowest low (up swing) / highest high (down) of the "
                        "40 candles before it",
    "end_is_extreme": "true if the swing ends at the highest high (up) / lowest low (down) of the 40 candles "
                      "before its end",
    "hour_ny": "New York hour (0-23) when the pool is drawn",
    "start_pullback_depth": "how much of the move before it the dip/pop the swing starts from gave back (0-1): "
                            "small = a shallow pullback inside a bigger move, about 1 = a full reversal",
    "start_pullback_candles": "candles from the previous extreme (the high before an up swing's start low) "
                              "to the swing's start",
}
RULE_OPS = {"<", "<=", ">", ">=", "==", "!="}


@dataclass
class Swing:
    start_idx: int
    end_idx: int
    confirm_idx: int
    start_price: float
    end_price: float
    scale: str                # minor | major | protection
    size_points: float = 0.0
    bars: int = 0
    size_atr: float = 0.0
    retrace: float = 0.0
    efficiency: float = 0.0
    clear: bool = False
    id: int = 0

    @property
    def direction(self) -> str:
        return "up" if self.end_price > self.start_price else "down"


def _thr(threshold, i):
    return threshold[i] if isinstance(threshold, np.ndarray) else threshold


BAR_ORDER_CLOSE = 0.85     # the close must be in the top (bottom) 15% of the candle's range


def _same_bar_ok(i: int, ext_i: int, up: bool, opn, close, high=None, low=None) -> bool:
    """v1.15: may bar i's own low (high) count as a reversal from the high (low) it just made?
    Not when it closed up near its high (down near its low): then the low came first and the high
    after (00:30 on 16 Nov: open 25,180.50, low 25,177.75, high 25,224, close 25,221 made a 'swing low'
    in the middle of a rally)."""
    if opn is None or i != ext_i:
        return True
    rng = float(high[i] - low[i]) if high is not None else 0.0
    if rng <= 0:
        return True
    pos = float(close[i] - low[i]) / rng                 # 0 = closed at the low, 1 = at the high
    trend_way = (close[i] >= opn[i] and pos >= BAR_ORDER_CLOSE) if up else (close[i] <= opn[i] and pos <= 1 - BAR_ORDER_CLOSE)
    return not trend_way


def zigzag_confirmed(high: np.ndarray, low: np.ndarray, threshold, opn=None, close=None) -> list[tuple[int, float, str, int]]:
    """Alternating pivots (idx, price, 'H'|'L', confirm_idx). `threshold`: points, or a per-bar
    array (v1.13: a multiple of recent ATR, judged on the bar that would confirm the turn).
    With `opn`/`close`, a bar that makes a new extreme and closes the trend's way can't also be
    the reversal from it (v1.15)."""
    n = len(high)
    piv: list[tuple[int, float, str, int]] = []
    if n < 2:
        return piv
    trend, hi_i, lo_i = 0, 0, 0
    for i in range(1, n):
        if trend == 0:
            if high[i] > high[hi_i]:
                hi_i = i
            if low[i] < low[lo_i]:
                lo_i = i
            if high[hi_i] - low[lo_i] >= _thr(threshold, i):
                if hi_i > lo_i:
                    piv.append((lo_i, float(low[lo_i]), "L", i))
                    trend = 1
                else:
                    piv.append((hi_i, float(high[hi_i]), "H", i))
                    trend = -1
        elif trend == 1:
            if high[i] > high[hi_i]:
                hi_i = i
            if high[hi_i] - low[i] >= _thr(threshold, i) and _same_bar_ok(i, hi_i, True, opn, close, high, low):
                piv.append((hi_i, float(high[hi_i]), "H", i))
                trend, lo_i = -1, i
        else:
            if low[i] < low[lo_i]:
                lo_i = i
            if high[i] - low[lo_i] >= _thr(threshold, i) and _same_bar_ok(i, lo_i, False, opn, close, high, low):
                piv.append((lo_i, float(low[lo_i]), "L", i))
                trend, hi_i = 1, i
    return piv


def zigzag_state(high: np.ndarray, low: np.ndarray, threshold, opn=None, close=None):
    """Per bar: the structural extreme a protection swing may start from.

    Returns two arrays: low_origin[t] and high_origin[t], the bar index of the low (high) that
    a new up (down) move at bar t would be protecting. That's the running low while the
    structure is falling, or the last confirmed swing low once it has turned up (mirror for
    highs). -1 where there is none yet. Uses only bars up to t.
    """
    n = len(high)
    low_origin = np.full(n, -1)
    high_origin = np.full(n, -1)
    trend, hi_i, lo_i = 0, 0, 0
    last_low, last_high = -1, -1
    for i in range(n):
        if i > 0:
            if trend == 0:
                if high[i] > high[hi_i]:
                    hi_i = i
                if low[i] < low[lo_i]:
                    lo_i = i
                if high[hi_i] - low[lo_i] >= _thr(threshold, i):
                    if hi_i > lo_i:
                        last_low, trend = lo_i, 1
                    else:
                        last_high, trend = hi_i, -1
            elif trend == 1:
                if high[i] > high[hi_i]:
                    hi_i = i
                if high[hi_i] - low[i] >= _thr(threshold, i) and _same_bar_ok(i, hi_i, True, opn, close, high, low):
                    last_high, trend, lo_i = hi_i, -1, i
            else:
                if low[i] < low[lo_i]:
                    lo_i = i
                if high[i] - low[lo_i] >= _thr(threshold, i) and _same_bar_ok(i, lo_i, False, opn, close, high, low):
                    last_low, trend, hi_i = lo_i, 1, i
        low_origin[i] = lo_i if trend == -1 else last_low
        high_origin[i] = hi_i if trend == 1 else last_high
    return low_origin, high_origin


def sizes(df: pd.DataFrame, p: dict) -> dict:
    """The swing sizes in price: fixed points, or (v1.13, swing_units "atr") per-bar arrays, the
    multipliers times the 3-minute ATR averaged over the last `atr_ref_bars` bars (earlier bars only)."""
    if p.get("swing_units", "points") != "atr":
        return {"minor": float(p["minor_points"]), "major": float(p["major_points"]),
                "prot_min": float(p["protection_min_points"]), "prot_confirm": float(p["protection_confirm_points"]),
                "prot_reversal": float(p["protection_reversal"]), "min": float(p["min_points"]),
                "prot_origin": float(p["minor_points"])}
    a = pd.Series(atr(df, int(p["atr_period"]))).rolling(int(p["atr_ref_bars"]), min_periods=1).mean().to_numpy()
    return {"minor": p["minor_atr"] * a, "major": p["major_atr"] * a, "prot_min": p["protection_min_atr"] * a,
            "prot_confirm": p["protection_confirm_atr"] * a, "prot_reversal": p["protection_reversal_atr"] * a,
            "min": p["minor_atr"] * a,
            "prot_origin": (p["protection_origin_atr"] if p.get("protection_origin_atr") else p["minor_atr"]) * a}


def find_protection_swings(df: pd.DataFrame, p: dict) -> list[Swing]:
    """The first clean move away from a structural high or low: a pool that protects it.

    Followed bar by bar, the way it would be drawn live:
      - the origin is the current structural extreme (the low a falling market has made, or
        the last confirmed swing low; mirror for highs);
      - once the move away is at least `protection_min_points`, spans more than two candles and
        no more than `protection_max_bars`, the pool is drawn as soon as price pulls back
        `protection_confirm_points` from the move's extreme;
      - if price then makes a new extreme before pulling back a full lane, the pool is redrawn
        from the new extreme (the earlier one is superseded);
      - a pullback of `protection_reversal` (one lane) ends the move: no more redraws.
    """
    H, L = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(H)
    sz = sizes(df, p)
    oc = (df["open"].to_numpy(), df["close"].to_numpy()) if p.get("bar_order", True) else (None, None)
    low_origin, high_origin = zigzag_state(H, L, sz["prot_origin"], *oc)
    out: list[Swing] = []
    for side in ("up", "down"):
        origin_arr = low_origin if side == "up" else high_origin
        far = H if side == "up" else -L            # price in the direction of the move
        back = L if side == "up" else -H           # price in the pullback direction
        start_px = L if side == "up" else H
        o_prev, ext, final, emitted_ext = -1, -1, False, -1
        for t in range(n):
            o = origin_arr[t]
            if o < 0:
                continue
            if o != o_prev:
                o_prev, ext, final, emitted_ext = o, o, False, -1
            if final:
                continue
            if t > o and far[t] > far[ext]:
                ext = t
                continue                              # this bar made the extreme; no pullback yet
            if t <= ext:
                continue
            pull = far[ext] - back[t]
            size = abs(far[ext] - (start_px[o] if side == "up" else -start_px[o]))
            ok = (size >= _thr(sz["prot_min"], ext)
                  and max(p["min_bars"], p.get("protection_min_bars", 2)) <= ext - o <= p["protection_max_bars"])
            if ok and emitted_ext != ext and pull >= _thr(sz["prot_confirm"], t):
                end_px = H[ext] if side == "up" else L[ext]
                out.append(Swing(o, ext, t, float(start_px[o]), float(end_px), "protection"))
                emitted_ext = ext
            if pull >= _thr(sz["prot_reversal"], t):
                final = True
    return out


def _score(sw: Swing, df: pd.DataFrame, A: np.ndarray) -> None:
    H, L, C, O = (df[k].to_numpy() for k in ("high", "low", "close", "open"))
    s, e = sw.start_idx, sw.end_idx
    sw.size_points = abs(sw.end_price - sw.start_price)
    sw.bars = e - s
    sw.size_atr = sw.size_points / max(float(A[e]), 1e-9)
    # Deepest pullback inside the leg: how far price fell back from the best level reached on
    # earlier bars (a bar's own range isn't a pullback), as a share of the whole leg.
    if e > s:
        if sw.direction == "up":
            best = np.maximum.accumulate(H[s:e])           # best high before each later bar
            pull = best - L[s + 1:e + 1]
        else:
            best = np.minimum.accumulate(L[s:e])
            pull = H[s + 1:e + 1] - best
        sw.retrace = float(min(max(pull.max(), 0.0) / max(sw.size_points, 1e-9), 1.0))
    else:
        sw.retrace = 0.0
    closes = np.concatenate([[O[s]], C[s:e + 1]])
    path = float(np.abs(np.diff(closes)).sum())
    sw.efficiency = abs(closes[-1] - closes[0]) / path if path > 0 else 1.0


def whole_swing_start(piv, j: int) -> tuple[int, float]:
    """Where the swing piv[j] -> piv[j+1] really starts. A down swing from a lower high to a
    lower low (e.g. high, pullback, lower high, lower low) is one move from the first high:
    Thomas draws the pool from the whole swing, not from the lower high inside it. Walks back
    over earlier pivots while each earlier start is more extreme and each pullback low in
    between stays above (for a down swing) this swing's end. Uses only pivots confirmed before
    this swing's end is, so it adds no lookahead."""
    s = j
    end = piv[j + 1][1]
    down = piv[j][2] == "H"
    while s >= 2:
        prev_start, mid = piv[s - 2][1], piv[s - 1][1]
        if (down and prev_start > piv[s][1] and mid > end) or (not down and prev_start < piv[s][1] and mid < end):
            s -= 2
        else:
            break
    return piv[s][0], piv[s][1]


def classify(sw: Swing, p: dict) -> bool:
    return (sw.size_points >= p["min_points"] and sw.size_atr >= p["min_size_atr"]
            and sw.retrace <= p["max_retrace"] and sw.efficiency >= p["min_efficiency"])


def partial_of(q: "Swing", swings: list, mode: str) -> "Swing | None":
    """The bigger swing `q` is part of, or None. "end": same start (within 2 candles), the bigger
    one runs further, to a more extreme end; "start": same end, the bigger one starts earlier from
    a more extreme start; "either": both."""
    up = q.direction == "up"
    for s in swings:
        if s is q or s.direction != q.direction:
            continue
        if mode in ("end", "either") and abs(s.start_idx - q.start_idx) <= 2 and s.end_idx > q.end_idx + 2 and (
                (s.end_price > q.end_price) if up else (s.end_price < q.end_price)):
            return s
        if mode in ("start", "either") and abs(s.end_idx - q.end_idx) <= 2 and s.start_idx < q.start_idx - 2 and (
                (s.start_price < q.start_price) if up else (s.start_price > q.start_price)):
            return s
    return None


def swing_features(sw: "Swing", df: pd.DataFrame, ref_atr: np.ndarray) -> dict:
    """RULE_FEATURES for one swing (nothing after its confirming candle)."""
    H, L, C = (df[k].to_numpy() for k in ("high", "low", "close"))
    s, e = sw.start_idx, sw.end_idx
    up = sw.direction == "up"
    a = max(float(ref_atr[e]), 1e-9)
    lb, le = max(0, s - 40), max(0, e - 40)
    prior = (C[s] - C[lb]) if up else (C[lb] - C[s])
    return {"type": sw.scale, "direction": sw.direction, "candles": int(e - s),
            "size_atr": float(sw.size_points) / a, "size_points": float(sw.size_points),
            "pullback": float(sw.retrace), "straightness": float(sw.efficiency),
            "trend_before_atr": float(prior) / max(float(ref_atr[s]), 1e-9),
            "start_is_extreme": bool(L[s] <= L[lb:s + 1].min()) if up else bool(H[s] >= H[lb:s + 1].max()),
            "end_is_extreme": bool(H[e] >= H[le:e + 1].max()) if up else bool(L[e] <= L[le:e + 1].min()),
            "hour_ny": int(df.index[min(sw.confirm_idx, len(df) - 1)].hour),
            **_start_pullback(H, L, s, up)}


def _start_pullback(H, L, s: int, up: bool) -> dict:
    """The dip an up swing starts from (mirror for down): the highest high in the 40 candles before
    its start low, the lowest low before that high (same window), and how much of that rise the dip
    gave back."""
    lb = max(0, s - 40)
    if s - lb < 2:
        return {"start_pullback_depth": 1.0, "start_pullback_candles": 0}
    if up:
        h = lb + int(np.argmax(H[lb:s]))
        lo = float(L[lb:h + 1].min())
        move = float(H[h]) - lo
        depth = (float(H[h]) - float(L[s])) / move if move > 0 else 1.0
    else:
        h = lb + int(np.argmin(L[lb:s]))
        hi = float(H[lb:h + 1].max())
        move = hi - float(L[h])
        depth = (float(H[s]) - float(L[h])) / move if move > 0 else 1.0
    return {"start_pullback_depth": float(min(max(depth, 0.0), 5.0)), "start_pullback_candles": int(s - h)}


def rule_drops(f: dict, rule: dict) -> bool:
    """True if every condition of an active rule holds for the swing's features."""
    v = rule.get("v")
    if v is None:
        return False
    for feat, op, val in rule["when"]:
        x, y = f.get(feat), (v if val == "$v" else val)
        if x is None:
            return False
        try:
            ok = {"<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y, "==": x == y, "!=": x != y}[op]
        except TypeError:
            return False
        if not ok:
            return False
    return True


def find_swings(df: pd.DataFrame, params: dict | None = None) -> list[Swing]:
    p = dict(DEFAULTS, **(params or {}))
    H, L = df["high"].to_numpy(), df["low"].to_numpy()
    A = atr(df, int(p["atr_period"]))
    found: dict[tuple[int, int], Swing] = {}
    if p.get("protection", True):
        for sw in find_protection_swings(df, p):
            key = (sw.start_idx, sw.end_idx)
            if key not in found:
                _score(sw, df, A)
                sw.clear = True
                found[key] = sw
    sz = sizes(df, p)
    for scale, thr in (("minor", sz["minor"]), ("major", sz["major"])):
        oc = (df["open"].to_numpy(), df["close"].to_numpy()) if p.get("bar_order", True) else (None, None)
        piv = zigzag_confirmed(H, L, thr, *oc)
        for j, ((i0, p0, _, _), (i1, p1, _, c1)) in enumerate(zip(piv, piv[1:])):
            if scale == "minor" and p.get("whole_swing"):
                i0, p0 = whole_swing_start(piv, j)
            key = (i0, i1)
            if key in found or i1 - i0 < p["min_bars"]:      # needs more than two candles
                continue
            sw = Swing(i0, i1, c1, p0, p1, scale)
            if p.get("label_by_bars") and scale == "minor" and i1 - i0 <= p["protection_max_bars"]:
                sw.scale = "protection"                  # v1.13: a fast swing (few candles) protects its start
                if i1 - i0 < p.get("protection_min_bars", 2):
                    continue                             # v1.15: too short to be a protection
            _score(sw, df, A)
            sw.clear = classify(sw, p)
            found[key] = sw
    swings = sorted(found.values(), key=lambda s: (s.start_idx, s.end_idx))
    if p.get("drop_partial", "none") != "none":
        swings = [s for s in swings if partial_of(s, swings, p["drop_partial"]) is None]
    active = [r for r in p.get("rules") or [] if r.get("v") is not None]
    if active:
        ref = pd.Series(atr(df, int(p["atr_period"]))).rolling(int(p.get("atr_ref_bars", 40)), min_periods=1).mean().to_numpy()
        spare = set(p.get("spare_starts") or ())

        def dropped(s):
            f = swing_features(s, df, ref)
            # Thomas (7 Dec): the swing off a session's high/low is always looked for, so learnt rules never
            # drop a swing starting there (training: spare_starts = the sessions' high/low bars)
            if s.start_idx in spare:
                return False
            return any(rule_drops(f, r) for r in active)
        swings = [s for s in swings if not dropped(s)]
    for k, sw in enumerate(swings, 1):
        sw.id = k
    return swings
