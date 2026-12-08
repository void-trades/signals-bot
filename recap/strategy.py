"""Session liquidity pools with protection-pool entries (model v0.4).

Overview (full rules in STRATEGY.md):

1. At the end of every session, its low-to-high swing (or high-to-low) draws a
   SESSION POOL using the compass geometry in geometry.py.
2. A session pool stays alive until a bar closes beyond its far level.
3. When price taps into an active session pool, the model watches the move away.
   Each reversal (a swing away from the low in the pool that then starts to pull back)
   draws a PROTECTION POOL, which is LOCKED once drawn (it is not re-priced).
4. A limit order sits at the protection pool's first level. The stop sits beyond its far
   level (stop_rule). The target is the first level of the TARGET POOL, drawn from the
   move that brought price into the session pool.
5. If the order is stopped, the next reversal off the session pool is a new candidate.
   If the target is reached before the order fills, the setup is a missed trade.

The judgement calls (is the reversal big enough, is price going sideways, is the
protection on the right side of the pool) are NOT filters. They're measured and saved
as features on every candidate, for labelling and the learning experiments.

Lookahead: bars are processed in order. Orders are locked with data up to bar t and
can only fill from bar t+1. The squaring scale uses history before the recap day only.
Sell-side logic is the mirror image: it runs on negated prices so both sides share code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from .config import session_instances, session_label, trading_day_window
from .geometry import atr, estimate_scale, pool_levels


@dataclass
class Pool:
    kind: str                 # session | protection | target
    side: str                 # buy (below price, expect up) | sell (above price, expect down)
    label: str                # session name, "Protection", "Target"
    origin_idx: int
    origin: float
    extreme_idx: int
    extreme: float
    scale: float
    levels: dict              # {2: first, 3: middle, 4: far}
    angle: float
    ready_idx: int            # usable from the bar after this one
    active: bool = True
    end_idx: int | None = None
    status: str = "open"      # open | broken | expired
    taps: int = 0

    @classmethod
    def from_swing(cls, kind, label, oi, op, ei, ep, scale, ready_idx, centre_bars: float = 0.0) -> "Pool":
        side = "buy" if ep > op else "sell"
        levels, angle = pool_levels(op, ep, ei - oi, scale, centre_bars)
        return cls(kind, side, label, int(oi), float(op), int(ei), float(ep), float(scale),
                   levels, angle, int(ready_idx))

    @property
    def first(self) -> float:
        return self.levels[2]

    @property
    def mid(self) -> float:
        return self.levels[3]

    @property
    def far(self) -> float:
        return self.levels[4]

    @property
    def zone(self) -> tuple[float, float]:
        v = list(self.levels.values())
        return min(v), max(v)


@dataclass
class Trade:
    instrument: str
    direction: str
    session: str
    session_pool: Pool
    protection_pool: Pool
    target_pool: Pool
    tap_idx: int
    signal_idx: int
    entry_idx: int
    entry: float
    stop: float
    target: float
    risk: float
    exit_idx: int | None = None
    exit_price: float | None = None
    exit_reason: str = ""
    r: float = 0.0
    pnl_ticks: float = 0.0
    pnl_usd: float | None = None
    times: dict = field(default_factory=dict)
    features: dict = field(default_factory=dict)
    ambiguous: bool = False   # stop and target (or fill and stop) inside the same minute

    @property
    def id(self) -> str:
        return f"{self.times['entry']:%Y%m%d}_{self.instrument}_{self.times['entry']:%H%M}"


@dataclass
class _Tracker:
    pool: Pool
    d: int                    # +1 buy pool, -1 sell pool (prices below are in that "view")
    tap_idx: int
    approach_idx: int
    approach: float
    low_idx: int
    low: float
    hi_idx: int | None = None
    hi: float | None = None
    order: dict | None = None # the locked protection order, if any
    attempts: int = 0         # protection pools drawn off this tap so far
    skip_hi_idx: int | None = None
    missed: int = 0
    done: bool = False


def build_session_pools(df5: pd.DataFrame, sessions, scale: float, A: np.ndarray, p: dict,
                        tf: timedelta) -> dict[int, list[Pool]]:
    idx = df5.index
    H, L = df5["high"].to_numpy(), df5["low"].to_numpy()
    out: dict[int, list[Pool]] = {}
    for name, s, e in sessions:
        lo, hi = idx.searchsorted(s), idx.searchsorted(e)
        if hi - lo < 3 or idx[-1] + tf < e:        # too short, or not finished in this data
            continue
        hi_i = lo + int(np.argmax(H[lo:hi]))
        lo_i = lo + int(np.argmin(L[lo:hi]))
        if H[hi_i] - L[lo_i] < p["min_session_swing_atr"] * A[hi - 1] or hi_i == lo_i:
            continue
        if lo_i < hi_i:
            pool = Pool.from_swing("session", name, lo_i, L[lo_i], hi_i, H[hi_i], scale, hi - 1)
        else:
            pool = Pool.from_swing("session", name, hi_i, H[hi_i], lo_i, L[lo_i], scale, hi - 1)
        out.setdefault(hi - 1, []).append(pool)
    return out


def run_model(df5: pd.DataFrame, df1: pd.DataFrame, inst: dict, p: dict, settings: dict, day):
    """Returns (trades on the recap day, every session pool, info dict)."""
    tf = timedelta(minutes=int(p["timeframe_minutes"]))
    day_start, day_end = trading_day_window(settings, day)
    idx = df5.index
    n = len(df5)

    history = df5[(idx >= day_start - timedelta(days=p["square_lookback_days"])) & (idx < day_start)]
    scale, n_swings = estimate_scale(history, p)
    A = atr(df5, int(p["atr_period"]))
    sessions = session_instances(settings, idx[0].to_pydatetime(), (idx[-1] + tf).to_pydatetime())
    pending = build_session_pools(df5, sessions, scale, A, p, tf)
    max_age = timedelta(hours=p["session_pool_max_age_hours"])
    tick = float(inst["tick_size"])

    raw = {k: df5[k].to_numpy() for k in ("open", "high", "low", "close")}
    view = {
        1: (raw["open"], raw["high"], raw["low"], raw["close"]),
        -1: (-raw["open"], -raw["low"], -raw["high"], -raw["close"]),
    }

    active: list[Pool] = []
    all_pools: list[Pool] = []
    trackers: dict[int, _Tracker] = {}
    trades: list[Trade] = []
    busy_until = -1
    missed = 0

    for t in range(n):
        in_day = day_start <= idx[t] < day_end

        # 1) Fill a locked order (locked on an earlier bar).
        if in_day and t > busy_until:
            for tr in sorted(trackers.values(), key=lambda x: x.tap_idx):
                if not tr.order:
                    continue
                O, Hv, Lv, C = view[tr.d]
                if Lv[t] <= tr.order["entry_v"]:
                    trade = _fill(tr, t, O, df5, df1, inst, p, sessions, day_end, tf)
                    tr.order, tr.hi, tr.hi_idx = None, None, None   # next attempt needs a new reversal
                    if trade:
                        trades.append(trade)
                        if p["one_trade_at_a_time"]:
                            busy_until = trade.exit_idx
                        break

        # 2) Update session pools and their trackers with bar t.
        for pool in active:
            if not pool.active:
                continue
            d = 1 if pool.side == "buy" else -1
            O, Hv, Lv, C = view[d]
            if idx[t] - idx[pool.ready_idx] > max_age:
                pool.active, pool.end_idx, pool.status = False, t, "expired"
                trackers.pop(id(pool), None)
                continue
            tr = trackers.get(id(pool))
            if tr:
                _update(tr, t, Hv, Lv)
                if tr.done:
                    missed += tr.missed
                    trackers.pop(id(pool))
                    tr = None
            first_v, far_v = d * pool.first, d * pool.far
            touched = Lv[t] <= first_v
            if touched and (t == 0 or Lv[t - 1] > first_v):
                pool.taps += 1
            if touched and tr is None:
                a0 = pool.ready_idx + 1
                a_i = a0 + int(np.argmax(Hv[a0:t + 1]))
                trackers[id(pool)] = _Tracker(pool, d, t, a_i, float(Hv[a_i]), t, float(Lv[t]))
            if C[t] < far_v:
                pool.active, pool.end_idx, pool.status = False, t, "broken"
                trackers.pop(id(pool), None)

        # 3) Lock a protection pool on any tracker whose reversal has just started to pull back.
        if in_day:
            for tr in trackers.values():
                if tr.order is None:
                    _lock(tr, t, view[tr.d], A, scale, tick, p, idx)

        # 4) Session pools that finished on this bar become active from the next one.
        for pool in pending.get(t, []):
            active.append(pool)
            all_pools.append(pool)

    info = {"scale": scale, "scale_swings": n_swings, "sessions": sessions, "missed": missed}
    return trades, all_pools, info


def _update(tr: _Tracker, t: int, Hv, Lv) -> None:
    if t <= tr.tap_idx:
        return
    if tr.order and Hv[t] >= tr.order["target_v"]:   # target reached before the fill: missed trade
        tr.missed += 1
        tr.done = True
        return
    if Hv[t] > tr.approach:                 # back past the approach high: setup over
        tr.done = True
        return
    if Lv[t] < tr.low:                      # deeper into the pool: everything restarts from the new low
        tr.low, tr.low_idx, tr.hi, tr.hi_idx, tr.order = float(Lv[t]), t, None, None, None
        return
    if tr.order:                            # a locked protection waits for its fill or cancel
        return
    if tr.hi is None or Hv[t] > tr.hi:
        tr.hi, tr.hi_idx = float(Hv[t]), t


def _stop_buffer(p: dict, depth: float, atr_now: float) -> float:
    rule = p.get("stop_rule", "pct_capped")
    if rule == "fixed":
        return float(p["stop_buffer"])
    if rule == "atr":
        return float(p["stop_atr_mult"]) * atr_now
    return min(float(p["stop_buffer_max"]), float(p["stop_pct_of_pool"]) * depth)


def _lock(tr: _Tracker, t: int, v, A, scale: float, tick: float, p: dict, idx) -> None:
    """Draw and lock the protection pool once the reversal's high is in (this bar made no new high)."""
    O, Hv, Lv, C = v
    if tr.hi is None or tr.hi_idx >= t or tr.hi_idx <= tr.low_idx or tr.hi_idx == tr.skip_hi_idx:
        return
    a = float(A[t])
    if tr.hi - tr.low < p["min_protection_atr"] * a or tr.approach - tr.low < p["min_approach_atr"] * a:
        return                              # not a reversal yet; keep watching
    d = tr.d
    prot = Pool.from_swing("protection", "Protection", tr.low_idx, d * tr.low, tr.hi_idx, d * tr.hi, scale, t)
    tgt = Pool.from_swing("target", "Target", tr.approach_idx, d * tr.approach, tr.low_idx, d * tr.low, scale, t)

    def snap(price_v: float) -> float:      # orders sit on real ticks
        return d * round(d * price_v / tick) * tick

    first_v, far_v = d * prot.first, d * prot.far
    entry_v = snap(first_v)
    stop_v = snap(far_v - _stop_buffer(p, first_v - far_v, a))
    target_v = snap(d * tgt.first)
    risk = entry_v - stop_v
    if risk < p.get("min_risk_ticks", 4) * tick or C[t] <= entry_v or target_v - entry_v < p["min_rr"] * risk:
        tr.skip_hi_idx = tr.hi_idx          # this reversal can't be traded; wait for the next one
        return

    tr.attempts += 1
    sp = tr.pool
    sp_first_v, sp_far_v = d * sp.first, d * sp.far
    prot_lo_v = min(first_v, far_v)
    prot_depth = max(first_v - far_v, 1e-9)
    overlap = max(0.0, min(first_v, sp_first_v) - max(far_v, sp_far_v)) / prot_depth
    closes = C[tr.tap_idx:t + 1]
    path = float(np.abs(np.diff(closes)).sum()) if len(closes) > 1 else 0.0
    rng = float(Hv[tr.tap_idx:t + 1].max() - Lv[tr.tap_idx:t + 1].min())
    tr.order = {
        "entry_v": entry_v, "stop_v": stop_v, "target_v": target_v, "prot": prot, "tgt": tgt,
        "signal_idx": t, "attempt": tr.attempts,
        "judgement": {
            "attempt": tr.attempts,
            "reversal_atr": round((tr.hi - tr.low) / a, 2),
            "reversal_vs_session_pool": round((tr.hi - tr.low) / max(abs(sp.first - sp.far), tick), 2),
            "reversal_vs_session_swing": round((tr.hi - tr.low) / max(abs(sp.extreme - sp.origin), tick), 3),
            "pullback_room_atr": round((tr.hi - entry_v) / a, 2),
            "target_room_atr": round((target_v - tr.hi) / a, 2),
            "progress_to_target": round((tr.hi - tr.low) / max(target_v - tr.low, tick), 2),
            "efficiency_since_tap": round(abs(closes[-1] - closes[0]) / path, 2) if path else 0.0,
            "range_since_tap_atr": round(rng / a, 2),
            "bars_since_tap": int(t - tr.tap_idx),
            "protection_in_session_pool": round(overlap, 2),
            "protection_beyond_far_atr": round(max(0.0, sp_far_v - prot_lo_v) / a, 2),
            "protection_depth_atr": round(prot_depth / a, 2),
            "risk_atr": round(risk / a, 2),
            "risk_pts": round(risk, 4),
        },
    }


def _fill(tr, t, O, df5, df1, inst, p, sessions, day_end, tf) -> Trade | None:
    o, d = tr.order, tr.d
    fill_v = min(O[t], o["entry_v"])        # a gap through the limit fills at the open
    if fill_v <= o["stop_v"]:
        return None
    entry, stop, target = d * fill_v, d * o["stop_v"], d * o["target_v"]
    idx = df5.index
    trade = Trade(
        instrument=inst["code"], direction="long" if d == 1 else "short",
        session=session_label(idx[t], sessions), session_pool=tr.pool,
        protection_pool=o["prot"], target_pool=o["tgt"], tap_idx=tr.tap_idx,
        signal_idx=o["signal_idx"], entry_idx=t, entry=float(entry), stop=float(stop),
        target=float(target), risk=float(abs(entry - stop)),
    )
    _simulate(trade, df5, df1, inst, p, day_end, tf)

    pool = tr.pool
    level = 1 if tr.low > d * pool.mid else (2 if tr.low > d * pool.far else 3)
    trade.times.update({"tap": idx[tr.tap_idx], "signal": idx[o["signal_idx"]]})
    a = float(atr_at(df5, o["signal_idx"], p))
    trade.features = {
        "session_pool": pool.label,
        "session_pool_side": pool.side,
        "session_pool_angle": round(pool.angle, 1),
        "session_swing_atr": round(abs(pool.extreme - pool.origin) / a, 2),
        "session_pool_level_reached": level,
        "session_pool_taps": pool.taps,
        "approach_atr": round((tr.approach - tr.low) / a, 2),
        "protection_bars": o["prot"].extreme_idx - o["prot"].origin_idx,
        "protection_angle": round(o["prot"].angle, 1),
        "planned_r": round(abs(target - entry) / abs(entry - stop), 2),
        "minutes_tap_to_entry": int((idx[t] - idx[tr.tap_idx]).total_seconds() // 60),
        "entry_session": trade.session,
        "entry_hour_exchange": idx[t].hour,
        "atr": round(a, 4),
        "scale": round(o["prot"].scale, 4),
        "stop_rule": p.get("stop_rule", "pct_capped"),
        "ambiguous_fill": trade.ambiguous,
    }
    trade.features.update(o["judgement"])
    return trade


def atr_at(df5, i, p):
    return atr(df5.iloc[: i + 1], int(p["atr_period"]))[-1]


def _simulate(trade: Trade, df5, df1, inst, p, day_end, tf) -> None:
    long = trade.direction == "long"
    bar_start = df5.index[trade.entry_idx]
    t1 = df1.index
    H1, L1, C1 = df1["high"].to_numpy(), df1["low"].to_numpy(), df1["close"].to_numpy()
    i0, i1 = t1.searchsorted(bar_start), t1.searchsorted(bar_start + tf)

    k = i0                                   # the minute the limit actually filled
    for j in range(i0, min(i1, len(t1))):
        if (L1[j] <= trade.entry) if long else (H1[j] >= trade.entry):
            k = j
            break

    exit_j, exit_price, reason = None, None, ""
    for j in range(k, len(t1)):
        if p["flatten_at_day_end"] and t1[j] >= day_end:
            exit_j = max(j - 1, k)
            exit_price = C1[exit_j] if j > k else trade.entry
            reason = "day_close"
            break
        hit_stop = (L1[j] <= trade.stop) if long else (H1[j] >= trade.stop)
        hit_target = (H1[j] >= trade.target) if long else (L1[j] <= trade.target)
        if hit_stop:                         # stop wins ties, and counts in the fill minute
            trade.ambiguous = (j == k) or hit_target
            exit_j, exit_price, reason = j, trade.stop, "stop"
            break
        if hit_target and j > k:             # the fill minute's high may have come before the fill
            exit_j, exit_price, reason = j, trade.target, "target"
            break
    if exit_j is None:                       # ran out of bars: the day ended with the trade open
        exit_j = len(t1) - 1
        exit_price = C1[exit_j]
        reason = "day_close" if p["flatten_at_day_end"] and t1[-1] >= day_end - tf else "data_end"

    tick = float(inst["tick_size"])
    move = (exit_price - trade.entry) if long else (trade.entry - exit_price)
    trade.exit_price, trade.exit_reason = float(exit_price), reason
    trade.r = float(round(move / trade.risk, 2))
    trade.pnl_ticks = float(round(move / tick, 1))
    tv = inst.get("tick_value")
    trade.pnl_usd = round(trade.pnl_ticks * tv, 2) if tv else None
    trade.exit_idx = int(df5.index.searchsorted(t1[exit_j], side="right") - 1)
    trade.times.update({"entry": t1[k], "exit": t1[exit_j]})
