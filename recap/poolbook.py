"""Pool book: every clear swing draws a pool; every tap of a pool is a trade measured in swimlanes.

Rules (see STRATEGY_POOLS.md):

Pools
  - Every swing from recap/swings.py draws a pool with the compass geometry (geometry.py),
    usable from the bar after the swing is confirmed. Up swing -> buy pool, down -> sell pool.
  - Big legs ("major" swings) always get their own pool, alongside the pools of their parts
    (v1.1; until v1.0 only when no pool inside the leg was tapped while it formed).
  - A pool dies when a candle closes beyond its far level, and expires at the end of the
    session it was drawn in (pools aren't carried between sessions). Overlapping sessions
    count as one (Business + New York). A pool drawn between sessions lasts to the end of the
    next session. A trade still running when its pool expires ends there ("session_end").

Trades
  - A tap (price reaching a pool's first level, arriving from outside it; on a pool's first bar,
    outside means the confirming bar closed outside it, v1.3.1) starts a trade. The next tap of any pool starts
    a new trade. A trade with no lane yet ends there; a trade that has reached a lane keeps
    running alongside ("runner", v0.6) until it closes back through its entry, its pool breaks
    or expires, its own pool is re-tapped, or the data ends. So a big move off one pool counts
    in full even if price passes other pools on the way.
  - The anchor is the wick of the candle that tapped the pool (its low for a buy pool), fixed
    from then on (v1.4; until v1.3 it followed the lowest low after the tap).
    Lane k is reached when price gets k x lane_points (35) beyond the anchor.
  - v1.5: over and under / under and over: a pool that breaks and closes back on its side of the
    first level within ou_bars (12) bars is traded at that close (lanes from the break's wick,
    stopped by a close beyond it).
  - v1.4: a trade is held to its target: the session's lane target, or the session-range
    projection when that's further. It exits only there, when its pool breaks (a close beyond the
    far level, out at that close), or at the session's end (at that close). Lanes touched on the
    way aren't banked. The rules below about other exits apply only with hold_to_target off.
  - A trade ends when price: taps a pool on the other side; comes back to tap this pool again
    (after first moving at least `retap_min_move` away) or taps another pool on the same side;
    closes through this pool (failure); or the data ends.
  - PnL: a trade with lanes >= 1 wins lanes x 35 points. A trade that fails with 0 lanes loses
    the distance from the pool's first level to the close that broke it. Otherwise 0 (scratch).

Bias
  - When a buy pool holds (a trade reaches lane 1), bias turns bullish: sell-pool trades are
    still tracked but marked as shadow (not counted). It returns to neutral, not bearish, only
    when a sell-pool trade holds. Mirror image for a bearish bias.

Lookahead: pools exist only from the bar after their swing is confirmed; taps, lanes and bias
use bars in order. Outcomes naturally look forward from the tap.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from .config import session_instances, session_label
from .geometry import atr, estimate_scale
from .strategy import Pool
from .swings import find_swings

POOL_DEFAULTS = {
    "whole_leg_pools": True,      # v1.1: big legs get a pool even when a pool inside them was tapped
    "lane_points": 35.0,
    "retap_min_move": 17.5,       # half a lane: must leave the pool this far before a re-tap counts
    "point_value": 20.0,          # USD per point, 1 NQ
    "bias": True,
    "runners": True,              # v0.6: a trade that has reached a lane keeps running through other taps
    # v0.7: each trade takes profit at a target number of lanes, set per session from that session's
    # average ATR over its previous 5 sessions: target = round(mult x ATR), kept within [min, max].
    # Multipliers put a typical week (2025-26 median ATR) mid-range: Asia 2-3, London 3-4, NY 4-5.
    "lane_targets": {
        "Asia": {"mult": 0.209, "min": 2, "max": 3},
        "London": {"mult": 0.275, "min": 3, "max": 4},
        "New York": {"mult": 0.175, "min": 4, "max": 5},
    },
    "lane_target_lookback": 5,
    # v0.8: if a move off a pool runs to the session's average-range projection (as the Trio
    # indicator draws it: the session's first-bar low + average range of the previous sessions for
    # longs, first-bar high - average range for shorts), the trade is shown as targeting that
    # level instead of the lane target.
    "range_target": True,
    "range_lookback": 10,
    "range_anchor": "live",       # v1.0: projections follow the session's running high/low ("locked" = v0.8)
    # Price already inside a pool when it's drawn (between its first and far level at the close of
    # the bar that confirms it): count that as the tap on the next bar, as a trader seeing the pool
    # appear with price in it would. Off = the pool needs price to leave and come back (until v1.3).
    "tap_on_draw": False,
    # v1.3.1: a pool's first bar: price counts as arriving from outside if the confirming bar closed
    # outside the first level, even if its high/low poked through before the pool existed (until
    # v1.3 such a pool needed price to leave and come back, e.g. 24 Nov London 07:48 offer pool).
    "fresh_close_clear": True,
    # Tested 24 Nov, not adopted (off): a pool touched between sessions is spent for the next one.
    "off_session_spends_pool": False,
    # v1.4 (Thomas, 25 Nov): a trade is held to its target. Its swimlanes start at the wick of the
    # candle that tapped the pool (fixed: later lows/highs don't move them), and it exits only at the
    # session's lane target or range target, when the pool breaks (a close beyond its far level), or
    # at the session's end (at that close). Until v1.3 the anchor followed the lowest low/highest
    # high after the tap and a trade banked whatever lanes it reached when it ended for any reason
    # (another pool tapped, price back through the entry), e.g. +7.7 pts for "1 lane".
    "tap_bar_anchor": True,
    "hold_to_target": True,
    # With hold_to_target: once a trade has made its first lane, its stop moves to the entry (it
    # exits at the entry, 0 pts, if price comes back there). Tested 25 Nov.
    "breakeven_after_lane": False,
    # "Over and under" (offer pool) / "under and over" (bid pool), tested 25 Nov: a pool that breaks
    # (a close beyond its far level) and then, within this many bars, closes back on the right side
    # of its first level is traded at that close. Its lanes start at the extreme of the break (the
    # wick that went through), and it's stopped by a close beyond that extreme. 0 = off.
    "ou_bars": 0,                 # v1.11: off (Thomas, 1 Dec); v1.5-v1.6: 12 bars. 12 brings them back
    "ou_max_reclaim": 35.0,       # the close back inside must be within this many points (a lane) of the
                                  # first level: a candle that rips far past the pool isn't a reclaim of it
}


@dataclass
class PoolTrade:
    pool: Pool
    pool_id: int
    side: str                     # buy | sell
    tap_idx: int
    entry: float                  # pool first level
    anchor: float
    anchor_idx: int
    end_idx: int | None = None
    end_reason: str = ""          # opposite_pool | retap | same_side_pool | broken | session_end | data_end
    lanes: int = 0
    lanes_reached: int = 0            # v1.4: lanes touched by a trade that then exited off target
    best_move: float = 0.0
    tp_level: float | None = None  # furthest lane reached beyond the entry (the theoretical TP)
    tp_idx: int | None = None      # bar on which that lane was first reached
    target_lanes: int | None = None   # v0.7: take profit at this many lanes (None: no target)
    range_level: float | None = None  # the session's average-range projection in this trade's direction
                                      # (v1.0: as it stood on the latest bar; it moves with the session)
    chasing_range: bool = False       # lane target reached; still watching for the range projection
    range_hit: bool = False           # the move reached the projection: TP there instead
    points: float = 0.0
    usd: float = 0.0
    shadow: bool = False          # taken against the current bias: tracked, not counted
    bias_at_tap: str = "neutral"
    session: str = ""
    tap_number: int = 1
    moved_away: bool = False
    kind: str = "tap"                 # tap | ou ("over and under" / "under and over" re-entry)
    stop_level: float | None = None   # ou: a close beyond this stops it (else the pool's far level)
    expires: object = None            # ou: the pool's session end (the pool itself is no longer active)
    features: dict = field(default_factory=dict)

    @property
    def result(self) -> str:
        if self.lanes >= 1:
            return "win"
        return "loss" if self.end_reason == "broken" else "scratch"


def build_pools(df: pd.DataFrame, scale, swing_params: dict) -> list[tuple[Pool, object]]:
    """All candidate pools with the swing they came from, in the order they become usable.
    `scale`: points per bar, or (v1.13) a function of the bar the pool is drawn on."""
    out = []
    for sw in find_swings(df, swing_params):
        sc = scale(sw.confirm_idx) if callable(scale) else scale
        cb = 0.0
        if isinstance(sc, tuple):                          # v1.14: (scale, compass centre offset in bars)
            sc, cb = sc
        pool = Pool.from_swing("swing", sw.scale, sw.start_idx, sw.start_price, sw.end_idx,
                               sw.end_price, sc, sw.confirm_idx, cb)
        out.append((pool, sw))
    out.sort(key=lambda x: x[0].ready_idx)
    return out


def session_blocks(sessions) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Merge overlapping sessions into blocks (e.g. Business + New York)."""
    blocks: list[list] = []
    for _, a, b in sorted(sessions, key=lambda x: x[1]):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        if blocks and a < blocks[-1][1]:
            blocks[-1][1] = max(blocks[-1][1], b)
        else:
            blocks.append([a, b])
    return [(a, b) for a, b in blocks]


def pool_expiry(ts: pd.Timestamp, blocks) -> pd.Timestamp | None:
    for a, b in blocks:
        if a <= ts < b:
            return b
    for a, b in blocks:                      # between sessions: lasts to the end of the next one
        if a > ts:
            return b
    return None


def _target_group(name: str) -> str:
    return "New York" if name in ("Business", "New York") else name


def session_fit_scales(idx, H, L, blocks, sessions, p, fallback: float) -> list[tuple]:
    """v1.13: per session block, the scale of its review picture (render.session_chart.fit_scale):
    the session's range in the middle 3/4 of the chart, its bars across the width. Uses the
    session's range over the bars there are: the whole session once it has closed (the reviews);
    live, the range so far once 20 bars are in, before that the average of the last 10 sessions
    of that kind. [(start, end, scale)]"""
    from .render.session_chart import fit_centre_bars, fit_scale
    tf = idx[1] - idx[0] if len(idx) > 1 else pd.Timedelta(minutes=3)
    out, history = [], {}
    names = sorted(sessions, key=lambda x: x[1])
    for a, b in blocks:
        name = next((nm for nm, s0, _ in names if pd.Timestamp(s0) == pd.Timestamp(a)), "Session")
        g = _target_group(name)
        bars = max(1, int(round((pd.Timestamp(b) - pd.Timestamp(a)) / tf)))
        m = (idx >= pd.Timestamp(a)) & (idx < pd.Timestamp(b))
        prev = history.get(g, [])[-10:]
        rng = float(H[m].max() - L[m].min()) if m.sum() >= 20 else (float(np.mean(prev)) if prev else None)
        out.append((pd.Timestamp(a), pd.Timestamp(b), fit_scale(rng, bars) if rng else fallback,
                    fit_centre_bars(bars) if (rng and p.get("compass_centre", True)) else 0.0))
        if m.sum() >= bars * 0.8:
            history.setdefault(g, []).append(float(H[m].max() - L[m].min()))
    return out


def session_lane_targets(idx, A, sessions, p) -> list[tuple]:
    """(start, end, group, target lanes) per session, from the average ATR of the previous
    `lane_target_lookback` sessions of the same kind (earlier bars only: no lookahead)."""
    cfg = p.get("lane_targets") or {}
    out, history = [], {}
    for name, a, b in sorted(sessions, key=lambda x: x[1]):
        if name == "Business":
            continue                                 # inside New York; looked up through it
        g = _target_group(name)
        if g not in cfg:
            continue
        mask = (idx >= pd.Timestamp(a)) & (idx < pd.Timestamp(b))
        prev = history.get(g, [])[-int(p.get("lane_target_lookback", 5)):]
        c = cfg[g]
        if prev:
            target = int(np.floor(c["mult"] * float(np.mean(prev)) + 0.5))
            target = max(int(c["min"]), min(int(c["max"]), target))
        else:
            target = int(round((c["min"] + c["max"]) / 2 - 0.01))   # no history yet: the lower middle
        out.append((pd.Timestamp(a), pd.Timestamp(b), g, target))
        if mask.any():
            history.setdefault(g, []).append(float(np.nanmean(A[mask])))
    return out


def session_range_projections(idx, H, L, sessions, p) -> list[tuple]:
    """(start, end, group, up level, down level, average range) per session. Like the Trio
    indicator (locked at open): average range (high - low) of the previous `range_lookback`
    sessions of that kind, added to the first bar's low (up) and taken from its high (down).
    Earlier bars only."""
    out, history = [], {}
    for name, a, b in sorted(sessions, key=lambda x: x[1]):
        if name == "Business":
            continue
        g = _target_group(name)
        mask = np.where((idx >= pd.Timestamp(a)) & (idx < pd.Timestamp(b)))[0]
        if not len(mask):
            continue
        prev = history.get(g, [])[-int(p.get("range_lookback", 10)):]
        if prev:
            avg = float(np.mean(prev))
            first = mask[0]
            out.append((pd.Timestamp(a), pd.Timestamp(b), g, float(L[first]) + avg, float(H[first]) - avg, avg))
        history.setdefault(g, []).append(float(H[mask].max() - L[mask].min()))
    return out


def projection_levels(n, idx, H, L, projections, live: bool):
    """Per-bar upside and downside projection (NaN outside a session), as the Trio indicator plots
    them. Live extremes (v1.0): running session low + average range and running session high -
    average range, including the bar itself. Locked (v0.8): fixed from the session's first bar."""
    UP, DN = np.full(n, np.nan), np.full(n, np.nan)
    for a, b, _, up0, dn0, avg in projections:
        m = np.where((idx >= a) & (idx < b))[0]
        if not len(m):
            continue
        if live:
            UP[m] = np.minimum.accumulate(L[m]) + avg
            DN[m] = np.maximum.accumulate(H[m]) - avg
        else:
            UP[m], DN[m] = up0, dn0
    return UP, DN


def run_pool_book(df: pd.DataFrame, settings: dict, p: dict, swing_params: dict,
                  history_end) -> tuple[list[PoolTrade], list[Pool], dict]:
    """Run the book over `df` (one timeframe). `history_end`: bars before it square the chart."""
    p = dict(POOL_DEFAULTS, **p)
    idx = df.index
    n = len(df)
    O, H, L, C = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    hist = df[(idx >= history_end - timedelta(days=p["square_lookback_days"])) & (idx < history_end)]
    scale, _ = estimate_scale(hist, p)
    A = atr(df, int(p["atr_period"]))
    tf = idx[1] - idx[0]
    sessions = session_instances(settings, idx[0].to_pydatetime(), (idx[-1] + tf).to_pydatetime())
    lane = float(p["lane_points"])

    blocks = session_blocks(sessions)
    targets = session_lane_targets(idx, A, sessions, p) if p.get("lane_targets") else []
    projections = session_range_projections(idx, H, L, sessions, p) if p.get("range_target") else []

    UP, DN = projection_levels(n, idx, H, L, projections, p.get("range_anchor", "live") == "live")

    def level_at(t, side):
        v = UP[t] if side == "buy" else DN[t]
        return None if np.isnan(v) else float(v)

    def target_for(ts):
        for a, b, _, tg in targets:
            if a <= ts < b:
                return tg
        later = [x for x in targets if x[0] > ts and x[2] == "New York"]   # Business before NY opens
        return later[0][3] if later and (later[0][0] - ts) <= pd.Timedelta(hours=2) else None

    expiry: dict[int, pd.Timestamp | None] = {}
    block_scales = []
    if p.get("square_method") == "fit" and not p.get("scale_override"):
        block_scales = session_fit_scales(idx, H, L, blocks, sessions, p, scale)

        def pool_scale(i: int):
            # The session the pool is drawn in, or (drawn between sessions) the next one it trades in:
            # (points per bar, compass centre offset in bars)
            ts = idx[min(i + 1, n - 1)]
            for a, b, sc, cb in block_scales:
                if ts < b:
                    return (sc, cb) if ts >= a or (a - ts) <= pd.Timedelta(hours=6) else scale
            return scale
        candidates = build_pools(df, pool_scale, swing_params)
    else:
        candidates = build_pools(df, scale, swing_params)
    pending = {}
    for pool, sw in candidates:
        pending.setdefault(pool.ready_idx, []).append((pool, sw))

    active: list[Pool] = []
    all_pools: list[Pool] = []
    taps_log: dict[int, list[int]] = {}             # id(pool) -> tap bars
    pool_ids: dict[int, int] = {}
    trades: list[PoolTrade] = []
    cur: PoolTrade | None = None
    runners: list[PoolTrade] = []                   # trades past lane 1 still running (v0.6)
    ou_watch: list = []                             # (pool, bar it broke, its expiry): over-and-under candidates
    bias = "neutral"
    bias_log: list[tuple[int, str]] = [(0, "neutral")]

    def touched(pool, t) -> bool:
        return L[t] <= pool.first if pool.side == "buy" else H[t] >= pool.first

    def close_trade(tr: PoolTrade, t: int, reason: str) -> None:
        nonlocal bias
        if tr.chasing_range and reason != "range_target":
            # Never reached the session range: the trade was a lane-target win after all.
            t, reason = tr.tp_idx, "target"
            tr.chasing_range = False
        tr.end_idx, tr.end_reason = t, reason
        if p.get("hold_to_target") and reason not in ("target", "range_target"):
            # Not at a target: out at this bar's close (a break, or the session ending). The lanes it
            # touched on the way weren't banked.
            buy = tr.side == "buy"
            tr.lanes_reached, tr.lanes = tr.lanes, 0
            exit_px = tr.entry if reason == "breakeven" else C[t]
            tr.points = round((exit_px - tr.entry) if buy else (tr.entry - exit_px), 2)
            tr.tp_level, tr.tp_idx = None, None
        elif tr.lanes >= 1:
            tr.points = round(abs(tr.tp_level - tr.entry), 2)
        elif reason == "broken":
            tr.points = -round(abs(tr.entry - C[t]), 2)
        tr.usd = round(tr.points * p["point_value"], 2)

    for t in range(n):
        # 1) Advance the running trade, and any runners, with this bar (lanes first: the bar's
        #    move away counts only from the anchor set on earlier bars).
        def advance(tr, is_runner=False) -> str | None:
            nonlocal bias
            buy = tr.side == "buy"
            if tr.chasing_range:
                # Lane target already made: does the move carry on to the session-range projection
                # (where it stands on this bar: it follows the session's running high/low)?
                lvl = level_at(t, tr.side)
                if lvl is not None:
                    tr.range_level = lvl
                if tr.range_level is None or ((tr.range_level <= tr.tp_level) if buy else (tr.range_level >= tr.tp_level)):
                    # The live projection moved back inside the lane target already made: it stays
                    # a lane-target win (never scored at a smaller move than it already banked).
                    return "target"                      # close_trade books it at the lane target
                if (H[t] >= tr.range_level) if buy else (L[t] <= tr.range_level):
                    skip = int(abs(tr.entry - tr.anchor) // lane)
                    tr.lanes = max(tr.lanes, int(abs(tr.range_level - tr.anchor) // lane) - skip)
                    tr.tp_level, tr.tp_idx = tr.range_level, t
                    tr.chasing_range, tr.range_hit = False, True
                    return "range_target"
                stop = tr.stop_level if tr.stop_level is not None else tr.pool.far
                if (C[t] < stop) if buy else (C[t] > stop):
                    return "broken"
                if (C[t] < tr.entry) if buy else (C[t] > tr.entry):
                    return "gave_back"                   # the lane target was made: booked there
                return None
            move = (H[t] - tr.anchor) if buy else (tr.anchor - L[t])
            if move > tr.best_move:
                tr.best_move = move
                # Lanes are measured from the anchor, but only lanes beyond the entry count:
                # a lane that is still on the wrong side of the pool isn't a move off it.
                skip = int(abs(tr.entry - tr.anchor) // lane)
                new_lanes = max(0, int(tr.best_move // lane) - skip)
                if tr.target_lanes:
                    new_lanes = min(new_lanes, tr.target_lanes)   # profit taken at the target
                if new_lanes > tr.lanes:
                    if tr.lanes == 0 and p["bias"]:
                        # A pool held: update the bias at the moment its first lane is reached.
                        if buy:
                            bias = "bull" if bias != "bear" else "neutral"
                        else:
                            bias = "bear" if bias != "bull" else "neutral"
                        bias_log.append((t, bias))
                    tr.lanes = new_lanes
                    k = skip + new_lanes
                    tr.tp_level = tr.anchor + k * lane if buy else tr.anchor - k * lane
                    tr.tp_idx = t
                    if tr.target_lanes and tr.lanes >= tr.target_lanes:
                        lvl = level_at(t, tr.side)
                        if lvl is not None:
                            tr.range_level = lvl
                        beyond = tr.range_level is not None and (
                            (tr.range_level > tr.tp_level) if buy else (tr.range_level < tr.tp_level))
                        if not beyond:
                            return "target"
                        tr.chasing_range = True          # keep watching for the session range
            if not p.get("tap_bar_anchor") and ((L[t] < tr.anchor) if buy else (H[t] > tr.anchor)):
                tr.anchor, tr.anchor_idx = (L[t] if buy else H[t]), t
                tr.best_move = 0.0                      # lanes from the new anchor start again
            away = (H[t] - tr.entry) if buy else (tr.entry - L[t])
            if away >= p["retap_min_move"]:
                tr.moved_away = True
            if p.get("hold_to_target") and p.get("breakeven_after_lane") and tr.lanes >= 1 and t > tr.tp_idx and (
                    (L[t] <= tr.entry) if buy else (H[t] >= tr.entry)):
                return "breakeven"
            stop = tr.stop_level if tr.stop_level is not None else tr.pool.far
            if (C[t] < stop) if buy else (C[t] > stop):
                return "broken"
            if is_runner and not p.get("hold_to_target") and ((C[t] < tr.entry) if buy else (C[t] > tr.entry)):
                return "gave_back"                      # a runner ends when price closes back through its entry
            return None

        if cur is not None and t > cur.tap_idx:
            why = advance(cur)
            if why:
                close_trade(cur, t, why)
                cur = None
        still = []
        for r in runners:
            why = advance(r, is_runner=True)
            if why:
                close_trade(r, t, why)
            else:
                still.append(r)
        runners = still

        # 2) Pools die on a close beyond their far level, or expire with their session.
        for pool in active:
            if not pool.active:
                continue
            exp = expiry.get(id(pool))
            if exp is not None and idx[t] >= exp:
                pool.active, pool.end_idx, pool.status = False, t, "expired"
                if cur is not None and cur.pool is pool:
                    close_trade(cur, t, "session_end")
                    cur = None
                for r in [r for r in runners if r.pool is pool]:
                    close_trade(r, t, "session_end")
                runners = [r for r in runners if r.pool is not pool]
            elif (C[t] < pool.far) if pool.side == "buy" else (C[t] > pool.far):
                pool.active, pool.end_idx, pool.status = False, t, "broken"
                if p.get("ou_bars"):
                    ou_watch.append((pool, t, exp))
        # Over-and-under trades end with their pool's session (their pool is no longer active)
        for tr in [x for x in ([cur] if cur is not None else []) + runners if x.kind == "ou"]:
            if tr.expires is not None and idx[t] >= tr.expires:
                close_trade(tr, t, "session_end")
                if tr is cur:
                    cur = None
                else:
                    runners = [r for r in runners if r is not tr]

        # 3) Taps: the first pool price reaches on this bar (nearest to where the bar opened).
        tapped = []
        in_session = session_label(idx[t], sessions) != "Off-session"
        for pool in active:
            if not pool.active or pool.ready_idx >= t:
                continue
            if in_session and getattr(pool, "spent_off_session", False):
                continue                                # touched before the session: not used again
            # A tap means price arrives at the first level from outside it on this bar.
            prev_clear = (L[t - 1] > pool.first) if pool.side == "buy" else (H[t - 1] < pool.first)
            if not prev_clear and t - 1 == pool.ready_idx and pool.taps == 0:
                # The bar that confirmed the swing went past the level before the pool existed:
                # what matters is where it closed, when the pool appeared.
                lo, hi = sorted((pool.first, pool.far))
                outside = (C[t - 1] > pool.first) if pool.side == "buy" else (C[t - 1] < pool.first)
                inside = lo <= C[t - 1] <= hi
                prev_clear = (p.get("fresh_close_clear") and outside) or (p.get("tap_on_draw") and inside)
            if touched(pool, t) and prev_clear:
                tapped.append(pool)
        if tapped:
            pool = min(tapped, key=lambda pl: abs(O[t] - pl.first))
            same_pool_retap = cur is not None and cur.pool is pool
            holding = p.get("hold_to_target") and (same_pool_retap or any(r.pool is pool for r in runners))
            if (same_pool_retap and not cur.moved_away) or holding:
                pass                                            # still at the pool / its trade still open
            else:
                for r in [r for r in runners if r.pool is pool]:   # its own pool re-tapped
                    close_trade(r, t, "retap")
                runners = [r for r in runners if r.pool is not pool]
                if cur is not None:
                    reason = ("retap" if same_pool_retap else
                              "same_side_pool" if pool.side == cur.side else "opposite_pool")
                    if p.get("hold_to_target") or (p["runners"] and cur.lanes >= 1 and not same_pool_retap):
                        runners.append(cur)                 # a winner keeps running alongside
                    else:
                        close_trade(cur, t, reason)
                taps_log.setdefault(id(pool), []).append(t)
                pool.taps += 1
                if not in_session and p.get("off_session_spends_pool"):
                    pool.spent_off_session = True
                shadow = p["bias"] and ((bias == "bull" and pool.side == "sell") or
                                        (bias == "bear" and pool.side == "buy"))
                buy = pool.side == "buy"
                cur = PoolTrade(pool, pool_ids[id(pool)], pool.side, t, pool.first,
                                L[t] if buy else H[t], t, shadow=shadow, bias_at_tap=bias,
                                session=session_label(idx[t], sessions), tap_number=pool.taps)
                a = float(A[t])
                cur.features = {
                    "pool_scale": pool.label, "pool_angle": round(pool.angle, 1),
                    "swing_points": round(abs(pool.extreme - pool.origin), 2),
                    "swing_bars": pool.extreme_idx - pool.origin_idx,
                    "pool_depth_points": round(abs(pool.first - pool.far), 2),
                    "minutes_pool_to_tap": int((idx[t] - idx[pool.ready_idx]).total_seconds() // 60),
                    "atr": round(a, 2), "hour_exchange": int(idx[t].hour),
                }
                cur.target_lanes = target_for(idx[t])
                cur.range_level = level_at(t, pool.side)
                trades.append(cur)

        # 3b) Over and under: a broken pool closing back on its side within ou_bars bars.
        if p.get("ou_bars"):
            keep = []
            for pool, tb, exp in ou_watch:
                buy = pool.side == "buy"
                if t <= tb:
                    keep.append((pool, tb, exp))
                    continue
                if t - tb > p["ou_bars"] or (exp is not None and idx[t] >= exp):
                    continue                                    # too late: not an over and under
                beyond = (C[t] - pool.first) if buy else (pool.first - C[t])
                if beyond > float(p.get("ou_max_reclaim", 1e9)):
                    continue                                    # ran straight through: not a reclaim entry
                if beyond > 0:
                    ext = float(L[tb:t + 1].min() if buy else H[tb:t + 1].max())
                    if cur is not None:
                        runners.append(cur)
                    cur = PoolTrade(pool, pool_ids[id(pool)], pool.side, t, float(C[t]), ext,
                                    int(tb + (np.argmin(L[tb:t + 1]) if buy else np.argmax(H[tb:t + 1]))),
                                    bias_at_tap=bias, session=session_label(idx[t], sessions),
                                    tap_number=pool.taps + 1, kind="ou", stop_level=ext, expires=exp)
                    cur.features = {"pool_scale": pool.label, "ou_bars": t - tb}
                    cur.target_lanes = target_for(idx[t])
                    cur.range_level = level_at(t, pool.side)
                    trades.append(cur)
                    continue                                    # one over and under per break
                keep.append((pool, tb, exp))
            ou_watch = keep

        # 4) New pools from swings confirmed on this bar.
        for pool, sw in pending.get(t, []):
            if sw.scale == "major" and not p.get("whole_leg_pools"):
                inside = [q for q in all_pools if q.side == pool.side
                          and q.origin_idx >= pool.origin_idx and q.extreme_idx <= pool.extreme_idx
                          and any(pool.origin_idx <= tb <= pool.extreme_idx for tb in taps_log.get(id(q), []))]
                if inside:
                    continue                                    # slow leg with pullbacks: use its parts
            if sw.scale == "protection":                    # a redraw replaces the earlier pool
                for q in active:
                    if q.active and q.label == "protection" and q.side == pool.side and q.origin_idx == pool.origin_idx:
                        q.active, q.end_idx, q.status = False, t, "superseded"
            pool_ids[id(pool)] = len(all_pools) + 1
            expiry[id(pool)] = pool_expiry(idx[t], blocks)
            active.append(pool)
            all_pools.append(pool)

    if cur is not None:
        close_trade(cur, n - 1, "data_end")
    for r in runners:
        close_trade(r, n - 1, "data_end")
    info = {"scale": scale, "block_scales": block_scales, "fit": bool(block_scales), "sessions": sessions, "projections": projections, "projection_levels": (UP, DN), "bias_end": bias, "lane": lane,
            "bias_log": bias_log, "pool_ids": {id(pl): pool_ids[id(pl)] for pl in all_pools},
            "expiry": {id(pl): expiry.get(id(pl)) for pl in all_pools}}
    return trades, all_pools, info
