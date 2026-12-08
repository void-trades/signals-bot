"""What Claude sees when a pool is drawn (features), and how each pool turned out (outcome).

features_at_draw() only uses information available on the bar the pool was drawn.
pool_outcome() looks forward: it's for grading and statistics, never for rating.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import session_label, to_display


def bias_at(info: dict, t: int) -> str:
    bias = "neutral"
    for i, b in info["bias_log"]:
        if i <= t:
            bias = b
    return bias


def features_at_draw(pool, df, trades, pools, info, settings) -> dict:
    t = pool.ready_idx
    idx = df.index
    H, L, C = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    a = float(np.mean(H[max(0, t - 13):t + 1] - L[max(0, t - 13):t + 1]))
    pid = info["pool_ids"][id(pool)]

    def alive(q):
        return q.ready_idx < t and (q.end_idx is None or q.end_idx > t)

    same = sum(1 for q in pools if q is not pool and alive(q) and q.side == pool.side)
    opp = sum(1 for q in pools if alive(q) and q.side != pool.side)
    sod = np.flatnonzero(idx >= idx[t] - pd.Timedelta(hours=8))[0]
    hi, lo = H[sod:t + 1].max(), L[sod:t + 1].min()
    done = [tr for tr in trades if tr.end_idx is not None and tr.end_idx <= t and tr.tap_idx >= sod]
    blocks_name = session_label(idx[t], info["sessions"])
    from .poolbook import pool_expiry, session_blocks
    block_start = next((a for a, b in session_blocks(info["sessions"]) if a <= idx[t] < b), None)
    return {
        "pool": pid,
        "type": pool.label,
        "side": pool.side,
        "drawn_at": f"{to_display(idx[t], settings):%Y-%m-%d %H:%M}",
        "drawn_at_ny": f"{idx[t]:%H:%M}",
        "hour_ny": int(idx[t].hour),
        "minutes_into_session": int((idx[t] - block_start).total_seconds() // 60) if block_start is not None else -1,
        "session": blocks_name,
        "bias_at_draw": bias_at(info, t),
        "with_bias": (bias_at(info, t) == "neutral" or (bias_at(info, t) == "bull") == (pool.side == "buy")),
        "swing_points": round(abs(pool.extreme - pool.origin), 2),
        "swing_bars": int(pool.extreme_idx - pool.origin_idx),
        "swing_atr": round(abs(pool.extreme - pool.origin) / max(a, 1e-9), 2),
        "angle": round(pool.angle, 1),
        "pool_depth_points": round(abs(pool.first - pool.far), 2),
        "first_level": round(pool.first, 2),
        "price_now": round(float(C[t]), 2),
        "distance_to_pool_points": round(abs(float(C[t]) - pool.first), 2),
        "position_in_8h_range": round((float(C[t]) - lo) / max(hi - lo, 1e-9), 2),
        "same_side_pools_alive": same,
        "opposite_pools_alive": opp,
        "last_8h_trades_won": sum(1 for tr in done if tr.lanes >= 1),
        "last_8h_trades_lost": sum(1 for tr in done if tr.result == "loss"),
        "atr_3m": round(a, 2),
    }


def pool_outcome(pool, trades, lane: float) -> dict:
    mine = [tr for tr in trades if tr.pool is pool]
    wins = [tr for tr in mine if tr.lanes >= 1]
    losses = [tr for tr in mine if tr.result == "loss"]
    return {
        "taps": len(mine),
        "wins": len(wins),
        "losses": len(losses),
        "scratches": len(mine) - len(wins) - len(losses),
        "lanes_total": int(sum(tr.lanes for tr in mine)),
        "best_lanes": int(max([tr.lanes for tr in mine], default=0)),
        "points_total": round(sum(tr.points for tr in mine), 2),
        "held": bool(wins),
        "untouched": not mine,
        "end_status": pool.status,
    }
