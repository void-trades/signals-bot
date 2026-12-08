"""Pick what a daily recap shows, per session.

Traded (v0.9): only pools the rating recipe scored at or above its draw line when they were
drawn (config/pool_recipes, the champion), one position at a time in time order: a tap while a
trade is still open is skipped, as it would be live. Nothing is chosen with hindsight.

Shown:
  - every tap that reached at least one lane (the pool held);
  - a tap that broke its pool only when it marks a reversal: the last pool that held before
    it was on the same side (the trend), and the next pool that holds is on the other side.
Net points for a session count every tap in it (wins, losses and scratches), so the headline
number isn't just the winners.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .poolbook import session_blocks

FOCUS_WINDOW = 100           # bars: another trade only joins the screenshot if it fits with the best one
STANDOUT_LANES = 3           # a move this big (in lanes)...
STANDOUT_SHARE = 0.4         # ...that made this share of the session's winning points gets a chart of its own
BLOCK_NAMES = {"Asia": "Asia", "London": "London", "Business": "Business + New York", "New York": "New York"}


@dataclass
class SessionRecap:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    trades: list = field(default_factory=list)      # every tap in the session
    shown: list = field(default_factory=list)       # (trade, kind) kind = "held" | "reversal"

    @property
    def net_points(self) -> float:
        return round(sum(t.points for t in self.trades), 2)

    def parts(self, max_trades: int = 5, max_bars: int = 100) -> list[list]:
        """Split what's shown into chunks that each fit one readable image."""
        items = sorted(self.shown, key=lambda x: x[0].tap_idx)
        chunks, cur = [], []
        for it in items:
            if cur:
                first = cur[0][0].tap_idx
                last = max(exit_idx(t, k) for t, k in cur + [it])
                if len(cur) >= max_trades or last - first + 30 > max_bars:
                    chunks.append(cur)
                    cur = []
            cur.append(it)
        if cur:
            chunks.append(cur)
        return chunks

    def best_part(self) -> list:
        """What the screenshot shows: every trade in the session's tiles (v0.9), so the chart and
        the tiles always agree. Since v0.9 only pools scored at the draw line are traded, so the
        chop that low-scored pools used to add never gets this far."""
        kinds = {id(t): k for t, k in self.shown}
        return [(t, kinds.get(id(t)) or ("held" if t.lanes >= 1 else "loss" if t.points < 0 else "scratch"))
                for t in sorted(self.trades, key=lambda t: t.tap_idx)]

    @property
    def held(self):
        return [t for t, k in self.shown if k == "held"]


MAX_PER_IMAGE = 8          # v1.3: a session with more trades than this posts as two images


def split_session(rec: SessionRecap, df, max_per: int = MAX_PER_IMAGE) -> list:
    """A busy session (more than `max_per` trades) split by time into two images of near-equal
    size (v1.3). Each part is a copy of the session recap holding only its own trades, so its chart
    and its tile agree; its start/end are where the split falls (the next part's first tap).
    Where it can, a split point is moved by a trade or two so every part has a winner to show.
    A session that fits one image comes back as [rec]."""
    import copy

    trades = sorted(rec.trades, key=lambda t: t.tap_idx)
    n = len(trades)
    k = 2 if n > max_per else 1
    if k <= 1:
        return [rec]
    cuts = [round(n * j / k) for j in range(1, k)]
    won = [t.lanes >= 1 for t in trades]
    for j, c in enumerate(cuts):
        lo = cuts[j - 1] if j else 0
        hi = cuts[j + 1] if j + 1 < len(cuts) else n
        if any(won[lo:c]) and any(won[c:hi]):
            continue
        for d in (1, -1, 2, -2):
            c2 = c + d
            if lo < c2 < hi and any(won[lo:c2]) and any(won[c2:hi]):
                cuts[j] = c2
                break
    bounds = [0] + cuts + [n]
    kinds = {id(t): kd for t, kd in rec.shown}
    parts = []
    for j in range(k):
        mine = trades[bounds[j]:bounds[j + 1]]
        part = copy.copy(rec)
        part.trades = mine
        part.shown = [(t, kinds[id(t)]) for t in mine if id(t) in kinds]
        part.start = rec.start if j == 0 else df.index[mine[0].tap_idx]
        part.end = rec.end if j == k - 1 else df.index[trades[bounds[j + 1]].tap_idx]
        parts.append(part)
    return parts


def exit_idx(t, kind: str) -> int:
    """Bar the trade is shown exiting: the TP lane for a held pool, the breaking close for a reversal."""
    return t.tp_idx if kind == "held" and t.tp_idx is not None else t.end_idx


def block_name(start: pd.Timestamp, sessions) -> str:
    """Name a merged session block after the session that opens it."""
    for n, a, _ in sorted(sessions, key=lambda x: x[1]):
        if pd.Timestamp(a) == start:
            return BLOCK_NAMES.get(n, n)
    return "Session"


def _span(t):
    end = t.tp_idx if t.lanes >= 1 and t.tp_idx is not None else (t.end_idx if t.end_idx is not None else t.tap_idx)
    return t.tap_idx, max(end, t.tap_idx)


def one_position(trades) -> list:
    """One trade at a time, in the order the taps happened (v0.9).

    A tap while the open trade is still running (from its tap to its exit: the lane or session-
    range target for a winner, the close that ended it otherwise) is skipped and marked
    `overlap_skipped`. A tap on the very bar the open trade exits is taken (v1.0.1): the exit
    and the new entry happen at the same price area, as they would live.
    Taps on the same bar: the higher-scored pool goes first. This only uses
    what was known at the time; v0.6-0.8 kept the best-paying trades first, with hindsight."""
    kept: list = []
    busy_until = -1
    for t in sorted(trades, key=lambda t: (t.tap_idx, -getattr(t, "draw_score", 0))):
        a0, a1 = _span(t)
        if kept and a0 < busy_until:            # a tap on the bar the last trade exited is allowed
            t.overlap_skipped = True
            continue
        t.overlap_skipped = False
        kept.append(t)
        busy_until = a1
    return kept


def pool_scores(df, trades, pools, info, settings, recipe=None) -> tuple[dict, dict]:
    """Recipe score of each traded pool, from what was known when it was drawn.

    Returns ({id(pool): score}, recipe)."""
    from .pool_learning import features_at_draw
    from .pool_score import champion, load_recipes, score

    recipe = recipe or champion(load_recipes())
    traded = {id(t.pool): t.pool for t in trades}
    if not traded:
        return {}, recipe
    feats = pd.DataFrame([features_at_draw(q, df, trades, pools, info, settings) for q in traded.values()])
    s = score(recipe, feats)["score"].tolist()
    return dict(zip(traded.keys(), s)), recipe


def select_day(df: pd.DataFrame, trades, info, day_start, day_end, pools=None, settings=None,
               recipe=None) -> list[SessionRecap]:
    """Session recaps for the day. With `pools` and `settings`, only trades on pools the recipe
    scored at its draw line or above count (v0.9); without them every trade does (old behaviour,
    kept for tools that look at the raw pool book)."""
    idx = df.index
    if pools is not None and settings is not None:
        scores, recipe = pool_scores(df, trades, pools, info, settings, recipe)
        for t in trades:
            t.draw_score = scores.get(id(t.pool), 0)
        # v1.6: every pool is traded (one at a time); the rating no longer predicted which pools work
        # under v1.5's exits (STRATEGY_POOLS.md). recap.every_pool: false brings the draw line back.
        if not ((settings.get("recap") or {}).get("every_pool", False)):
            trades = [t for t in trades if t.draw_score >= recipe["draw_at"]]
    trades = one_position(trades)
    day = [t for t in trades if day_start <= idx[t.tap_idx] < day_end]
    day.sort(key=lambda t: t.tap_idx)
    blocks = [(a, b) for a, b in session_blocks(info["sessions"]) if b > day_start and a < day_end]
    recaps = [SessionRecap(block_name(a, info["sessions"]), a, b) for a, b in blocks]
    for r in recaps:
        r.scale = info.get("scale")            # points per bar that squares the chart (for drawing)
        for a0, b0, sc, *_ in info.get("block_scales") or []:   # v1.13: the session's own picture scale
            if a0 == r.start:
                r.scale, r.fit = sc, bool(info.get("fit"))
        r.projections = info.get("projections") or []   # session-range projections (for drawing)
        r.range_levels = info.get("projection_levels")   # per-bar (up, down) levels, live extremes
    if not recaps:
        return []
    # A session's recap covers the trades tapped during that session, so it can post as soon as the
    # session closes. Taps between sessions aren't part of any recap. (Trades tapped in a session
    # end by its close at the latest, because pools expire with their session.)
    for t in day:
        ts = idx[t.tap_idx]
        for r in recaps:
            if r.start <= ts < r.end:
                r.trades.append(t)
                break

    wins = [t for t in day if t.lanes >= 1]
    for r in recaps:
        for t in r.trades:
            if t.lanes >= 1:
                r.shown.append((t, "held"))
            elif t.result == "loss":
                # A reversal: the broken pool was on the side that had been holding (the trend),
                # and the next pool that holds is on the other side.
                prev = next((w for w in reversed(wins) if w.end_idx <= t.end_idx and w.tap_idx < t.tap_idx), None)
                nxt = next((w for w in wins if w.tap_idx > t.tap_idx), None)
                if prev is not None and nxt is not None and prev.side == t.side and nxt.side != t.side:
                    r.shown.append((t, "reversal"))
    return [r for r in recaps if r.trades]


def session_key(name: str) -> str:
    return name.lower().replace(" + ", "_").replace(" ", "_")


def session_summaries(df: pd.DataFrame, all_trades, pools, info, recaps, day_start, day_end) -> list[dict]:
    """One line per session block of the day, including sessions with no trades (v0.9).

    `all_trades` is the raw pool book (every tap of every pool), `recaps` what select_day kept.
    Written to sessions.json so the bot can tell a session with no trades (it sends a short
    note) from one whose trades just didn't work."""
    idx = df.index
    by_name = {r.name: r for r in recaps}
    out = []
    for a, b in session_blocks(info["sessions"]):
        if not (b > day_start and a < day_end):
            continue
        name = block_name(a, info["sessions"])
        r = by_name.get(name)
        in_block = lambda i: a <= idx[i] < b                                   # noqa: E731
        seg = df[(idx >= a) & (idx < b)]
        out.append({
            "name": name, "key": session_key(name), "start": a.isoformat(), "end": b.isoformat(),
            "complete": bool(len(df) and idx[-1] >= b - pd.Timedelta(minutes=3)),
            "pools_drawn": sum(1 for q in pools if in_block(q.ready_idx)),
            "pools_touched": len({id(t.pool) for t in all_trades if in_block(t.tap_idx)}),
            "trades": len(r.trades) if r else 0,
            "held": len(r.held) if r else 0,
            "net_points": r.net_points if r else 0.0,
            "range_points": round(float(seg["high"].max() - seg["low"].min()), 2) if len(seg) else None,
        })
    return out
