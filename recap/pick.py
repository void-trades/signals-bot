"""Which trades a session review shows (v1.6): Claude picks, after the session, the ones closest to
what Thomas would have taken.

The model trades every pool (one at a time). After the session Claude sees each trade as it looked
at the moment it set up (the pool, which high/low it came off, the entry type, the trend so far,
how the session had gone until then) and picks up to `recap.featured_max` (default 3): the trades
that best fit the method, wins or losses. By default Claude doesn't see how they ended
(recap.pick_sees_outcomes), so losses come in whenever a good setup failed, as they would live.
The picked trades are the review: chart, tiles and P&L. Picks are saved in
output/recap/<day>/picks.json, so re-rendering a day shows the same trades.
If Claude isn't available a scripted rule picks instead (see rule_pick).
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pandas as pd

from .caption import setup_text
from .config import to_display

STYLE = Path(__file__).resolve().parent.parent / "config" / "pick_style.md"
LESSONS = Path(__file__).resolve().parent.parent / "vault" / "Drawing.md"   # tools/train_loop.py


def trade_key(df, t) -> str:
    return f"{df.index[t.tap_idx]:%Y%m%dT%H%M}_{t.side}_{getattr(t, 'kind', 'tap')}"


def trade_facts(n: int, t, rec, df, sessions, day_start, settings, outcomes: bool) -> dict:
    """What was visible when trade `t` set up (plus its result if `outcomes`)."""
    idx = df.index
    i = t.tap_idx
    seg = df[(idx >= rec.start) & (idx <= idx[i])]
    open_px = float(seg["open"].iloc[0]) if len(seg) else float(df["open"].iloc[i])
    hi, lo = (float(seg["high"].max()), float(seg["low"].min())) if len(seg) else (0.0, 0.0)
    px = float(df["close"].iloc[i])
    before = [x for x in rec.trades if x.end_idx is not None and x.end_idx < i]
    f = {
        "n": n, "time": f"{to_display(idx[i], settings):%H:%M}",
        "direction": "long" if t.side == "buy" else "short",
        "entry": ("under and over (bid pool broke, closed back above)" if t.side == "buy" else
                  "over and under (offer pool broke, closed back below)") if getattr(t, "kind", "tap") == "ou"
                 else "touch of the pool",
        "pool": setup_text(t, df, sessions, day_start),
        "pool_type": getattr(t.pool, "label", ""),
        "touch_of_this_pool": getattr(t, "tap_number", 1),
        "session_so_far": {"points_from_open": round(px - open_px), "range_so_far": round(hi - lo),
                           "price_in_range": "near the high" if hi - px < (hi - lo) * 0.2 else
                           "near the low" if px - lo < (hi - lo) * 0.2 else "mid-range"},
        "with_session_move": (t.side == "buy") == (px >= open_px),
        "minutes_into_session": int((idx[i] - rec.start).total_seconds() // 60),
        "earlier_trades": {"won": sum(1 for x in before if x.points > 0), "lost": sum(1 for x in before if x.points < 0)},
        "target_lanes": t.target_lanes,
        # How big the setup is: the swing the pool came from, and how far the session's average range
        # (the target the method aims for) still was from the entry when it triggered.
        "swing_points": round(abs(float(t.pool.extreme) - float(t.pool.origin))),
        "room_to_session_target_points": (round(abs(float(t.range_level) - float(t.entry)))
                                          if getattr(t, "range_level", None) is not None else None),
    }
    if outcomes:
        f["result"] = {"points": round(t.points), "lanes_reached": max(t.lanes, getattr(t, "lanes_reached", 0)),
                       "exit": t.end_reason}
    return f


def rule_pick(facts: list[dict], k: int) -> list[int]:
    """Scripted stand-in for Claude: setups with the session's move, over and unders, first touches,
    pools off a session high/low; never counter-trend chop. At least one trade."""
    def score(f):
        room = f.get("room_to_session_target_points") or 0
        swing = f.get("swing_points") or 0
        s = 2 * (room >= 150) + (room >= 250) + 2 * (swing >= 300) + (swing >= 150) - 2 * (swing < 100)
        s += 2 * f["with_session_move"] + 2 * ("over" in f["entry"] or "under" in f["entry"])
        s += f["touch_of_this_pool"] == 1
        s += bool(re.search(r"the (Asia|London|New York|Business|yesterday's \w+) (high|low)", f["pool"]))
        s += f["pool_type"] == "protection" and f["with_session_move"]
        s -= f["earlier_trades"]["lost"] >= 2
        return s
    ranked = sorted(facts, key=lambda f: (-score(f), -(f.get("room_to_session_target_points") or 0), f["n"]))
    keep = [f["n"] for f in ranked if score(f) >= 6][:k] or [ranked[0]["n"]]
    return sorted(keep)


def claude_pick(session: str, facts: list[dict], k: int) -> tuple[list[int] | None, str]:
    from .claude_caption import run_claude
    style = STYLE.read_text(encoding="utf-8") if STYLE.exists() else ""
    # What Thomas's labels have taught about which swings are worth a pool (tools/train_loop.py)
    lessons = LESSONS.read_text(encoding="utf-8") if LESSONS.exists() else ""
    prompt = (f"These are every trade the liquidity-pool model took in today's {session} session, as each looked "
              f"when it set up. Pick the 1 to {k} trades RogueTrader would actually have taken.\n\n"
              f"Guide:\n{style}\n\n"
              + (f"What RogueTrader's own labels have taught so far about which pools he draws:\n{lessons}\n\n"
                 if lessons else "")
              + f"Trades:\n{json.dumps(facts, indent=2)}\n\n"
              'Reply with JSON only: {"picks": [n, ...], "why": "one short line"}')
    text, why = run_claude(prompt, timeout=180)
    if not text:
        return None, why
    try:
        m = re.search(r"\{.*\}", text, re.S)
        out = json.loads(m.group(0))
        ns = sorted({int(x) for x in out.get("picks", [])})
        valid = {f["n"] for f in facts}
        if not ns or len(ns) > k or not set(ns) <= valid:
            return None, f"unusable picks {ns}"
        return ns, str(out.get("why", ""))[:200]
    except Exception:
        return None, "Claude's reply wasn't JSON"


def featured(recaps, df, info, day_start, settings, out_dir: Path, use_claude: bool = True) -> tuple[list, list[str]]:
    """Copies of the session recaps holding only the picked trades, and log lines."""
    rc = settings.get("recap") or {}
    k = int(rc.get("featured_max", 3))
    outcomes = bool(rc.get("pick_sees_outcomes", False))
    path = out_dir / "picks.json"
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        saved = {}
    out, log = [], []
    for rec in recaps:
        f = copy.copy(rec)
        trades = sorted(rec.trades, key=lambda t: t.tap_idx)
        if trades:
            keys = [trade_key(df, t) for t in trades]
            prev = saved.get(rec.name)
            # Keep earlier picks, unless the scripted rule made them because Claude wasn't available:
            # then ask Claude again on this render.
            if prev and set(prev["keys"]) <= set(keys) and prev["keys"] and not (
                    use_claude and str(prev.get("how", "")).startswith("rule")):
                chosen, how = [keys.index(x) for x in prev["keys"]], f"kept ({prev.get('how', '')})"
            else:
                facts = [trade_facts(n, t, rec, df, info["sessions"], day_start, settings, outcomes)
                         for n, t in enumerate(trades, 1)]
                ns, why = (claude_pick(rec.name, facts, k) if use_claude else (None, "Claude not used"))
                how = f"Claude: {why}" if ns else f"rule ({why})"
                ns = ns or rule_pick(facts, k)
                chosen = [n - 1 for n in ns]
                saved[rec.name] = {"keys": [keys[c] for c in chosen], "how": how}
            f.trades = [trades[c] for c in chosen]
            ids = {id(t) for t in f.trades}
            f.shown = [(t, kd) for t, kd in rec.shown if id(t) in ids]
            log.append(f"   featured: {', '.join(f'{to_display(df.index[t.tap_idx], settings):%H:%M} {t.side}' for t in f.trades)}"
                       f" of {len(trades)} ({how})")
        else:
            log.append("")
        out.append(f)
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return out, log
