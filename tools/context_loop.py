"""Claude's context filter for the Clear Edge signals, trained in a loop that improves itself.

  python tools\\context_loop.py build                       # context facts for every signal (once, a few minutes)
  python tools\\context_loop.py train                       # 2024: Claude judges, then reviews each window, lessons improve
  python tools\\context_loop.py test                        # 2025 with the lessons frozen: the honest score
  python tools\\context_loop.py report                      # in the terminal
  python tools\\context_loop.py report --html --from 2024-01-01 --to 2024-01-08   # P&L chart, wins/losses, every call
  python tools\\context_loop.py train --from 2023-01-01 --to 2023-12-31     # more training (carries the lessons on)

Signals: the Clear Edge script with the chosen settings (tools/recent.CHOSEN), nothing on top.

Trade management (Thomas, 10 Dec), the way members trade the channel: one position at a time. A signal when no
position is open: Claude decides whether to take it (stop --stop, target --target points from the entry). While it is
open, a signal the same way at a BETTER price for an add (higher for a sell, lower for a buy) can be added once if Claude
says so: the stop moves to the average entry +/- the stop distance, the target stays --target points from the first
entry. Every other signal while a position is open is ignored (no Claude call). Closed at the stop, the target, or after
--hours from the first entry; --cost points of spread per unit. Taking every eligible signal under the same rules is the
baseline Claude has to beat.

What Claude sees for a signal (all known at the signal candle's close, nothing after it):
  - the day so far (trading day from 18:00 ET): open, high, low, range, the average daily range of the last 10 days,
    the projected day high/low (today's low + that average, today's high - it), the room left to the projection in the
    trade's direction, where the entry sits in the day's range, the previous day's high and low;
  - the session so far (the recap bot's sessions): open, high, low, range, minutes in, the recap bot's session range
    projections and the room left to them;
  - the run: how long price has been on this side of the 34 EMA and of the 4-hour 89 EMA, how far it has run since, and
    how far it has pulled back from the run's extreme;
  - the session pools (the recap bot's pool book): the nearest pool against the trade, the nearest behind it, and the
    bigger pools standing;
  - for an add: the open position (side, first entry, stop, target, how long it has been open, points so far).

The loop (train): signals are judged in time order, in windows of --window trading days. After each window Claude is
shown its own calls with what each entry did, and rewrites its lessons (vault/ContextLessons.md; every version kept in
research/context_loop/lessons/). Test: the same, with the lessons frozen. If Claude's usage limit is hit the run stops
and saves; the same command carries on.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from signals import data  # noqa: E402
from signals.clear_edge import ema, htf_ema  # noqa: E402
from signals.context import Book  # noqa: E402
from signals.detect import Detector  # noqa: E402
from signals.judge import run_claude  # noqa: E402
from recent import CHOSEN, STOP_PTS, TARGET_PTS, VARIANTS, play  # noqa: E402

BASE = ROOT / "research" / "context_loop"
CTX = BASE / "contexts"
DECISIONS = BASE / "decisions.jsonl"
LESSONS = ROOT / "vault" / "ContextLessons.md"
VERSIONS = BASE / "lessons"
SPEC = CHOSEN


def set_variant(name: str, start_lessons: str | None, overlap: bool = False) -> None:
    """--variant: another signal setting (tools/recent.VARIANTS), with its own context facts, decisions and lessons
    in research/context_loop/<variant>/, so runs on different settings never mix. The variant's lessons start from
    --start-lessons (a saved lessons version), so two runs can start from the same lessons."""
    global CTX, DECISIONS, LESSONS, VERSIONS, SPEC
    if name not in VARIANTS:
        sys.exit(f"Unknown variant {name}: {', '.join(VARIANTS)}")
    SPEC = VARIANTS[name]
    if name == "main" and not overlap:
        return
    vb = BASE / (name if name != "main" else "") / ("overlap" if overlap else "")
    if name != "main":
        CTX = BASE / name / "contexts"
    DECISIONS, VERSIONS, LESSONS = vb / "decisions.jsonl", vb / "lessons", vb / "lessons.md"
    vb.mkdir(parents=True, exist_ok=True)
    if start_lessons and not LESSONS.exists():
        src = Path(start_lessons)
        if not src.exists():
            sys.exit(f"--start-lessons: {src} not found")
        LESSONS.parent.mkdir(parents=True, exist_ok=True)
        LESSONS.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
UK = "Europe/London"

START_LESSONS = """\
(No lessons yet. Start from the trader's own principles:)
- Pools are where resting orders sit. Don't buy straight into a big offer pool overhead, or sell into a big bid pool
  below, when it sits before the target. A fresh pool behind the entry backs it.
- A day or session that has already covered its projected range has less room left in that direction.
- A run that has gone a long way for a long time is more likely to be late than early.
- Take by default; skip only with a concrete reason from the context."""


# ------------------------------------------------------------------ facts
def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


def compact_pool(f: dict) -> dict:
    return {k: f[k] for k in ("side", "type", "zone", "where", "distance_points", "swing_points",
                              "times_touched_so_far", "protects") if k in f} | \
        ({"small_pullback_or_inner_candle": True} if f.get("from_small_pullback_in_bigger_swing")
         or f.get("drawn_to_a_candle_inside_bigger_swing") else {})


def build(args, S: dict) -> None:
    print("Loading candles (2026 stays locked)...")
    df = data.load(datetime(2021, 12, 1), datetime(2026, 1, 1))
    df = df[df.index < pd.Timestamp("2026-01-01", tz="UTC")]
    N = len(df)
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    det = Detector(df)
    b, s = det.alerts(SPEC)
    e34 = ema(c, SPEC["ema_period"])
    htf = htf_ema(df, 240, 89)                 # the 4-hour 89 EMA as context (the signal no longer needs it)
    side34 = np.sign(c - e34)
    sideH = np.sign(c - htf)
    ch34 = np.flatnonzero(side34[1:] != side34[:-1]) + 1
    chH = np.flatnonzero(sideH[1:] != sideH[:-1]) + 1
    et = df.index.tz_convert("America/New_York")
    tday = np.asarray((et + pd.Timedelta(hours=6)).date)
    dh = pd.Series(h).groupby(tday).cummax().to_numpy()
    dl = pd.Series(l).groupby(tday).cummin().to_numpy()
    first = pd.Series(np.arange(N)).groupby(tday).transform("min").to_numpy()
    daily = pd.DataFrame({"h": h, "l": l, "d": tday}).groupby("d").agg(h=("h", "max"), l=("l", "min"))
    daily["rng"] = daily.h - daily.l
    adr = daily.rng.shift(1).rolling(10, min_periods=5).mean().reindex(tday).to_numpy()
    pdh = daily.h.shift(1).reindex(tday).to_numpy()
    pdl = daily.l.shift(1).reindex(tday).to_numpy()
    bars = int(args.hours * 20)
    CTX.mkdir(parents=True, exist_ok=True)
    for m in pd.period_range((args.start or "2022-01")[:7], (args.end or "2025-12")[:7], freq="M"):
        f = CTX / f"{m}.jsonl"
        if f.exists():
            continue
        a0, a1 = m.start_time.tz_localize("UTC"), (m + 1).start_time.tz_localize("UTC")
        sel = np.flatnonzero((b | s) & np.asarray((df.index >= a0) & (df.index < a1)))
        sel = sel[sel > 2000]
        if not len(sel):
            continue
        lo = a0 - pd.Timedelta(days=5)
        mask = np.asarray((df.index >= lo) & (df.index < a1))
        base = int(np.flatnonzero(mask)[0])
        book = Book(df[mask], S)
        t0 = datetime.now()
        with f.open("w", encoding="utf-8") as fh:
            for i in sel:
                buy = bool(b[i])
                sd = "long" if buy else "short"
                e = c[i]
                ctx = book.context(int(i - base), "buy" if buy else "sell", float(e))
                res, k, pts = play(h, l, c, int(i), sd, args.stop, args.target, bars)
                a = float(det.atr[i])
                j0 = ch34[ch34 <= i][-1] if (ch34 <= i).any() else 0
                jH = chH[chH <= i][-1] if (chH <= i).any() else 0
                seg = slice(j0, i + 1)
                ext = h[seg].max() if buy else l[seg].min()
                start = l[seg].min() if buy else h[seg].max()
                proj_hi, proj_lo = dl[i] + adr[i], dh[i] - adr[i]
                sess = ctx.get("session") or {}
                fact = {
                    "signal": {"side": sd, "time_uk": df.index[i].tz_convert(UK).strftime("%a %d %b %H:%M"),
                               "entry": r2(e), "stop": r2(e - args.stop if buy else e + args.stop),
                               "target": r2(e + args.target if buy else e - args.target), "atr_3m": r2(a)},
                    "day": {"open": r2(o[first[i]]), "high_so_far": r2(dh[i]), "low_so_far": r2(dl[i]),
                            "range_so_far": r2(dh[i] - dl[i]), "avg_daily_range_10d": r2(adr[i]),
                            "share_of_avg_range_used": r2((dh[i] - dl[i]) / adr[i]) if adr[i] else None,
                            "projected_high": r2(proj_hi), "projected_low": r2(proj_lo),
                            "room_to_projection_in_trade_direction": r2((proj_hi - e) if buy else (e - proj_lo)),
                            "entry_position_in_day_range_0low_1high": r2((e - dl[i]) / (dh[i] - dl[i])) if dh[i] > dl[i] else None,
                            "previous_day_high": r2(pdh[i]), "previous_day_low": r2(pdl[i]),
                            "hours_into_day": r2((i - first[i]) * 3 / 60)},
                    "session": {**{k: v for k, v in sess.items()},
                                **({"range_so_far": r2(sess["high_so_far"] - sess["low_so_far"])} if sess else {})},
                    "run": {"minutes_on_this_side_of_34ema": int((i - j0) * 3),
                            "points_run_since_then": r2((e - start) if buy else (start - e)),
                            "pullback_from_run_extreme_points": r2((ext - e) if buy else (e - ext)),
                            "minutes_on_this_side_of_4h_89ema": int((i - jH) * 3)},
                    "pools": {"nearest_against": compact_pool(ctx["nearest_pool_against"]) if ctx.get("nearest_pool_against") else None,
                              "nearest_behind": compact_pool(ctx["nearest_pool_behind"]) if ctx.get("nearest_pool_behind") else None,
                              "standing_nearest": [compact_pool(p) for p in ctx.get("pools_standing", [])[:8]]},
                }
                rec = {"id": str(df.index[i]), "year": int(df.index[i].year), "fact": fact,
                       "_outcome": {"result": res, "points": round(pts - args.cost, 2),
                                    "exit_uk": df.index[k].tz_convert(UK).strftime("%a %d %b %H:%M")}}
                fh.write(json.dumps(rec) + "\n")
        print(f"  {m}: {len(sel)} signals ({(datetime.now() - t0).seconds}s)")


def load_ctx(d0: str, d1: str) -> list[dict]:
    out = []
    for f in sorted(CTX.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if d0 <= r["id"][:10] <= d1:
                out.append(r)
    return sorted(out, key=lambda r: r["id"])


# ------------------------------------------------------------------ Claude
def lessons() -> str:
    return LESSONS.read_text(encoding="utf-8") if LESSONS.exists() else START_LESSONS


def judge_prompt(fact: dict, les: str, args, state: dict | None, kind: str = "entry") -> str:
    f = dict(fact)
    sig = dict(f["signal"])
    buy = sig["side"] == "long"
    e = float(sig["entry"])
    sig["stop"] = round(e - args.stop if buy else e + args.stop, 2)
    sig["target"] = round(e + args.target if buy else e - args.target, 2)
    f["signal"] = sig
    if kind == "entry" and state:                       # overlap mode: other positions already open
        f["other_open_positions"] = state["open_positions"]
        task = ("Decide whether to TAKE this signal as a NEW position of its own. Other positions are already open "
                "(listed in other_open_positions); this one would be managed on its own, with its own stop and target, "
                "so taking it adds risk on top of them. Take it only if it is a good trade in its own right.")
    elif state:
        f["open_position"] = state
        task = ("A position is already open the same way, and this signal is at a better price than its first entry. "
                "Decide whether to ADD one more unit here. If you add, the stop moves to the average entry "
                f"{'minus' if buy else 'plus'} {args.stop:g} points and the target stays {args.target:g} points from the "
                "first entry, so a stop-out loses on both units. Add only when the context says the move is likely to "
                "carry on to the target.")
    else:
        task = ("No position is open. Decide whether to TAKE this signal. While a position is open, later signals are "
                "ignored (except one add at a better price), so taking a weak signal can also block a better one.")
    return (
        "You filter live trading signals on XAUUSD (gold, 3-minute candles) for RogueTrader's VIP channel. A Clear Edge "
        "signal (a trend pullback entry) has just fired on the close of the latest candle. Trade management: entry at "
        f"that close, stop {args.stop:g} points, target {args.target:g} points, closed after {args.hours:g} hours if "
        f"neither is hit; one position at a time, at most one add.\n{task}\n"
        "Skipping a trade that would have won costs as much as taking one that loses: skip only with a concrete reason "
        "from the context.\n\n"
        f"Your lessons so far:\n{les}\n\n"
        f"The signal and the market context at its close (nothing after it is known):\n{json.dumps(f, indent=1)}\n\n"
        'Reply with JSON only: {"take": true|false, "why": "one short sentence naming the deciding fact"}')


class LimitHit(Exception):
    pass


def limit_reached(why: str) -> bool:
    return "limit" in (why or "").lower()


def ask_claude(rec: dict, les: str, args, state: dict | None, kind: str = "entry") -> dict:
    if args.no_claude:
        return {"take": True, "why": "no Claude (test run): take everything", "who": "script"}
    text, why = run_claude(judge_prompt(rec["fact"], les, args, state, kind), None, args.timeout, model=args.model)
    if not text and limit_reached(why):
        raise LimitHit(why)                 # 9 Dec: the run carried on "taking by default" for 3,267 signals
    if text:
        try:
            j = json.loads(text[text.find("{"): text.rfind("}") + 1])
            return {"take": bool(j.get("take", True)), "why": str(j.get("why", ""))[:240], "who": "claude"}
        except json.JSONDecodeError:
            pass
    return {"take": False, "why": f"(no decision: {why}) not taken", "who": "default"}


# ------------------------------------------------------------------ trade management
class Sim:
    """Thomas's management, candle by candle. One position (overlap False): one add at a better price, stop moved to
    the average entry +/- the stop distance, target fixed from the first entry, time exit, spread per unit; other
    signals while it is open are ignored. Overlap (Thomas, 10 Dec): every signal is judged; a taken one opens its own
    position (positions are told apart by entry), except a signal at a better price than an open position the same way
    that has had no add yet, which is offered as that position's add (the newest such position), with the add rules
    unchanged. `decide(rec, kind, state)` -> {"take", "why", "who"} for kind "entry" or "add"."""

    def __init__(self, bars: dict, args, decide):
        self.H, self.L, self.C, self.idx = bars["H"], bars["L"], bars["C"], bars["idx"]
        self.args, self.decide = args, decide
        self.overlap = bool(getattr(args, "overlap", False))
        self.nbars = int(args.hours * 20)
        self.open: list[dict] = []
        self.rows: list[dict] = []
        self.positions: list[dict] = []

    def _close(self, p: dict, j: int, reason: str, px: float) -> None:
        buy = p["side"] == "long"
        pts = sum((px - u) if buy else (u - px) for u in p["units"]) - self.args.cost * len(p["units"])
        self.positions.append({"pid": p["pid"], "side": p["side"], "units": list(p["units"]), "opened": p["i0"],
                               "closed": j, "result": reason, "points": round(pts, 2)})
        self.open.remove(p)

    def _advance(self, p: dict, upto: int) -> None:
        buy = p["side"] == "long"
        last = min(upto, p["end"], len(self.C) - 1)
        for j in range(p["j"], last + 1):
            if (self.L[j] <= p["stop"]) if buy else (self.H[j] >= p["stop"]):
                return self._close(p, j, "stop", p["stop"])
            if (self.H[j] >= p["tgt"]) if buy else (self.L[j] <= p["tgt"]):
                return self._close(p, j, "target", p["tgt"])
        p["j"] = last + 1
        if upto >= p["end"] and p["end"] <= len(self.C) - 1:
            self._close(p, p["end"], "time", float(self.C[p["end"]]))

    def advance(self, upto: int) -> None:
        for p in list(self.open):
            self._advance(p, upto)

    def _state(self, p: dict, e: float, i: int) -> dict:
        buy = p["side"] == "long"
        return {"side": p["side"], "first_entry": round(p["e1"], 2), "stop": round(p["stop"], 2),
                "target": round(p["tgt"], 2), "minutes_open": int((i - p["i0"]) * 3), "added": p["added"],
                "first_entry_points_now": round((e - p["e1"]) if buy else (p["e1"] - e), 2)}

    def feed(self, rec: dict) -> None:
        i = rec["_i"]
        self.advance(i)
        f = rec["fact"]["signal"]
        side, e = f["side"], float(self.C[i])
        base = {"id": rec["id"], "time_uk": f["time_uk"], "side": side, "entry": round(e, 2)}
        better = lambda p: (e < p["e1"]) if side == "long" else (e > p["e1"])   # noqa: E731
        addable = [p for p in self.open if p["side"] == side and not p["added"] and better(p)]
        p = None
        if not self.overlap and self.open:
            p = self.open[0]
            if not (p in addable):
                why = "a position the other way is open" if side != p["side"] else (
                    "already added" if p["added"] else "a position is open and this price isn't better for an add")
                self.rows.append({**base, "status": "ignored", "take": None, "why": why, "who": "rules", "pid": p["pid"]})
                return
            kind, state = "add", self._state(p, e, i)
        elif addable:
            p = max(addable, key=lambda x: x["i0"])
            kind, state = "add", self._state(p, e, i)
        else:
            kind = "entry"
            state = ({"open_positions": [self._state(x, e, i) for x in self.open]} if self.overlap and self.open
                     else None)
        d = self.decide(rec, kind, state)
        row = {**base, "status": kind, **d}
        if d["take"]:
            if kind == "entry":
                buy = side == "long"
                p = {"pid": rec["id"], "side": side, "units": [e], "e1": e, "i0": i, "j": i + 1, "end": i + self.nbars,
                     "stop": e - self.args.stop if buy else e + self.args.stop,
                     "tgt": e + self.args.target if buy else e - self.args.target, "added": False}
                self.open.append(p)
            else:
                p["units"].append(e)
                p["added"] = True
                avg = sum(p["units"]) / 2
                p["stop"] = avg - self.args.stop if side == "long" else avg + self.args.stop
            row["pid"] = p["pid"]
        self.rows.append(row)

    def finish(self) -> None:
        self.advance(len(self.C) - 1)
        for p in list(self.open):
            self.positions.append({"pid": p["pid"], "side": p["side"], "units": list(p["units"]), "opened": p["i0"],
                                   "closed": None, "result": "open", "points": None})
        self.open = []


def load_bars(d0: str, d1: str) -> dict:
    a = pd.Timestamp(d0, tz="UTC") - pd.Timedelta(days=3)
    b = min(pd.Timestamp(d1, tz="UTC") + pd.Timedelta(days=4), pd.Timestamp("2026-01-01", tz="UTC"))
    df = data.load(a.to_pydatetime(), b.to_pydatetime())
    df = df[df.index < pd.Timestamp("2026-01-01", tz="UTC")]
    return {"H": df["high"].to_numpy(float), "L": df["low"].to_numpy(float), "C": df["close"].to_numpy(float),
            "idx": df.index}


def attach_index(recs: list[dict], bars: dict) -> list[dict]:
    pos = bars["idx"].get_indexer(pd.to_datetime([r["id"] for r in recs], utc=True))
    out = []
    for r, i in zip(recs, pos):
        if i >= 0:
            out.append({**r, "_i": int(i)})
    return out


def standalone(rec: dict, bars: dict, args) -> tuple[str, float]:
    """What one unit from this entry did on its own (for the review and the report)."""
    res, _, pts = play(bars["H"], bars["L"], bars["C"], rec["_i"], rec["fact"]["signal"]["side"], args.stop,
                       args.target, int(args.hours * 20))
    return res, round(pts - args.cost, 2)


# ------------------------------------------------------------------ the loop
def done() -> dict:
    if not DECISIONS.exists():
        return {}
    return {d["key"]: d for d in map(json.loads, DECISIONS.read_text(encoding="utf-8").splitlines()) if "key" in d}


def review(rows: list[dict], recs_by_id: dict, bars: dict, les: str, version: int, args) -> str | None:
    """Claude sees its calls in the window with what each entry did, and rewrites its lessons."""
    if args.no_claude:
        return None
    lines, took, skipped = [], [], []
    for r in rows:
        if r["status"] == "ignored" or r.get("who") != "claude":
            continue
        rec = recs_by_id[r["id"]]
        f = rec["fact"]
        res, pts = standalone(rec, bars, args)
        (took if r["take"] else skipped).append(pts)
        lines.append(json.dumps({
            "signal": f"{f['signal']['side']} {f['signal']['time_uk']} ({r['status']})",
            "day": {k: f["day"].get(k) for k in ("share_of_avg_range_used", "room_to_projection_in_trade_direction",
                                                 "entry_position_in_day_range_0low_1high")},
            "session": {k: f["session"].get(k) for k in ("name", "minutes_in", "room_to_target_level_points",
                                                         "range_so_far")},
            "run": f["run"],
            "against": f["pools"]["nearest_against"] and {k: f["pools"]["nearest_against"].get(k)
                                                          for k in ("type", "distance_points", "swing_points", "protects")},
            "behind": f["pools"]["nearest_behind"] and {k: f["pools"]["nearest_behind"].get(k)
                                                        for k in ("type", "distance_points", "swing_points")},
            "you": ("TOOK" if r["take"] else "SKIPPED") + f": {r['why']}",
            "what_one_unit_from_here_did": f"{res} {pts:+.1f} pts"}))
    if not lines:
        return None
    w = lambda xs: f"{len(xs)} ({sum(1 for x in xs if x > 0)} won, {sum(x for x in xs):+.1f} pts)"   # noqa: E731
    prompt = (
        "You are improving your own filter for gold (XAUUSD 3-minute) Clear Edge signals. Management: one position at "
        f"a time, stop {args.stop:g} pts, target {args.target:g} pts, {args.hours:g} h limit, one add at a better "
        "price. Below are your calls over the last window and what one unit from each entry did (you could not see "
        f"this when you judged). Takes: {w(took)}. Skips: {w(skipped)}.\n\n"
        f"Your lessons used in this window:\n{les}\n\n"
        "Your calls and the results:\n" + "\n".join(lines) + "\n\n"
        "Rewrite your lessons so that future calls skip more losers and fewer winners, and add only when it pays. Keep "
        "lessons that worked, drop or narrow ones that skipped winners, add new ones only where several trades show the "
        "same pattern (one trade is noise). Each lesson must use facts you are given at the signal close (day, session, "
        "projections, run, pools, the open position), with numbers where they help. No dates or specific prices. At "
        "most 25 short bullet points. Taking is the default: a skip needs a reason.\n\n"
        "Reply with the new lessons only, as markdown bullet points.")
    text, why = run_claude(prompt, None, args.timeout * 2, model=args.review_model)
    if not text and limit_reached(why):
        raise LimitHit(why)
    if not text or "-" not in text:
        return None
    VERSIONS.mkdir(parents=True, exist_ok=True)
    (VERSIONS / f"v{version:03d}.md").write_text(text.strip() + "\n", encoding="utf-8")
    LESSONS.parent.mkdir(parents=True, exist_ok=True)
    LESSONS.write_text(text.strip() + "\n", encoding="utf-8")
    return text


def summary(positions: list[dict]) -> str:
    done_ = [p for p in positions if p["points"] is not None]
    pts = [p["points"] for p in done_]
    if not pts:
        return "no closed trades"
    wins = sum(1 for x in pts if x > 0)
    return (f"{len(pts)} trades ({sum(1 for p in done_ if len(p['units']) == 2)} with an add), {wins} won, "
            f"{len(pts) - wins} lost, {sum(pts):+.1f} pts (${100 * sum(pts):+,.0f} on 1 lot)")


def run_phase(args, phase: str) -> None:
    recs = load_ctx(args.start, args.end)
    if not recs:
        sys.exit("No context facts for those dates: run `build` first")
    print("Loading candles...")
    bars = load_bars(args.start, args.end)
    recs = attach_index(recs, bars)
    by_id = {r["id"]: r for r in recs}
    have = done()
    days = sorted({r["id"][:10] for r in recs})
    windows = [days[k:k + args.window] for k in range(0, len(days), args.window)]
    version = len(list(VERSIONS.glob("v*.md"))) if VERSIONS.exists() else 0
    print(f"{phase}: {len(recs)} signals, {len(windows)} windows of {args.window} trading days, stop {args.stop:g} / "
          f"target {args.target:g}. Lessons version {version} ({'frozen' if phase == 'test' else 'updated after each window'}).")
    state = {"les": lessons(), "version": version, "calls": 0}

    def decide(rec, kind, st):
        key = f"{rec['id']}|{kind}"
        if key in have:
            return {k: have[key][k] for k in ("take", "why", "who")}
        d = ask_claude(rec, state["les"], args, st, kind)
        state["calls"] += 1
        row = {"key": key, "id": rec["id"], "kind": kind, "phase": phase, "lessons_version": state["version"], **d}
        with DECISIONS.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        have[key] = row
        return d

    sim = Sim(bars, args, decide)
    base = Sim(bars, args, lambda rec, kind, st: {"take": True, "why": "take every eligible signal", "who": "all"})
    for w, wd in enumerate(windows, 1):
        wset = set(wd)
        todo = [r for r in recs if r["id"][:10] in wset]
        before = len(sim.rows)
        new_calls = state["calls"]
        try:
            for r in todo:
                sim.feed(r)
                base.feed(r)
        except LimitHit as e:
            print(f"\nStopped: Claude's usage limit ({e}). Everything judged so far is saved; run the same command "
                  f"again once the limit resets and it carries on from here.")
            return
        rows = sim.rows[before:]
        print(f"  window {w}/{len(windows)} ({wd[0]} to {wd[-1]}): {len(todo)} signals, "
              f"{sum(1 for r in rows if r['status'] != 'ignored')} decisions, {state['calls'] - new_calls} Claude calls.")
        if phase == "train" and state["calls"] > new_calls:
            try:
                if review(rows, by_id, bars, state["les"], state["version"] + 1, args):
                    state["version"] += 1
                    state["les"] = lessons()
                    print(f"    lessons rewritten -> version {state['version']}")
            except LimitHit as e:
                print(f"\nStopped before this window's review: Claude's usage limit ({e}). Run the same command again "
                      f"once it resets.")
                return
    sim.finish()
    base.finish()
    print(f"\n{phase.upper()} {args.start} to {args.end}, {state['calls']} Claude calls this run.")
    print(f"  Claude:              {summary(sim.positions)}")
    print(f"  Every eligible signal: {summary(base.positions)}")
    var = (f" --variant {args.variant}" if args.variant != "main" else "") + (" --overlap" if args.overlap else "")
    print(f"\nFor the chart, the wins/losses and every call: python tools\\context_loop.py report --html{var} "
          f"--from {args.start} --to {args.end}")


# ------------------------------------------------------------------ report
def replay(args) -> tuple[Sim, Sim, dict, dict]:
    """Claude's run and the take-everything baseline over --from..--to, from the saved decisions (no Claude calls).
    Stops at the first signal Claude hasn't judged yet."""
    have = done()
    recs = attach_index(load_ctx(args.start, args.end), bars := load_bars(args.start, args.end))
    by_id = {r["id"]: r for r in recs}

    class Missing(Exception):
        pass

    def decide(rec, kind, st):
        key = f"{rec['id']}|{kind}"
        if key not in have:
            raise Missing
        return {k: have[key][k] for k in ("take", "why", "who")}
    sim = Sim(bars, args, decide)
    base = Sim(bars, args, lambda rec, kind, st: {"take": True, "why": "take every eligible signal", "who": "all"})
    for r in recs:
        try:
            sim.feed(r)
        except Missing:
            break
        base.feed(r)
    sim.finish()
    base.finish()
    return sim, base, bars, by_id


def report(args) -> None:
    args.start = args.start or "2024-01-01"
    args.end = args.end or "2025-12-31"
    sim, base, bars, by_id = replay(args)
    if not sim.rows:
        sys.exit("Nothing judged in that range yet")
    print(f"{args.start} to {args.end}")
    print(f"  Claude:                {summary(sim.positions)}")
    print(f"  Every eligible signal: {summary(base.positions)}")
    asked = [r for r in sim.rows if r["status"] != "ignored"]
    print(f"  {len(sim.rows)} signals: {len(asked)} decisions ({sum(1 for r in asked if r['take'])} taken), "
          f"{len(sim.rows) - len(asked)} ignored while a position was open")
    if args.html:
        out = html_report(sim, base, bars, by_id, args)
        print(f"  Report: {out}")


def html_report(sim: Sim, base: Sim, bars: dict, by_id: dict, args) -> Path:
    import base64
    import io

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = bars["idx"]
    uk = lambda i: idx[i].tz_convert(UK).strftime("%a %d %b %H:%M")   # noqa: E731
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=110)
    for s_, label, colour in ((sim, "Claude's picks", "#089981"), (base, "Every eligible signal", "#9aa0a6")):
        done_ = sorted((p for p in s_.positions if p["points"] is not None), key=lambda p: p["closed"])
        if not done_:
            continue
        t = [idx[done_[0]["opened"]]] + [idx[p["closed"]] for p in done_]
        y = np.concatenate([[0], np.cumsum([p["points"] for p in done_])])
        ax.step(t, y, where="post", label=f"{label} ({y[-1]:+.1f} pts)", color=colour, lw=2.2 if s_ is sim else 1.5)
    ax.axhline(0, color="#555", lw=0.8)
    ax.set_ylabel("points (1 unit = 1 lot = $100/pt)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    chart = base64.b64encode(buf.getvalue()).decode()

    pos = {p["pid"]: p for p in sim.positions}
    chips = []
    for p in sorted(sim.positions, key=lambda p: p["opened"]):
        if p["points"] is None:
            chips.append(f'<span class="chip open">open</span>')
            continue
        wl = "W" if p["points"] > 0 else "L"
        add = " +add" if len(p["units"]) == 2 else ""
        chips.append(f'<span class="chip {wl}" title="{p["side"]} {uk(p["opened"])}, {p["result"]}">'
                     f'{wl} {p["points"]:+.1f}{add}</span>')

    def esc(x):
        return (str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    trs = []
    for r in sim.rows:
        rec = by_id.get(r["id"])
        if r["status"] == "ignored":
            call, res = "ignored", "—"
        else:
            call = ("TAKE" if r["take"] else "SKIP") + (" (add)" if r["status"] == "add" else "")
            if r["take"]:
                p = pos.get(r.get("pid"))
                res = ("open" if p is None or p["points"] is None else
                       f'{"W" if p["points"] > 0 else "L"} {p["points"]:+.1f} ({p["result"]}, position)')
            else:
                rs, pts = standalone(rec, bars, args)
                res = f"would have: {pts:+.1f} ({rs})"
        cls = ("ign" if r["status"] == "ignored" else "take" if r["take"] else "skip")
        trs.append(f'<tr class="{cls}"><td>{esc(r["time_uk"])}</td><td>{esc(r["side"])}</td>'
                   f'<td>{r["entry"]:.2f}</td><td>{esc(call)}</td><td>{esc(r["why"])}</td><td>{esc(res)}</td></tr>')
    asked = [r for r in sim.rows if r["status"] != "ignored"]
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Signals: Claude's calls {args.start} to {args.end}</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;background:#111;color:#e6e6e6;margin:28px;max-width:1150px}}
h1{{font-size:22px;margin:0 0 4px}} .sub{{color:#9aa0a6;margin-bottom:18px}}
.box{{background:#1b1b1b;border-radius:10px;padding:14px 16px;margin:14px 0}}
.chip{{display:inline-block;padding:3px 8px;margin:3px;border-radius:6px;font-size:13px;font-variant-numeric:tabular-nums}}
.W{{background:#0d3b33;color:#3fd1b0}} .L{{background:#4a1717;color:#ff7b7b}} .open{{background:#333;color:#bbb}}
table{{border-collapse:collapse;width:100%;font-size:13px}} td,th{{padding:6px 8px;border-bottom:1px solid #2a2a2a;vertical-align:top;text-align:left}}
th{{color:#9aa0a6;font-weight:600}} tr.ign td{{color:#666}} tr.skip td:nth-child(4){{color:#ff9f43}} tr.take td:nth-child(4){{color:#3fd1b0}}
img{{width:100%;border-radius:8px;background:#fff}}
</style></head><body>
<h1>Clear Edge signals: Claude's calls</h1>
<div class="sub">{args.start} to {args.end} &middot; stop {args.stop:g} / target {args.target:g} points, one position, one add &middot; {args.cost:g} pts spread per unit</div>
<div class="box"><b>Claude:</b> {summary(sim.positions)}<br><b>Every eligible signal:</b> {summary(base.positions)}<br>
<span class="sub">{len(sim.rows)} signals: {len(asked)} decisions ({sum(1 for r in asked if r['take'])} taken), {len(sim.rows) - len(asked)} ignored while a position was open.</span></div>
<div class="box"><b>P&amp;L</b><br><img src="data:image/png;base64,{chart}"></div>
<div class="box"><b>Wins and losses, in order</b> (points per position, both units)<br>{''.join(chips) or 'none'}</div>
<div class="box"><b>Every signal and Claude's call</b> (UK time; "would have" = one unit from that entry on its own)
<table><tr><th>Time</th><th>Side</th><th>Price</th><th>Call</th><th>Claude's reason</th><th>Result</th></tr>{''.join(trs)}</table></div>
</body></html>"""
    out = (DECISIONS.parent) / f"report_{args.start}_{args.end}.html"
    out.write_text(html, encoding="utf-8")
    return out


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "train", "test", "report"])
    ap.add_argument("--from", dest="start")
    ap.add_argument("--to", dest="end")
    ap.add_argument("--window", type=int, default=10, help="trading days per window (train: lessons updated after each)")
    ap.add_argument("--stop", type=float, default=STOP_PTS)
    ap.add_argument("--target", type=float, default=TARGET_PTS)
    ap.add_argument("--hours", type=float, default=8)
    ap.add_argument("--cost", type=float, default=0.2)
    ap.add_argument("--timeout", type=int, default=150)
    ap.add_argument("--model", default="haiku", help="model for the per-signal calls (haiku is far cheaper on the "
                                                    "usage limit; sonnet / opus for better calls)")
    ap.add_argument("--review-model", default="sonnet", help="model for the lesson rewrite after each window")
    ap.add_argument("--html", action="store_true", help="report: write the P&L chart, wins/losses and every call")
    ap.add_argument("--no-claude", action="store_true")
    ap.add_argument("--variant", default="main", help=f"signal settings: {', '.join(VARIANTS)} (tools/recent.VARIANTS)")
    ap.add_argument("--start-lessons", help="a variant's first run: start from this lessons file "
                                            "(e.g. research/context_loop/lessons/v002.md)")
    ap.add_argument("--overlap", action="store_true", help="judge every signal; taken ones open their own positions "
                                                           "(adds unchanged); own decisions and lessons in .../overlap/")
    args = ap.parse_args()
    set_variant(args.variant, args.start_lessons, args.overlap)
    S = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))
    BASE.mkdir(parents=True, exist_ok=True)
    if args.what == "build":
        build(args, S)
        return 0
    if args.what == "report":
        report(args)
        return 0
    if args.what == "train":
        args.start, args.end = args.start or "2024-01-01", args.end or "2024-12-31"
    else:
        args.start, args.end = args.start or "2025-01-01", args.end or "2025-12-31"
    if args.end >= "2026":
        sys.exit("2026 stays locked")
    run_phase(args, args.what)
    return 0


if __name__ == "__main__":
    sys.exit(main())
