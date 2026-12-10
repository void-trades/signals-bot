"""Claude's context filter for the Clear Edge signals, trained in a loop that improves itself.

  python tools\\context_loop.py build                       # context facts for every signal (once, a few minutes)
  python tools\\context_loop.py train                       # 2024: Claude judges, then reviews each window, lessons improve
  python tools\\context_loop.py test                        # 2025 with the lessons frozen: the honest score
  python tools\\context_loop.py report                      # taken vs all vs skipped, so far
  python tools\\context_loop.py train --from 2023-01-01 --to 2023-12-31     # more training (carries the lessons on)

Signals: the Clear Edge script with the chosen settings (tools/recent.CHOSEN), nothing on top. Every signal is the same
trade: stop --stop / target --target points, closed after --hours, minus the spread.

What Claude sees for a signal (all known at the signal candle's close, nothing after it):
  - the day so far (trading day from 18:00 ET): open, high, low, range, the average daily range of the last 10 days,
    the projected day high/low (today's low + that average, today's high - it), the room left to the projection in the
    trade's direction, where the entry sits in the day's range, the previous day's high and low;
  - the session so far (the recap bot's sessions): open, high, low, range, minutes in, the recap bot's session range
    projections and the room left to them;
  - the run: how long price has been on this side of the 34 EMA and of the 4-hour 89 EMA, how far it has run since, and
    how far it has pulled back from the run's extreme;
  - the session pools (the recap bot's pool book): the nearest pool against the trade, the nearest behind it, and the
    bigger pools standing.

The loop (train): signals are judged in chronological windows of --window trading days (4 at a time, in parallel).
After each window Claude is shown its own calls with the results, and rewrites its lessons (vault/ContextLessons.md;
every version kept in research/context_loop/lessons/). The next window is judged with the new lessons. Test: the same,
with the lessons frozen. The measure: does skipping remove more losing trades (points) than winning ones?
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
from recent import CHOSEN, STOP_PTS, TARGET_PTS, play  # noqa: E402

BASE = ROOT / "research" / "context_loop"
CTX = BASE / "contexts"
DECISIONS = BASE / "decisions.jsonl"
LESSONS = ROOT / "vault" / "ContextLessons.md"
VERSIONS = BASE / "lessons"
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
    b, s = det.alerts(CHOSEN)
    e34 = ema(c, CHOSEN["ema_period"])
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
    for m in pd.period_range("2022-01", "2025-12", freq="M"):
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


def judge_prompt(fact: dict, les: str, stop: float, target: float, hours: float) -> str:
    return (
        "You filter live trading signals on XAUUSD (gold, 3-minute candles) for RogueTrader's VIP channel. A Clear Edge "
        "signal (a trend pullback entry) has just fired on the close of the latest candle. Every signal is the same "
        f"trade: entry at that close, stop {stop:g} points, target {target:g} points, closed after {hours:g} hours if "
        "neither is hit. Decide whether to take it. Skipping a trade that would have won costs as much as taking one "
        "that loses, so skip only when the context gives a concrete reason.\n\n"
        f"Your lessons so far:\n{les}\n\n"
        f"The signal and the market context at its close (nothing after it is known):\n{json.dumps(fact, indent=1)}\n\n"
        'Reply with JSON only: {"take": true|false, "why": "one short sentence naming the deciding fact"}')


class LimitHit(Exception):
    pass


def limit_reached(why: str) -> bool:
    w = (why or "").lower()
    return "limit" in w


def judge(rec: dict, les: str, args) -> dict:
    if args.no_claude:
        return {"take": True, "why": "no Claude (test run): take everything", "who": "script"}
    text, why = run_claude(judge_prompt(rec["fact"], les, args.stop, args.target, args.hours), None, args.timeout,
                           model=args.model)
    if not text and limit_reached(why):
        raise LimitHit(why)                 # 9 Dec: the run carried on "taking by default" for 3,267 signals
    if text:
        try:
            j = json.loads(text[text.find("{"): text.rfind("}") + 1])
            return {"take": bool(j.get("take", True)), "why": str(j.get("why", ""))[:240], "who": "claude"}
        except json.JSONDecodeError:
            pass
    return {"take": True, "why": f"(no decision: {why}) taken by default", "who": "default"}


def review(window: list[dict], les: str, version: int, args) -> str | None:
    """Claude sees its calls in the window with the results and rewrites its lessons."""
    if args.no_claude:
        return None
    lines = []
    for r in window:
        f, oc = r["fact"], r["_outcome"]
        brief = {"signal": f"{f['signal']['side']} {f['signal']['time_uk']}",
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
                 "result": f"{oc['result']} {oc['points']:+.1f} pts"}
        lines.append(json.dumps(brief))
    st = stats(window)
    prompt = (
        "You are improving your own filter for gold (XAUUSD 3-minute) Clear Edge signals. Each signal is a fixed trade "
        f"(stop {args.stop:g} pts, target {args.target:g} pts, {args.hours:g} h limit). Below are your calls over the "
        "last window and what each trade actually did (you could not see the results when you judged).\n\n"
        f"The window: {st['n']} signals. Taking all: {st['all_pts']:+.1f} pts. Your takes: {st['taken']} "
        f"({st['taken_pts']:+.1f} pts). Your skips: {st['skipped']} ({st['skipped_pts']:+.1f} pts; "
        f"{st['skipped_winners']} winners and {st['skipped_losers']} losers skipped).\n\n"
        f"Your lessons used in this window:\n{les}\n\n"
        "Your calls and the results:\n" + "\n".join(lines) + "\n\n"
        "Rewrite your lessons so that future calls skip more losers and fewer winners. Keep lessons that worked, drop "
        "or narrow ones that skipped winners, add new ones only where several trades show the same pattern (one trade "
        "is noise). Each lesson must use facts you are given at the signal close (day, session, projections, run, "
        "pools), with numbers where they help. No dates or specific prices. At most 25 short bullet points. Remember "
        "that taking is the default: a skip needs a reason.\n\n"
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


# ------------------------------------------------------------------ scoring
def stats(rows: list[dict]) -> dict:
    pts = np.array([r["_outcome"]["points"] for r in rows if r["_outcome"]["result"] != "open"])
    tk = np.array([r["take"] for r in rows if r["_outcome"]["result"] != "open"], bool)
    n = len(pts)
    win = pts > 0
    return {"n": n, "all_pts": float(pts.sum()), "all_per": float(pts.mean()) if n else 0.0,
            "all_win": float(win.mean()) if n else 0.0,
            "taken": int(tk.sum()), "taken_pts": float(pts[tk].sum()), "taken_per": float(pts[tk].mean()) if tk.any() else 0.0,
            "taken_win": float(win[tk].mean()) if tk.any() else 0.0,
            "skipped": int((~tk).sum()), "skipped_pts": float(pts[~tk].sum()),
            "skipped_winners": int((win & ~tk).sum()), "skipped_losers": int((~win & ~tk).sum()),
            "skipped_winner_pts": float(pts[win & ~tk].sum()), "skipped_loser_pts": float(pts[~win & ~tk].sum())}


def say(st: dict, label: str) -> str:
    verdict = ("removed more losing points than winning" if st["skipped_pts"] < 0 else
               "removed more winning points than losing" if st["skipped_pts"] > 0 else "no effect")
    return (f"{label}: {st['n']} signals. All: {st['all_pts']:+.0f} pts ({st['all_per']:+.2f}/trade, "
            f"{100 * st['all_win']:.0f}% win). Claude took {st['taken']}: {st['taken_pts']:+.0f} pts "
            f"({st['taken_per']:+.2f}/trade, {100 * st['taken_win']:.0f}% win). Skipped {st['skipped']}: "
            f"{st['skipped_winners']} winners ({st['skipped_winner_pts']:+.0f} pts) and {st['skipped_losers']} losers "
            f"({st['skipped_loser_pts']:+.0f} pts) -> the filter {verdict} ({-st['skipped_pts']:+.0f} pts vs taking all).")


def done_ids() -> dict:
    if not DECISIONS.exists():
        return {}
    return {d["id"]: d for d in map(json.loads, DECISIONS.read_text(encoding="utf-8").splitlines())}


def run_phase(args, phase: str) -> None:
    recs = load_ctx(args.start, args.end)
    if not recs:
        sys.exit("No context facts for those dates: run `build` first")
    have = done_ids()
    days = sorted({r["id"][:10] for r in recs})
    windows = [days[k:k + args.window] for k in range(0, len(days), args.window)]
    version = len(list(VERSIONS.glob("v*.md"))) if VERSIONS.exists() else 0
    print(f"{phase}: {len(recs)} signals, {len(windows)} windows of {args.window} trading days. "
          f"Lessons version {version} ({'frozen' if phase == 'test' else 'updated after each window'}).")
    allrows = []
    for w, wd in enumerate(windows, 1):
        wset = set(wd)
        todo = [r for r in recs if r["id"][:10] in wset]
        les = lessons()
        new = [r for r in todo if r["id"] not in have]
        if new:
            stopped = None

            def one(r):
                nonlocal stopped
                if stopped:
                    return None
                try:
                    return judge(r, les, args)
                except LimitHit as e:
                    stopped = str(e)
                    return None
            with ThreadPoolExecutor(args.parallel) as ex:
                calls = list(ex.map(one, new))
            with DECISIONS.open("a", encoding="utf-8") as f:
                for r, d in zip(new, calls):
                    if d is None:
                        continue                 # not judged: left for the next run
                    row = {"id": r["id"], "phase": phase, "lessons_version": version, **d, "_outcome": r["_outcome"]}
                    f.write(json.dumps(row) + "\n")
                    have[r["id"]] = row
            if stopped:
                print(f"\nStopped: Claude's usage limit ({stopped}). Everything judged so far is saved; run the same "
                      f"command again once the limit resets and it carries on from here.")
                return
        rows = [{**r, **{k: have[r["id"]][k] for k in ("take", "why")}} for r in todo]
        allrows += rows
        st = stats(rows)
        print(say(st, f"  window {w}/{len(windows)} ({wd[0]} to {wd[-1]})"))
        if phase == "train" and new and w < len(windows) + 1:
            try:
                ok = review(rows, les, version + 1, args)
            except LimitHit as e:
                print(f"\nStopped before this window's review: Claude's usage limit ({e}). Run the same command again "
                      f"once it resets.")
                return
            if ok:
                version += 1
                print(f"    lessons rewritten -> version {version}")
    print("\n" + say(stats(allrows), f"{phase.upper()} {args.start} to {args.end}"))


def report(args) -> None:
    have = list(done_ids().values())
    if not have:
        sys.exit("Nothing judged yet")
    ctx = {r["id"]: r for r in load_ctx("2022-01-01", "2025-12-31")}
    for phase in ("train", "test"):
        rows = [{**ctx[d["id"]], **d} for d in have if d["phase"] == phase and d["id"] in ctx]
        if not rows:
            continue
        print(say(stats(rows), phase.upper()))
        by = pd.DataFrame([{"v": r["lessons_version"], "take": bool(r["take"]), "pts": r["_outcome"]["points"]} for r in rows
                           if r["_outcome"]["result"] != "open"])
        g = by.groupby(pd.cut(by.v, bins=min(6, by.v.nunique()) or 1))
        if phase == "train" and by.v.nunique() > 1:
            print("  As the lessons developed (skipped points: negative = the skips were losers, good):")
            for k, x in g:
                if len(x):
                    print(f"    lessons {k}: {len(x)} signals, skipped {int((~x['take']).sum())}, skipped points "
                          f"{x[~x['take']].pts.sum():+.0f}, taken {x[x['take']].pts.mean():+.2f}/trade vs all "
                          f"{x.pts.mean():+.2f}")


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "train", "test", "report"])
    ap.add_argument("--from", dest="start")
    ap.add_argument("--to", dest="end")
    ap.add_argument("--window", type=int, default=10, help="trading days per window (train: lessons updated after each)")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--stop", type=float, default=STOP_PTS)
    ap.add_argument("--target", type=float, default=TARGET_PTS)
    ap.add_argument("--hours", type=float, default=8)
    ap.add_argument("--cost", type=float, default=0.2)
    ap.add_argument("--timeout", type=int, default=150)
    ap.add_argument("--model", default="haiku", help="model for the per-signal calls (haiku is far cheaper on the "
                                                    "usage limit; sonnet / opus for better calls)")
    ap.add_argument("--review-model", default="sonnet", help="model for the lesson rewrite after each window")
    ap.add_argument("--no-claude", action="store_true")
    args = ap.parse_args()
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
