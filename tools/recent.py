"""How the signals would have done over a recent stretch, with fixed point stops and targets.

  python tools\\recent.py                                  # the last 30 days, the chosen settings below
  python tools\\recent.py --days 14
  python tools\\recent.py --from 2026-11-09 --to 2026-12-09 --stop 10 --target 20

The settings are the Clear Edge script's own (nothing on top). Entry at the signal candle's close; stop and target in
points; closed at the close after --hours if neither is hit; a candle touching both counts as the stop; minus the
spread. Trades still open at the end of the data are shown as open. Random entries (a trade at every candle, same
rules, same long/short mix) are shown for comparison. Writes output/recent_<from>_<to>.csv.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from signals import data  # noqa: E402
from signals.detect import DEFAULT, Detector  # noqa: E402

# Thomas, 10 Dec: EMA 34, regime EMA 72 with the candle's open AND close on the right side, slope EMA 13 over 8 bars
# at 0.2 points a bar, no HTF lock; traded with a 15-point stop and a 40-point target.
# (Before: regime 200, HTF lock 240-min 89 EMA, 10 / 20.)
CHOSEN = {**DEFAULT, "trigger": "pullback", "ema_period": 34, "regime_len": 72, "regime_open": True, "slope_len": 13,
          "slope_bars": 8, "slope_pts": 0.2, "slope_atr": None, "htf_minutes": None}
# Variants for comparisons (tools/context_loop.py --variant): same settings, one change each
VARIANTS = {"main": CHOSEN,
            "slope01": {**CHOSEN, "slope_pts": 0.1}}     # slope minimum 0.1 instead of 0.2: about twice the signals
STOP_PTS, TARGET_PTS = 10.0, 20.0     # Thomas, 10 Dec: 10 / 20 with one add (tools/context_loop.py)


def play(H, L, C, i, side, stop, target, bars):
    """(result, exit index, points) for one trade from candle i's close."""
    e = C[i]
    for k in range(i + 1, min(i + 1 + bars, len(C))):
        if side == "long":
            if L[k] <= e - stop:
                return "stop", k, -stop
            if H[k] >= e + target:
                return "target", k, target
        else:
            if H[k] >= e + stop:
                return "stop", k, -stop
            if L[k] <= e - target:
                return "target", k, target
    if i + bars < len(C):
        k = i + bars
        return "time", k, (C[k] - e) if side == "long" else (e - C[k])
    return "open", len(C) - 1, (C[-1] - e) if side == "long" else (e - C[-1])


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--from", dest="start")
    ap.add_argument("--to", dest="end")
    ap.add_argument("--stop", type=float, default=STOP_PTS)
    ap.add_argument("--target", type=float, default=TARGET_PTS)
    ap.add_argument("--hours", type=float, default=8)
    ap.add_argument("--cost", type=float, default=0.2)
    args = ap.parse_args()
    now = datetime.now(timezone.utc)
    d1 = pd.Timestamp(args.end, tz="UTC") + pd.Timedelta(days=1) if args.end else pd.Timestamp(now)
    d0 = pd.Timestamp(args.start, tz="UTC") if args.start else d1 - pd.Timedelta(days=args.days)
    df = data.load((d0 - pd.Timedelta(days=40)).to_pydatetime(), min(d1, pd.Timestamp(now)).to_pydatetime())
    det = Detector(df)
    b, s = det.alerts(CHOSEN)
    inside = np.asarray((df.index >= d0) & (df.index < d1))
    H, L, C = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    bars = int(args.hours * 20)
    rows = []
    for i in np.flatnonzero((b | s) & inside):
        side = "long" if b[i] else "short"
        res, k, pts = play(H, L, C, i, side, args.stop, args.target, bars)
        rows.append({"time_uk": df.index[i].tz_convert("Europe/London").strftime("%a %d %b %H:%M"), "side": side,
                     "entry": round(C[i], 2), "result": res,
                     "exit_uk": df.index[k].tz_convert("Europe/London").strftime("%a %d %b %H:%M"),
                     "points": round(pts - args.cost, 2)})
    tb = pd.DataFrame(rows)
    out = ROOT / "output" / f"recent_{d0:%Y-%m-%d}_{(d1 - pd.Timedelta(days=1)):%Y-%m-%d}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tb.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)
    print(f"Clear Edge: EMA 34, regime 72 (open and close), slope EMA 13 / 8 bars / 0.2 pts, no HTF lock. Stop {args.stop:g}, "
          f"target {args.target:g} points, closed after {args.hours:g} h, {args.cost:g} pts spread.")
    print(f"{d0:%d %b %Y} to {(d1 - pd.Timedelta(days=1)):%d %b %Y}\n")
    if tb.empty:
        print("No signals.")
        return 0
    print(tb.to_string(index=False))
    done = tb[tb.result != "open"]
    days = len(np.unique(df.index[inside].tz_convert("America/New_York").date))
    wins = (done.points > 0).sum()
    print(f"\n{len(tb)} signals ({len(tb) / max(days, 1):.1f} a day; {(tb.side == 'long').mean():.0%} long). "
          f"Closed: {len(done)} — targets {(done.result == 'target').sum()}, stops {(done.result == 'stop').sum()}, "
          f"time exits {(done.result == 'time').sum()}. Still open: {len(tb) - len(done)}.")
    if len(done):
        print(f"Win rate {wins / len(done):.0%}. Total {done.points.sum():+.1f} points, {done.points.mean():+.2f} per trade "
              f"({done.points.mean() / args.stop:+.3f} R).")
    # random entries: a trade at every candle in the window, same rules, same long/short mix
    idx = np.flatnonzero(inside)[:: 5]                                   # every 5th candle (speed)
    rl = [play(H, L, C, i, "long", args.stop, args.target, bars) for i in idx]
    rs = [play(H, L, C, i, "short", args.stop, args.target, bars) for i in idx]
    pl = np.mean([p for r, _, p in rl if r != "open"]) - args.cost
    ps = np.mean([p for r, _, p in rs if r != "open"]) - args.cost
    sh = (tb.side == "long").mean()
    print(f"Random entries over the same days: longs {pl:+.2f}, shorts {ps:+.2f} points per trade; with the signals' "
          f"long/short mix {sh * pl + (1 - sh) * ps:+.2f}.")
    by_wk = done.assign(week=pd.to_datetime(done.time_uk.str[4:10] + f" {d0.year}", format="%d %b %Y").dt.strftime("%d %b"))
    print("\nBy week (week starting / trades / points):")
    for w, g in by_wk.groupby(pd.to_datetime(by_wk.time_uk.str[4:10] + f" {d0.year}", format="%d %b %Y").dt.to_period("W")):
        print(f"  {w.start_time:%d %b}: {len(g)} trades, {g.points.sum():+.1f} pts")
    print(f"\nEvery trade: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
