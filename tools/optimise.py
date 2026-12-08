"""Stops and targets for the signals, optimised on the training years (2022-2025; 2026 held out).

  python tools\\optimise.py --from 2022-01-03 --to 2025-12-31 --signals labels     # the signals Thomas took
  python tools\\optimise.py --from 2022-01-03 --to 2025-12-31 --signals all        # every script signal
  python tools\\optimise.py ... --test                                              # the held-out 2026 check

Stop and target are multiples of the 3-minute ATR(14) at the signal candle; entry is the candle's close. Each pair
on the grid is played on every signal (a candle reaching both counts as the stop; out at max_hours), and the table
shows trades, win rate, average and total points, the worst run of points (drawdown) and the split by session.
Nothing is changed: the best rows are suggestions for config/signals.yaml (Thomas decides).
--test runs only the settings in config/signals.yaml on 2026, once training and optimisation are finished.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from recap.geometry import atr  # noqa: E402
from signals import data  # noqa: E402
from signals.clear_edge import Params, signals as find_signals  # noqa: E402

STOPS = [0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
TARGETS = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]


def paths(df: pd.DataFrame, sig: pd.DataFrame, max_hours: float) -> list[dict]:
    """Per signal: running best move for and against it, in ATRs, over the candles after it."""
    H, L, C = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    A = np.asarray(atr(df, 14), dtype=float)
    out = []
    for r in sig.itertuples():
        i = int(r.i)
        end = int(df.index.searchsorted(df.index[i] + pd.Timedelta(hours=max_hours), side="right"))
        if end <= i + 1 or A[i] <= 0:
            continue
        buy = r.side == "buy"
        h, l = H[i + 1:end], L[i + 1:end]
        fav = np.maximum.accumulate((h - r.entry) if buy else (r.entry - l)) / A[i]
        adv = np.maximum.accumulate((r.entry - l) if buy else (h - r.entry)) / A[i]
        last = ((C[end - 1] - r.entry) if buy else (r.entry - C[end - 1])) / A[i]
        out.append({"time": r.time, "side": r.side, "atr": A[i], "fav": fav, "adv": adv, "last": last,
                    "session": session_of(r.time)})
    return out


def session_of(t: pd.Timestamp) -> str:
    m = t.tz_convert("America/New_York")
    hm = m.hour * 60 + m.minute
    return "Asia" if hm >= 18 * 60 or hm < 2 * 60 else "London" if hm < 8 * 60 + 30 else "New York"


def result(p: dict, s: float, t: float) -> float:
    """Points for stop s / target t (ATR multiples)."""
    ia = int(np.searchsorted(p["adv"], s, side="left"))
    it = int(np.searchsorted(p["fav"], t, side="left"))
    if ia >= len(p["adv"]) and it >= len(p["fav"]):
        return p["last"] * p["atr"]                          # neither: out at max_hours
    if ia <= it:
        return -s * p["atr"]                                 # the stop first (or the same candle)
    return t * p["atr"]


def table(ps: list[dict]) -> pd.DataFrame:
    rows = []
    for s in STOPS:
        for t in TARGETS:
            pts = np.array([result(p, s, t) for p in ps])
            if not len(pts):
                continue
            eq = np.cumsum(pts)
            dd = float((np.maximum.accumulate(eq) - eq).max())
            by = {k: round(float(pts[[p["session"] == k for p in ps]].sum()), 1) for k in ("Asia", "London", "New York")}
            rows.append({"stop_atr": s, "target_atr": t, "trades": len(pts), "win_rate": round(float((pts > 0).mean()), 3),
                         "avg_pts": round(float(pts.mean()), 2), "total_pts": round(float(pts.sum()), 1),
                         "max_drawdown_pts": round(dd, 1), **{f"{k}_pts": v for k, v in by.items()}})
    return pd.DataFrame(rows).sort_values("total_pts", ascending=False)


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--to", dest="end", required=True)
    ap.add_argument("--signals", choices=["labels", "all"], default="labels")
    ap.add_argument("--test", action="store_true", help="2026, the settings in config/signals.yaml only")
    ap.add_argument("--tv", help="a TradingView export instead of OANDA (offline check)")
    args = ap.parse_args()
    c = yaml.safe_load((ROOT / "config" / "signals.yaml").read_text(encoding="utf-8"))
    P = Params(**{k: v for k, v in (c.get("clear_edge") or {}).items() if k in Params().to_dict()})
    d0, d1 = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if not args.tv and not args.test and d1.year >= 2026:
        ap.error("2026 is held out: optimise on 2022-2025 (use --test for the final check)")
    taken = None
    if args.signals == "labels":
        lab = ROOT / "research" / "signals" / "labels.jsonl"
        rows = [json.loads(x) for x in lab.read_text(encoding="utf-8").splitlines() if x.strip()] if lab.exists() else []
        taken = {r["id"] for r in rows if r["take"]}
        print(f"{len(taken)} signals you took in the labels")
    ps: list = []
    m = date(d0.year, d0.month, 1)
    tv = data.from_tradingview(args.tv) if args.tv else None
    while m <= d1:
        nxt = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
        a_ = pd.Timestamp(m, tz="UTC") - pd.Timedelta(days=5)
        b_ = pd.Timestamp(nxt, tz="UTC") + pd.Timedelta(days=1)
        df = tv[(tv.index >= a_) & (tv.index < b_)] if tv is not None else data.load(a_.to_pydatetime(), b_.to_pydatetime())
        if len(df) > 500:
            sig = find_signals(df, P)
            sig = sig[(sig.time >= pd.Timestamp(max(m, d0), tz="UTC")) &
                      (sig.time < pd.Timestamp(min(nxt, d1 + timedelta(days=1)), tz="UTC"))]
            if taken is not None:
                sig = sig[[f"{t.isoformat()}|{s}" in taken for t, s in zip(sig.time, sig.side)]]
            ps += paths(df, sig, c["trade"]["max_hours"])
        print(f"  {m:%Y-%m}: {len(ps)} signals so far")
        m = nxt
    if not ps:
        print("No signals.")
        return 1
    if args.test:
        s, t = c["trade"]["stop_atr"], c["trade"]["targets_atr"][-1]
        pts = np.array([result(p, s, t) for p in ps])
        print(f"2026 test, stop {s} / target {t} ATR: {len(pts)} trades, win rate {100 * (pts > 0).mean():.0f}%, "
              f"total {pts.sum():+.1f} pts, average {pts.mean():+.2f}")
        return 0
    tb = table(ps)
    out = ROOT / "output" / f"optimise_{args.signals}_{d0}_{d1}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tb.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(tb.head(15).to_string(index=False))
    print(f"\nFull table: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
