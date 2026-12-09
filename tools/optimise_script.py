"""Every combination of the Clear Edge script's own settings, nothing else on top, scored as fixed trades in R.

  python tools\\optimise_script.py                    # 2022-2024; finalists checked once on 2025
  python tools\\optimise_script.py --per-day 5 25     # the signals-a-day window the ranking keeps

The signal is the script's (BUY: close > EMA, low < previous low, green candle; SELL mirrored; back-to-back signal
candles fire once, as the alert). The grid is the script's inputs, all against each other:

  EMA period                       GRID["ema_period"]
  MA regime filter on/off, length  GRID["regime_len"]   (None = off)
  EMA slope filter on/off          GRID["slope"]        (None = off; else slope EMA length, lookback bars, minimum
                                                         slope rate in points per bar, as the Pine input)
  HTF trend lock on/off            GRID["htf"]          (None = off; else timeframe in minutes, HTF MA length)

Each combination is judged by the same fixed trades (TRADES: stop x ATR(14), target x the stop, closed after 4 hours,
minus the spread), in R per trade after costs. Ranked by the worst year of 2022-2024 (consistency), inside the
signals-a-day window. Only the finalists are run on 2025, once, at the end. 2026 stays locked. Nothing is changed:
config/signals.yaml and the Pine script are updated when Thomas picks.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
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
from signals.clear_edge import atr as rma_atr, ema, htf_ema  # noqa: E402
from optimise_loop import outcome_r  # noqa: E402

GRID = {
    "ema_period": [8, 13, 21, 34, 55],
    "regime_len": [None, 50, 89, 144, 200],
    "slope": [None] + [(sl, sb, r) for sl in (13, 21, 34) for sb in (2, 3, 5, 8)
                       for r in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8)],
    "htf": [None] + [(tf, n) for tf in (15, 30, 60, 240) for n in (21, 50, 89, 200)],
}
TRADES = [(2.0, 1.5), (2.0, 1.0), (3.0, 2.0)]          # (stop x ATR, target : stop); the first ranks
TRAIN_YEARS = (2022, 2023, 2024)


def prev(x: np.ndarray, fill=np.nan) -> np.ndarray:
    return np.concatenate([[fill], x[:-1]])


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-day", type=float, nargs=2, default=[15, 20], metavar=("MIN", "MAX"))
    ap.add_argument("--finalists", type=int, default=10)
    ap.add_argument("--no-2025", action="store_true", help="skip the 2025 check (train only)")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config" / "signals.yaml").read_text(encoding="utf-8"))
    cost = float((cfg.get("optimise") or {}).get("cost_pts", 0.2))
    bars = int((cfg.get("optimise") or {}).get("bars", 80))
    end = datetime(2025, 1, 1) if args.no_2025 else datetime(2026, 1, 1)
    print("Loading 2022-2025 (2026 stays locked)..." if not args.no_2025 else "Loading 2022-2024...")
    df = data.load(datetime(2021, 12, 15), end)
    df = df[df.index < pd.Timestamp("2026-01-01", tz="UTC")]
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    A = rma_atr(h, l, c, 14)
    R = {t: outcome_r(df, A, {"stop_atr": t[0], "rr": t[1], "bars": bars, "cost_pts": cost}) for t in TRADES}
    idx = df.index
    year = np.asarray(idx.year)
    day = np.asarray(idx.tz_convert("America/New_York").date)
    ok = np.ones(len(df), bool)
    ok[:400] = False
    for rl, rs in R.values():
        ok &= ~np.isnan(rl) & ~np.isnan(rs)
    train = ok & (year >= 2022) & (year <= 2024)
    valid = ok & (year == 2025)
    days = {"train": len(np.unique(day[train])), "valid": max(1, len(np.unique(day[valid])))}
    ydays = {y: len(np.unique(day[train & (year == y)])) for y in TRAIN_YEARS}

    t0 = time.time()
    E = {}
    def e_(n):                                                   # noqa: E306
        if n not in E:
            E[n] = ema(c, n)
        return E[n]
    pl, ph = prev(l), prev(h)
    raw = {n: ((c > e_(n)) & (l < pl) & (c > o), (c < e_(n)) & (h > ph) & (c < o)) for n in GRID["ema_period"]}
    one = np.ones(len(df), bool)
    reg = {n: ((c > e_(n)), (c < e_(n))) if n else (one, one) for n in GRID["regime_len"]}
    slp = {}
    for s in GRID["slope"]:
        if s is None:
            slp[s] = (one, one)
            continue
        sl, sb, r = s
        se = e_(sl)
        rate = (se - np.concatenate([[np.nan] * sb, se[:-sb]])) / sb
        slp[s] = (rate > r, rate < -r)
    htf = {}
    for s in GRID["htf"]:
        if s is None:
            htf[s] = (one, one)
            continue
        he = htf_ema(df, *s)
        htf[s] = (c > he, c < he)
    print(f"{len(df):,} candles; building blocks took {time.time() - t0:.0f}s")

    def score(b: np.ndarray, s: np.ndarray, part: np.ndarray, nd: int, by_year: bool) -> dict | None:
        b, s = b & part, s & part
        ib, is_ = np.flatnonzero(b), np.flatnonzero(s)
        n = len(ib) + len(is_)
        if n < 100:
            return None
        out = {"per_day": round(n / nd, 2), "long_share": round(len(ib) / n, 2)}
        yy = np.concatenate([year[ib], year[is_]])
        for k, t in enumerate(TRADES):
            rl, rs = R[t]
            v = np.concatenate([rl[ib], rs[is_]])
            tag = f"{t[0]:g}atr_{t[1]:g}to1"
            out[f"exp_{tag}"] = round(float(v.mean()), 4)
            out[f"win_{tag}"] = round(float((v > 0).mean()), 3)
            if by_year:
                ys = [float(v[yy == y].mean()) if (yy == y).sum() >= 30 else -9 for y in TRAIN_YEARS]
                out[f"worst_{tag}"] = round(min(ys), 4)
                if k == 0:
                    for y, val in zip(TRAIN_YEARS, ys):
                        out[f"{y}_{tag}"] = round(val, 4)
                        out[f"{y}_per_day"] = round(int((yy == y).sum()) / ydays[y], 1)
        return out

    combos = list(itertools.product(*GRID.values()))
    print(f"{len(combos):,} combinations x {len(TRADES)} trades...")
    rows = []
    t0 = time.time()
    for k, (ep, rg, sp, hf) in enumerate(combos, 1):
        b = raw[ep][0] & reg[rg][0] & slp[sp][0] & htf[hf][0]
        s = raw[ep][1] & reg[rg][1] & slp[sp][1] & htf[hf][1]
        b, s = b & ~prev(b, False), s & ~prev(s, False)
        r = score(b, s, train, days["train"], True)
        if r:
            rows.append({"ema_period": ep, "regime": rg or "off",
                         "slope_ema": sp[0] if sp else "off", "slope_bars": sp[1] if sp else "-",
                         "slope_min_pts": sp[2] if sp else "-",
                         "htf_tf": hf[0] if hf else "off", "htf_len": hf[1] if hf else "-", **r,
                         "_key": (ep, rg, sp, hf)})
        if k % 2000 == 0:
            el = time.time() - t0
            print(f"  {k:,}/{len(combos):,}  ({el / k * (len(combos) - k) / 60:.0f} min left)")
    tb = pd.DataFrame(rows)
    main_t = f"{TRADES[0][0]:g}atr_{TRADES[0][1]:g}to1"
    lo, hi = args.per_day
    win = tb[(tb.per_day >= lo) & (tb.per_day <= hi)].sort_values([f"worst_{main_t}", f"exp_{main_t}"], ascending=False)
    out = ROOT / "output" / f"optimise_script_full_{datetime.now():%Y%m%d_%H%M}.csv"
    tb.drop(columns="_key").sort_values(f"worst_{main_t}", ascending=False).to_csv(out, index=False)
    pd.set_option("display.width", 280)
    pd.set_option("display.max_columns", 40)
    cols = ["ema_period", "regime", "slope_ema", "slope_bars", "slope_min_pts", "htf_tf", "htf_len", "per_day",
            f"win_{main_t}", f"exp_{main_t}", f"worst_{main_t}"] + [f"{y}_{main_t}" for y in TRAIN_YEARS] + \
           [f"exp_{t[0]:g}atr_{t[1]:g}to1" for t in TRADES[1:]]
    cur = tb[tb._key.apply(lambda x: x == (21, 89, (21, 3, 0.3), None))]
    if len(cur):
        print("\nThe script's own defaults (EMA 21, regime 89, slope 21/3 bars/0.3, no HTF), 2022-2024:")
        print(cur[cols].to_string(index=False))
    print(f"\nBest {lo:g}-{hi:g} signals a day, by worst year at {TRADES[0][0]:g} ATR stop, {TRADES[0][1]:g}:1 "
          f"(2022-2024, after {cost:g} pts spread):")
    print(win[cols].head(20).to_string(index=False) if len(win) else "  none in that window")
    for a_, b_ in ((2, 8), (8, 15), (20, 40)):
        w2 = tb[(tb.per_day >= a_) & (tb.per_day < b_)].sort_values(f"worst_{main_t}", ascending=False)
        if len(w2):
            print(f"\nBest with {a_}-{b_} a day:")
            print(w2[cols].head(5).to_string(index=False))
    if not args.no_2025 and len(win):
        fin = win.head(args.finalists)
        res = []
        for _, r in fin.iterrows():
            ep, rg, sp, hf = r["_key"]
            b = raw[ep][0] & reg[rg][0] & slp[sp][0] & htf[hf][0]
            s = raw[ep][1] & reg[rg][1] & slp[sp][1] & htf[hf][1]
            b, s = b & ~prev(b, False), s & ~prev(s, False)
            v = score(b, s, valid, days["valid"], False) or {}
            res.append({**{k: r[k] for k in cols[:7]}, "train_worst": r[f"worst_{main_t}"],
                        "2025_per_day": v.get("per_day"), "2025_win": v.get(f"win_{main_t}"),
                        "2025_exp": v.get(f"exp_{main_t}"),
                        **{f"2025_exp_{t[0]:g}atr_{t[1]:g}to1": v.get(f"exp_{t[0]:g}atr_{t[1]:g}to1") for t in TRADES[1:]}})
        print("\nFinalists, checked once on 2025:\n" + pd.DataFrame(res).to_string(index=False))
        pd.DataFrame(res).to_csv(out.with_name(out.stem + "_2025.csv"), index=False)
    print(f"\nEvery combination: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
