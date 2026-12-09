"""Every combination of the Clear Edge script's own settings x every fixed stop / target in POINTS (no ATR).

  python tools\\optimise_points.py --no-2025          # 2022-2024 only
  python tools\\optimise_points.py                    # finalists checked once on 2025
  python tools\\optimise_points.py --per-day 3 25

The signal is the script's, unchanged (BUY: close > EMA, low < previous low, green candle; SELL mirrored; back-to-back
signal candles fire once). The settings grid is the same as tools/optimise_script.py. Every combination is traded
with every stop in STOPS and target in TARGETS (points from the entry, both fixed), entry at the signal close, closed
at the close after `trade.max_hours` if neither is hit, a candle touching both counts as the stop, minus the spread.
Results in points per trade and in R (points / stop). Ranked by the worst year of 2022-2024 in R.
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
from signals.clear_edge import ema, htf_ema  # noqa: E402
from optimise_loop import outcome_r  # noqa: E402
from optimise_script import GRID  # noqa: E402

STOPS = [2, 3, 5, 8, 10, 15]
TARGETS = [1, 2, 3, 5, 8, 10, 15, 20]
TRAIN_YEARS = (2022, 2023, 2024)


def prev(x, fill=np.nan):
    return np.concatenate([[fill], x[:-1]])


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-day", type=float, nargs=2, default=[3, 25], metavar=("MIN", "MAX"))
    ap.add_argument("--finalists", type=int, default=10)
    ap.add_argument("--no-2025", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config" / "signals.yaml").read_text(encoding="utf-8"))
    cost = float((cfg.get("optimise") or {}).get("cost_pts", 0.2))
    hours = float((cfg.get("trade") or {}).get("max_hours", 8))
    bars = int(hours * 20)
    df = data.load(datetime(2021, 12, 15), datetime(2025, 1, 1) if args.no_2025 else datetime(2026, 1, 1))
    df = df[df.index < pd.Timestamp("2026-01-01", tz="UTC")]
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    N = len(df)
    trades = [(s, t) for s in STOPS for t in TARGETS]
    t0 = time.time()
    RL = np.empty((len(trades), N), np.float32)
    RS = np.empty((len(trades), N), np.float32)
    ones = np.ones(N)
    for k, (s, t) in enumerate(trades):
        rl, rs = outcome_r(df, ones * s, {"stop_atr": 1.0, "rr": t / s, "bars": bars, "cost_pts": cost})
        RL[k], RS[k] = rl, rs
    print(f"{N:,} candles; {len(trades)} stop/target pairs worked out in {time.time() - t0:.0f}s "
          f"(trades closed after {hours:g} hours, {cost:g} pts spread)")
    year = np.asarray(df.index.year)
    day = np.asarray(df.index.tz_convert("America/New_York").date)
    ok = np.ones(N, bool)
    ok[:400] = False
    ok &= ~np.isnan(RL).any(0) & ~np.isnan(RS).any(0)
    train = ok & (year >= 2022) & (year <= 2024)
    valid = ok & (year == 2025)
    nd_tr = len(np.unique(day[train]))
    nd_va = max(1, len(np.unique(day[valid])))
    yidx = {y: k for k, y in enumerate(TRAIN_YEARS)}

    E = {}
    def e_(n):                                                   # noqa: E306
        if n not in E:
            E[n] = ema(c, n)
        return E[n]
    pl, ph = prev(l), prev(h)
    one = np.ones(N, bool)
    raw = {n: ((c > e_(n)) & (l < pl) & (c > o), (c < e_(n)) & (h > ph) & (c < o)) for n in GRID["ema_period"]}
    reg = {n: ((c > e_(n)), (c < e_(n))) if n else (one, one) for n in GRID["regime_len"]}
    slp = {}
    for sp in GRID["slope"]:
        if sp is None:
            slp[sp] = (one, one)
            continue
        sl, sb, r = sp
        se = e_(sl)
        rate = (se - np.concatenate([[np.nan] * sb, se[:-sb]])) / sb
        slp[sp] = (rate > r, rate < -r)
    htf = {sp: ((c > (he := htf_ema(df, *sp))), (c < he)) if sp else (one, one) for sp in GRID["htf"]}

    def signals(key):
        ep, rg, sp, hf = key
        b = raw[ep][0] & reg[rg][0] & slp[sp][0] & htf[hf][0]
        s = raw[ep][1] & reg[rg][1] & slp[sp][1] & htf[hf][1]
        return b & ~prev(b, False), s & ~prev(s, False)

    def stats(b, s, part, nd, by_year=True):
        ib, is_ = np.flatnonzero(b & part), np.flatnonzero(s & part)
        n = len(ib) + len(is_)
        if n < 100:
            return None
        V = np.concatenate([RL[:, ib], RS[:, is_]], axis=1)            # trades x signals, in R
        exp = V.mean(1)
        win = (V > 0).mean(1)
        out = {"n": n, "per_day": n / nd, "exp": exp, "win": win}
        if by_year:
            yy = np.concatenate([year[ib], year[is_]])
            ys = []
            for y in TRAIN_YEARS:
                m = yy == y
                ys.append(V[:, m].mean(1) if m.sum() >= 30 else np.full(len(trades), -9.0))
            out["years"] = np.vstack(ys)
            out["worst"] = out["years"].min(0)
        return out

    combos = list(itertools.product(*GRID.values()))
    print(f"{len(combos):,} setting combinations x {len(trades)} stop/target pairs...")
    rows = []
    t0 = time.time()
    for k, key in enumerate(combos, 1):
        st = stats(*signals(key), train, nd_tr)
        if st and st["per_day"] >= 1:
            ep, rg, sp, hf = key
            base = {"ema_period": ep, "regime": rg or "off", "slope_ema": sp[0] if sp else "off",
                    "slope_bars": sp[1] if sp else "-", "slope_min_pts": sp[2] if sp else "-",
                    "htf_tf": hf[0] if hf else "off", "htf_len": hf[1] if hf else "-",
                    "per_day": round(st["per_day"], 2), "_key": k - 1}
            for j, (s, t) in enumerate(trades):
                rows.append({**base, "stop": s, "target": t, "win": round(float(st["win"][j]), 3),
                             "exp_r": round(float(st["exp"][j]), 4), "exp_pts": round(float(st["exp"][j]) * s, 3),
                             "worst_r": round(float(st["worst"][j]), 4),
                             **{f"{y}_r": round(float(st["years"][i, j]), 4) for y, i in yidx.items()}})
        if k % 3000 == 0:
            el = time.time() - t0
            print(f"  {k:,}/{len(combos):,}  ({el / k * (len(combos) - k) / 60:.0f} min left)")
    tb = pd.DataFrame(rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out = ROOT / "output" / f"optimise_points_{stamp}.csv"
    tb.drop(columns="_key").to_csv(out, index=False)
    lo, hi = args.per_day
    w = tb[(tb.per_day >= lo) & (tb.per_day <= hi)]
    cols = ["ema_period", "regime", "slope_ema", "slope_bars", "slope_min_pts", "htf_tf", "htf_len", "per_day",
            "stop", "target", "win", "exp_pts", "exp_r", "worst_r"] + [f"{y}_r" for y in TRAIN_YEARS]
    pd.set_option("display.width", 280)
    pd.set_option("display.max_columns", 40)
    cur = tb[tb._key == combos.index((21, 89, (21, 3, 0.3), None))]
    if len(cur):
        print("\nThe script's defaults, best stop/target pairs (2022-2024):")
        print(cur.sort_values("worst_r", ascending=False)[cols].head(5).to_string(index=False))
    print(f"\nBest settings + stop/target with {lo:g}-{hi:g} signals a day, by worst year (R), 2022-2024:")
    best = w.sort_values(["worst_r", "exp_r"], ascending=False)
    print(best[cols].head(20).to_string(index=False))
    print("\nThe best settings for each stop/target pair (same window):")
    per = best.groupby(["stop", "target"], as_index=False).head(1).sort_values(["stop", "target"])
    print(per[cols].to_string(index=False))
    print(f"\n{int((w.groupby('_key').worst_r.max() > 0).sum()):,} of {w._key.nunique():,} setting combinations in the "
          f"window have a positive worst year with at least one stop/target pair.")
    if not args.no_2025:
        fin = best.drop_duplicates("_key").head(args.finalists)
        res = []
        for _, r in fin.iterrows():
            st = stats(*signals(combos[int(r["_key"])]), valid, nd_va, by_year=False) or {}
            j = trades.index((r["stop"], r["target"]))
            res.append({**{k: r[k] for k in cols[:10]}, "train_worst_r": r["worst_r"],
                        "2025_per_day": round(st.get("per_day", 0), 2),
                        "2025_win": round(float(st["win"][j]), 3) if st else None,
                        "2025_exp_r": round(float(st["exp"][j]), 4) if st else None,
                        "2025_exp_pts": round(float(st["exp"][j]) * r["stop"], 3) if st else None})
        print("\nFinalists, checked once on 2025:\n" + pd.DataFrame(res).to_string(index=False))
        pd.DataFrame(res).to_csv(out.with_name(out.stem + "_2025.csv"), index=False)
    print(f"\nEverything: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
