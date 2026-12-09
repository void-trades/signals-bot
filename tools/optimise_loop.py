"""The optimisation loop: the script searches signal-detection settings, Claude reads each round's results and chooses
what to try next.

  python tools\\optimise_loop.py                       # 6 rounds, Claude steering
  python tools\\optimise_loop.py --rounds 10
  python tools\\optimise_loop.py --no-claude           # the script's own hill-climb only
  python tools\\optimise_loop.py --resume output\\optimise_loop\\<run>     # carry on a run

The trade every signal is judged by is fixed (config/signals.yaml, optimise:): entry at the signal candle's close,
stop `stop_atr` x ATR(14), target `rr` x the stop, closed at the close after `bars` candles if neither is hit
(a candle touching both counts as the stop), less `cost_pts` (spread) per trade. Results are in R (1R = the stop).

What the loop looks for (the objective, also given to Claude word for word):
  * 15-20 signals a day on average (--per-day);
  * the highest WORST-YEAR expectancy, in R per signal after costs, over 2022, 2023 and 2024: a setting that only
    works in one year is luck, not an edge;
  * well above random entries with the same long/short mix.

Data: 2022-2024 trains (the only years Claude ever sees). 2025 is the validation year: only the finalists are run on
it, once, at the end, and those figures are shown to Thomas, not to Claude. 2026 stays locked.

What Claude can change: any combination of the settings in signals/detect.MENU, with any values inside their ranges.
What Claude can't change: the code. Ideas that need new detection logic are written to research/optimise/ideas.md;
they're added to signals/detect.py (as new menu keys) in a working session, tested, and the next run can use them.
Nothing here changes config/signals.yaml or the Pine script: Thomas promotes a result.
"""
from __future__ import annotations

import argparse
import json
import random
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

from signals import data  # noqa: E402
from signals.detect import ADDED, DEFAULT, MENU, Detector, clean, key  # noqa: E402
from signals.judge import run_claude  # noqa: E402

TRAIN = ("2022-01-03", "2024-12-31")
VALID = ("2025-01-01", "2025-12-31")
TRAIN_YEARS = (2022, 2023, 2024)
SESSIONS = ("Asia", "London", "New York", "Other")
IDEAS = ROOT / "research" / "optimise" / "ideas.md"
LOG = ROOT / "vault" / "Optimise.md"


def objective_text(o: dict, per_day: tuple) -> str:
    return (f"Every signal is traded the same way: entry at the signal candle's close, stop {o['stop_atr']:g} x ATR(14), "
            f"target {o['rr']:g} x the stop ({o['rr']:g}:1), closed after {o['bars']} candles ({o['bars'] * 3} min) if "
            f"neither is hit, a candle touching both counts as the stop, minus {o['cost_pts']:g} points spread per trade. "
            f"Results are in R (1R = the stop). Break-even win rate before costs: {100 / (1 + o['rr']):.0f}%.\n"
            f"Find detection settings that give {per_day[0]:g}-{per_day[1]:g} signals a day and the highest WORST-YEAR "
            f"expectancy (R per signal after costs) over 2022, 2023 and 2024. Consistency across years matters more than "
            f"one great year. Beat random entries (the same long/short mix) by as much as possible. Prefer simple "
            f"settings when two score about the same. A later layer (market context: pools, session highs/lows, trend) "
            f"and Claude's own filter will remove some signals afterwards, so a few too many signals is better than too "
            f"few, but the raw signals must already have a positive edge.")


# ------------------------------------------------------------------ outcomes
def outcome_r(df: pd.DataFrame, A: np.ndarray, o: dict) -> tuple[np.ndarray, np.ndarray]:
    """R of a long and of a short entered at every candle's close."""
    H, L, C = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    n, bars, rr = len(C), int(o["bars"]), float(o["rr"])
    risk = o["stop_atr"] * A
    rl, rs = np.full(n, np.nan), np.full(n, np.nan)
    for k in range(1, bars + 1):
        hk = np.concatenate([H[k:], np.full(k, np.nan)])
        lk = np.concatenate([L[k:], np.full(k, np.nan)])
        for r, stop_hit, tgt_hit in ((rl, lk <= C - risk, hk >= C + rr * risk),
                                     (rs, hk >= C + risk, lk <= C - rr * risk)):
            open_ = np.isnan(r)
            r[open_ & stop_hit] = -1.0
            r[open_ & ~stop_hit & tgt_hit] = rr
    ck = np.concatenate([C[bars:], np.full(bars, np.nan)])
    rl = np.where(np.isnan(rl), np.clip((ck - C) / risk, -1, rr), rl)
    rs = np.where(np.isnan(rs), np.clip((C - ck) / risk, -1, rr), rs)
    cost = o["cost_pts"] / risk
    return rl - cost, rs - cost


class Lab:
    def __init__(self, df: pd.DataFrame, o: dict):
        self.det = Detector(df)
        self.rl, self.rs = outcome_r(df, self.det.atr, o)
        idx = df.index
        ok = np.ones(len(df), bool)
        ok[:400] = False                                             # EMA warm-up
        ok &= ~np.isnan(self.rl) & ~np.isnan(self.rs)
        self.year = np.asarray(idx.year)
        et = idx.tz_convert("America/New_York")
        self.day = np.asarray(et.date)
        self.mask = {"train": ok & (idx >= pd.Timestamp(TRAIN[0], tz="UTC")) & (idx < pd.Timestamp("2025-01-01", tz="UTC")),
                     "valid": ok & (idx >= pd.Timestamp(VALID[0], tz="UTC")) & (idx < pd.Timestamp("2026-01-01", tz="UTC"))}
        self.days = {k: len(np.unique(self.day[m])) for k, m in self.mask.items()}
        self.rand = {k: (float(self.rl[m].mean()), float(self.rs[m].mean())) if m.any() else (0.0, 0.0)
                     for k, m in self.mask.items()}

    def score(self, spec: dict, part: str = "train") -> dict | None:
        b, s = self.det.alerts(spec)
        m = self.mask[part]
        b, s = b & m, s & m
        nb, ns = int(b.sum()), int(s.sum())
        n = nb + ns
        if n < 50:
            return None
        R = np.concatenate([self.rl[b], self.rs[s]])
        rand = (nb * self.rand[part][0] + ns * self.rand[part][1]) / n
        exp = float(R.mean())
        out = {"per_day": round(n / self.days[part], 2), "signals": n, "win_rate": round(float((R > 0).mean()), 3),
               "exp_r": round(exp, 3), "random_r": round(rand, 3), "edge_r": round(exp - rand, 3),
               "long_share": round(nb / n, 2)}
        years = TRAIN_YEARS if part == "train" else (2025,)
        ye = []
        for y in years:
            my = self.year == y
            Ry = np.concatenate([self.rl[b & my], self.rs[s & my]])
            v = round(float(Ry.mean()), 3) if len(Ry) >= 20 else None
            out[f"exp_{y}"] = v
            ye.append(v if v is not None else -9)
        out["worst_year"] = round(min(ye), 3)
        sess = self.det.sess
        for nm in SESSIONS:
            Rs = np.concatenate([self.rl[b & (sess == nm)], self.rs[s & (sess == nm)]])
            out[f"exp_{nm}"] = round(float(Rs.mean()), 3) if len(Rs) >= 20 else None
            out[f"per_day_{nm}"] = round(len(Rs) / self.days[part], 2)
        return out


# ------------------------------------------------------------------ proposals
def random_spec(rng: random.Random) -> dict:
    s = {}
    for k, m in MENU.items():
        if k in ADDED and rng.random() < 0.75:                      # the newer filters: mostly off in random settings
            s[k] = DEFAULT[k]
        elif "values" in m:
            s[k] = rng.choice(m["values"])
        elif "subset" in m:
            s[k] = list(SESSIONS) if rng.random() < 0.6 else rng.sample(list(SESSIONS), rng.randint(1, 3))
        elif m.get("off") and rng.random() < 0.45:
            s[k] = None
        else:
            lo, hi = m["range"]
            s[k] = rng.uniform(lo, hi) if not m.get("int") else rng.randint(int(lo), int(hi))
    if s["slope_atr"] is not None and rng.random() < 0.5:
        s["slope_atr"] = rng.uniform(0, 0.2)
    if rng.random() < 0.5:
        s["min_body"], s["vol_min"] = 0.0, 0.0
    return clean(s)


def mutate(spec: dict, rng: random.Random) -> dict:
    s = dict(clean(spec))
    for k in rng.sample(list(MENU), rng.randint(1, 3)):
        m = MENU[k]
        if "values" in m:
            s[k] = rng.choice(m["values"])
        elif "subset" in m:
            cur = set(s[k])
            cur ^= {rng.choice(SESSIONS)}
            s[k] = sorted(cur) or list(SESSIONS)
        elif s[k] is None:
            lo, hi = m["range"]
            s[k] = rng.uniform(lo, hi)
        elif m.get("off") and rng.random() < 0.2:
            s[k] = None
        else:
            lo, hi = m["range"]
            s[k] = s[k] + rng.gauss(0, (hi - lo) * 0.08)
    return clean(s)


def in_window(r: dict, per_day: tuple) -> bool:
    return per_day[0] <= r["per_day"] <= per_day[1]


def ranked(rows: list[dict], per_day: tuple) -> list[dict]:
    """Inside the signals-a-day window first, by worst-year expectancy; then the rest, by how close they come."""
    inside = sorted((r for r in rows if in_window(r, per_day)), key=lambda r: (-r["worst_year"], -r["exp_r"]))
    outside = sorted((r for r in rows if not in_window(r, per_day)),
                     key=lambda r: (-r["worst_year"] + 0.02 * min(abs(r["per_day"] - per_day[0]),
                                                                 abs(r["per_day"] - per_day[1]))))
    return inside + outside


def short(spec: dict) -> dict:
    """Only what differs from the script's own settings (easier to read)."""
    s = clean(spec)
    return {k: v for k, v in s.items() if v != DEFAULT[k]}


def marginals(rows: list[dict]) -> str:
    """For each setting: how results move with its value, over everything tried so far."""
    df = pd.DataFrame([{**clean(r["spec"]), "per_day": r["per_day"], "worst_year": r["worst_year"],
                        "exp_r": r["exp_r"]} for r in rows])
    lines = []
    for k, m in MENU.items():
        col = df[k]
        if "subset" in m:
            for nm in SESSIONS:
                g = df[col.apply(lambda v: nm in v)]
                lines.append(f"{k} includes {nm}: n={len(g)} per_day~{g.per_day.median():.1f} "
                             f"worst_year mean {g.worst_year.mean():+.3f}")
            continue
        if "values" in m or col.isna().all():
            groups = df.groupby(col.astype(str))
        else:
            num = pd.to_numeric(col, errors="coerce")
            bins = pd.qcut(num, 4, duplicates="drop") if num.notna().sum() > 8 else num
            groups = df.groupby(bins.astype(str).where(num.notna(), "off"))
        parts = [f"{v}: n={len(g)} per_day~{g.per_day.median():.1f} worst {g.worst_year.mean():+.3f}"
                 for v, g in groups]
        lines.append(f"{k}: " + " | ".join(parts))
    return "\n".join(lines)


def ask_claude(objective: str, rows: list[dict], per_day: tuple, history: list[str], lab: Lab, n_ask: int,
               timeout: int) -> tuple[list[dict], str, list[dict]]:
    top = ranked(rows, per_day)
    fmt = lambda r: json.dumps({"spec": short(r["spec"]), **{k: v for k, v in r.items() if k != "spec"}})  # noqa: E731
    inside = [r for r in top if in_window(r, per_day)][:25]
    outside = [r for r in top if not in_window(r, per_day)][:10]
    menu = {k: {kk: vv for kk, vv in m.items()} for k, m in MENU.items()}
    prompt = (
        "You are optimising the signal detection of a trading signal bot on XAUUSD (gold), 3-minute candles, "
        "trained on 2022-2024. You choose which detection settings the script tests next.\n\n"
        f"The objective:\n{objective}\n\n"
        f"Random entries over 2022-2024 average {lab.rand['train'][0]:+.3f} R long and {lab.rand['train'][1]:+.3f} R short "
        f"(after costs).\n\n"
        f"The menu (every setting you can use; values outside a range are clamped; null switches a setting off "
        f"where allowed):\n{json.dumps(menu, indent=1)}\n\nThe script's own settings (the default for any key you leave "
        f"out): {json.dumps(DEFAULT)}\n\n"
        f"{len(rows)} settings tried so far. Best inside {per_day[0]:g}-{per_day[1]:g} signals a day (spec shows only "
        f"what differs from the default):\n" + "\n".join(map(fmt, inside)) + "\n\n"
        "Best outside that window:\n" + "\n".join(map(fmt, outside)) + "\n\n"
        f"How each setting moves the results (all tried so far):\n{marginals(rows)}\n\n"
        + ("Your notes from earlier rounds:\n" + "\n".join(history[-4:]) + "\n\n" if history else "")
        + f"Propose the next {n_ask} settings to test: some refining the best, some testing a hypothesis you state. "
        "Don't repeat ones already tried. If you think the edge needs detection logic the menu doesn't have, say so in "
        "\"ideas\" (it will be built for a later run), describing it precisely enough to code, using only information "
        "known at the signal candle's close.\n\n"
        'Reply with JSON only: {"notes": "what you learnt this round and what you are testing next, 2-4 sentences", '
        '"specs": [{...}, ...], "ideas": [{"name": "...", "logic": "...", "why": "..."}]}')
    text, why = run_claude(prompt, None, timeout)
    if not text:
        return [], f"(Claude unavailable: {why})", []
    try:
        j = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except json.JSONDecodeError:
        return [], "(Claude's reply wasn't JSON)", []
    specs = [clean(s) for s in j.get("specs", []) if isinstance(s, dict)]
    return specs, str(j.get("notes", "")).strip(), [i for i in j.get("ideas", []) if isinstance(i, dict)]


# ------------------------------------------------------------------ main
def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--per-day", type=float, nargs=2, default=[15, 20], metavar=("MIN", "MAX"))
    ap.add_argument("--start", type=int, default=300, help="random settings in the first round")
    ap.add_argument("--per-round", type=int, default=60, help="settings Claude proposes each round")
    ap.add_argument("--mutations", type=int, default=40, help="small changes to the best, each round")
    ap.add_argument("--finalists", type=int, default=8, help="best settings run on 2025 at the end")
    ap.add_argument("--no-claude", action="store_true")
    ap.add_argument("--resume")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config" / "signals.yaml").read_text(encoding="utf-8"))
    o = {"stop_atr": 2.0, "rr": 1.5, "bars": 80, "cost_pts": 0.2, **(cfg.get("optimise") or {})}
    per_day = tuple(args.per_day)
    objective = objective_text(o, per_day)
    timeout = int((cfg.get("judge") or {}).get("timeout", 150)) * 2
    rng = random.Random(args.seed)

    run_dir = Path(args.resume) if args.resume else ROOT / "output" / "optimise_loop" / datetime.now().strftime("%Y%m%d_%H%M")
    run_dir.mkdir(parents=True, exist_ok=True)
    tried_f, hist_f = run_dir / "tried.jsonl", run_dir / "notes.json"

    print("Loading 2022-2025 (2026 stays locked)...")
    df = data.load(datetime(2021, 12, 15), datetime(2026, 1, 1))
    df = df[df.index < pd.Timestamp("2026-01-01", tz="UTC")]
    lab = Lab(df, o)
    print(f"{len(df):,} candles. {objective}\nRandom entries 2022-2024: {lab.rand['train'][0]:+.3f} R long, "
          f"{lab.rand['train'][1]:+.3f} R short.\n")

    rows = [json.loads(x) for x in tried_f.read_text(encoding="utf-8").splitlines()] if tried_f.exists() else []
    seen = {key(r["spec"]) for r in rows}
    history = json.loads(hist_f.read_text(encoding="utf-8")) if hist_f.exists() else []

    def run(specs: list[dict], label: str) -> int:
        new = 0
        with tried_f.open("a", encoding="utf-8") as f:
            for sp in specs:
                k = key(sp)
                if k in seen:
                    continue
                seen.add(k)
                r = lab.score(sp)
                if r is None:
                    continue
                r = {"spec": clean(sp), "round": label, **r}
                rows.append(r)
                f.write(json.dumps(r) + "\n")
                new += 1
        return new

    if not rows:
        t = time.time()
        n = run([DEFAULT, {**DEFAULT, "slope_pts": None, "slope_atr": 0.1, "slope_bars": 5}]
                + [random_spec(rng) for _ in range(args.start)], "0")
        print(f"Round 0: {n} settings in {time.time() - t:.0f}s")
    show(rows, per_day, "after round 0")

    start_round = 1 + max((int(r["round"]) for r in rows if str(r["round"]).isdigit()), default=0)
    for rd in range(start_round, start_round + args.rounds):
        t = time.time()
        best = [r["spec"] for r in ranked(rows, per_day)[:10]]
        specs = [mutate(rng.choice(best), rng) for _ in range(args.mutations)]
        note = "(script only)"
        if not args.no_claude:
            print(f"Round {rd}: asking Claude...")
            cs, note, ideas = ask_claude(objective, rows, per_day, history, lab, args.per_round, timeout)
            specs = cs + specs
            if ideas:
                IDEAS.parent.mkdir(parents=True, exist_ok=True)
                with IDEAS.open("a", encoding="utf-8") as f:
                    for i in ideas:
                        f.write(f"- {datetime.now():%Y-%m-%d} run {run_dir.name} round {rd}: **{i.get('name', '')}**: "
                                f"{i.get('logic', '')} Why: {i.get('why', '')}\n")
            history.append(f"Round {rd}: {note}")
            hist_f.write_text(json.dumps(history, indent=1), encoding="utf-8")
        n = run(specs, str(rd))
        print(f"Round {rd}: {n} new settings in {time.time() - t:.0f}s. Claude: {note}")
        show(rows, per_day, f"after round {rd}")

    # finalists on 2025, once; Claude never sees these
    fin = [r for r in ranked(rows, per_day) if in_window(r, per_day)][:args.finalists] or ranked(rows, per_day)[:args.finalists]
    out = []
    for r in fin:
        v = lab.score(r["spec"], "valid") or {}
        out.append({"spec": json.dumps(short(r["spec"])), "train_per_day": r["per_day"], "train_win": r["win_rate"],
                    "train_exp_r": r["exp_r"], "worst_year": r["worst_year"],
                    **{f"exp_{y}": r[f"exp_{y}"] for y in TRAIN_YEARS},
                    "2025_per_day": v.get("per_day"), "2025_win": v.get("win_rate"), "2025_exp_r": v.get("exp_r"),
                    "2025_edge_r": v.get("edge_r")})
    fdf = pd.DataFrame(out)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_colwidth", 90)
    print("\nFinalists, checked once on 2025 (never shown to Claude):\n" + fdf.to_string(index=False))
    fdf.to_csv(run_dir / "finalists_2025.csv", index=False)
    pd.DataFrame([{**short(r["spec"]), **{k: v for k, v in r.items() if k != "spec"}} for r in ranked(rows, per_day)]) \
        .to_csv(run_dir / "all_tried.csv", index=False)
    if fin:
        (run_dir / "best_spec.json").write_text(json.dumps(clean(fin[0]["spec"]), indent=1), encoding="utf-8")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"\n## Run {run_dir.name} ({len(rows)} settings, {o['rr']:g}:1, stop {o['stop_atr']:g} ATR, "
                f"cost {o['cost_pts']:g} pts)\n" + "\n".join(f"- {h}" for h in history) + "\n"
                + (f"- Best: {json.dumps(short(fin[0]['spec']))}: worst year {fin[0]['worst_year']:+.3f} R, "
                   f"{fin[0]['per_day']} a day, 2025 {out[0]['2025_exp_r']} R\n" if fin else ""))
    print(f"\nEverything: {run_dir}\nClaude's ideas for new detection logic: {IDEAS}")
    return 0


def show(rows: list[dict], per_day: tuple, when: str) -> None:
    top = [r for r in ranked(rows, per_day) if in_window(r, per_day)][:5]
    print(f"  Best {when} ({per_day[0]:g}-{per_day[1]:g} a day):" if top else f"  None inside {per_day} a day yet")
    for r in top:
        print(f"    worst year {r['worst_year']:+.3f} R  all {r['exp_r']:+.3f} R  win {100 * r['win_rate']:.0f}%  "
              f"{r['per_day']}/day  edge {r['edge_r']:+.3f}  {json.dumps(short(r['spec']))}")


if __name__ == "__main__":
    sys.exit(main())
