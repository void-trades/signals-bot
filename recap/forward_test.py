"""Forward test of the pool-rating recipes on live days, and the loop that improves them.

Every finished trading day from `forward.start` (research/periods.yaml) on:
  1. Once Databento's (final) data covers the whole day, run the pool book on it, take each
     pool's measurements at the moment it was drawn and its outcome, and score it with every
     recipe that was frozen BEFORE that day (the champion and any challengers on trial).
  2. Append to data/forward/ (pools.csv, scores.csv, days.csv). A day is logged once and never
     rescored, so the record can't be tuned after the fact.
  3. After enough new days, refit a challenger recipe (training pools + forward days so far).
     It is frozen on creation and judged only on days after that, side by side with the champion.
  4. Write vault/Forward.md: how each recipe's draws did, and whether a challenger has earned
     promotion. Promotion needs Thomas's approval (tools/forward_test.py promote).

The forward log itself doesn't change what the bot posts, but since v0.9 the recaps trade only
pools the CHAMPION scores at its draw line, so promoting a challenger does.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from recap.config import ROOT, instrument_config, trading_day_window, tz
from recap.pool_score import RECIPE_DIR, champion, load_recipes, score, term_bins

FWD_DIR = ROOT / "data" / "forward"
REPORT = ROOT / "vault" / "Forward.md"
TRAIN_CSV = ROOT / "data" / "pool_stats" / "train_all.csv"
SETTLE = timedelta(minutes=30)          # wait this long after the day ends before logging it
ROLL_GUARD = 3                          # days, as research/periods.yaml roll_guard_days
REFIT_EVERY_DAYS = 20                   # new forward days needed before a new challenger
REFIT_MIN_POOLS = 300
MAX_CHALLENGERS = 2
PROMOTE_MIN_DAYS, PROMOTE_MIN_DRAWS, PROMOTE_CONFIDENCE = 20, 30, 0.90


# ---------------------------------------------------------------- calendar

def forward_start() -> date:
    per = yaml.safe_load(open(ROOT / "research" / "periods.yaml", encoding="utf-8"))
    return date.fromisoformat(str(per["forward"]["start"]))


def roll_date(year: int, month: int) -> date:
    """Approximate NQ volume roll: the Thursday a week before the 3rd-Friday expiry."""
    first = date(year, month, 1)
    third_friday = first + timedelta(days=(4 - first.weekday()) % 7 + 14)
    return third_friday - timedelta(days=8)


def near_roll(day: date, settings: dict, guard: int = ROLL_GUARD) -> bool:
    s, e = trading_day_window(settings, day)
    for y in (day.year - 1, day.year, day.year + 1):
        for m in (3, 6, 9, 12):
            r = roll_date(y, m)
            if s.date() - timedelta(days=guard) <= r <= e.date():
                return True
    return False


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()


def _append(path: Path, rows: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    old = _read(path)
    pd.concat([old, rows], ignore_index=True).to_csv(path, index=False)


def logged_days(root: Path = FWD_DIR) -> set[str]:
    d = _read(root / "days.csv")
    return set(d["date"].astype(str)) if len(d) else set()


def pending_days(settings: dict, now: datetime, root: Path = FWD_DIR, start: date | None = None) -> list[date]:
    start = start or forward_start()
    done = logged_days(root)
    out, d = [], start
    while d <= now.date():
        if d.weekday() < 5 and d.isoformat() not in done:
            _, end = trading_day_window(settings, d)
            if end + SETTLE <= now:
                out.append(d)
        d += timedelta(days=1)
    return out


# ---------------------------------------------------------------- logging

def day_pools(day: date, settings: dict, demo: bool = False):
    """(features+outcomes DataFrame, note). Empty frame if the data isn't final yet."""
    from recap.data import load_bars, resample
    from recap.pool_learning import features_at_draw, pool_outcome
    from recap.poolbook import run_pool_book
    from recap.swings import DEFAULTS

    inst, p = instrument_config(settings, "NQ")
    raw = load_bars("NQ", inst, settings, day, demo=demo)
    ds, de = trading_day_window(settings, day)
    if not demo:
        if raw.attrs.get("yahoo_from") is not None or not len(raw) or \
                pd.Timestamp(raw.index[-1]) < pd.Timestamp(de) - pd.Timedelta(minutes=10):
            return None, "Databento data not final yet"
    df = resample(raw, 3)
    if len(df) < 100:
        return pd.DataFrame(), "no session (holiday or short data)"
    trades, pools, info = run_pool_book(df, settings, p, dict(DEFAULTS, **(settings.get("swings") or {})), ds)
    rows = []
    for q in sorted(pools, key=lambda q: q.ready_idx):
        if ds <= df.index[q.ready_idx] < de:
            f = features_at_draw(q, df, trades, pools, info, settings)
            o = pool_outcome(q, trades, info["lane"])
            rows.append({"date": day.isoformat(), **f, **{f"o_{k}": v for k, v in o.items()}})
    return pd.DataFrame(rows), ""


def log_day(day: date, settings: dict, *, demo: bool = False, root: Path = FWD_DIR,
            recipe_dir: Path = RECIPE_DIR, now: datetime | None = None) -> str:
    if day.isoformat() in logged_days(root):
        return f"{day}: already logged"
    pools, note = day_pools(day, settings, demo)
    if pools is None:
        return f"{day}: {note}, will retry"
    now = now or datetime.now(tz(settings))
    roll = near_roll(day, settings)
    recipes = [r for r in load_recipes(recipe_dir) if r["frozen"] < day and r.get("status") != "retired"]
    if len(pools):
        pools["near_roll"] = roll
        pools["logged_at"] = now.isoformat(timespec="seconds")
        _append(root / "pools.csv", pools)
        for r in recipes:
            s = score(r, pools)
            _append(root / "scores.csv", pd.DataFrame({
                "date": day.isoformat(), "pool": pools["pool"], "recipe": r["name"],
                "role": r.get("status"), "score": s["score"], "draw": s["draw"], "reason": s["reason"]}))
    _append(root / "days.csv", pd.DataFrame([{
        "date": day.isoformat(), "status": "logged" if len(pools) else note, "pools": len(pools),
        "near_roll": roll, "recipes": " ".join(r["name"] for r in recipes),
        "logged_at": now.isoformat(timespec="seconds")}]))
    drawn = ""
    if len(pools) and recipes:
        ch = [r for r in recipes if r.get("status") == "champion"]
        if ch:
            s = score(ch[0], pools)
            drawn = f", {int(s['draw'].sum())} drawn by {ch[0]['name']}"
    return f"{day}: logged {len(pools)} pools{drawn}{' (roll week, not scored in the report)' if roll else ''}"


# ---------------------------------------------------------------- evaluation

def scored_table(root: Path = FWD_DIR) -> pd.DataFrame:
    """One row per (pool, recipe): score, draw and outcome. Roll-week days left out."""
    p, s = _read(root / "pools.csv"), _read(root / "scores.csv")
    if not len(p) or not len(s):
        return pd.DataFrame()
    p = p[~p["near_roll"].astype(bool)]
    p["tapped"] = ~p["o_untouched"].astype(bool)
    p["ev"] = np.where(p["tapped"], p["o_points_total"], 0.0)
    cols = ["date", "pool", "tapped", "ev", "o_points_total", "o_held"]
    return s.merge(p[cols], on=["date", "pool"], how="inner")


def _boot(per_day: pd.DataFrame, a: str, b: str, n: int = 4000, seed: int = 7) -> float:
    """Share of day-resamples where mean(a) > mean(b), weighting by pools in each group."""
    rng = np.random.default_rng(seed)
    days = per_day.index.to_numpy()
    if len(days) < 2:
        return float("nan")
    wins = 0
    for _ in range(n):
        x = per_day.loc[rng.choice(days, len(days))]
        ma = x[a + "_sum"].sum() / max(x[a + "_n"].sum(), 1)
        mb = x[b + "_sum"].sum() / max(x[b + "_n"].sum(), 1)
        wins += ma > mb
    return wins / n


def recipe_summary(t: pd.DataFrame) -> dict:
    d, r = t[t["draw"]], t[~t["draw"]]
    per = pd.DataFrame({"draw_sum": d.groupby("date")["ev"].sum(), "draw_n": d.groupby("date").size(),
                        "rest_sum": r.groupby("date")["ev"].sum(), "rest_n": r.groupby("date").size()}).fillna(0)
    dt = d[d["tapped"]]
    return {"days": t["date"].nunique(), "pools": len(t), "draws": len(d),
            "draw_tapped": d["tapped"].mean() if len(d) else np.nan,
            "draw_won": (dt["o_points_total"] > 0).mean() if len(dt) else np.nan,
            "draw_ev": d["ev"].mean() if len(d) else np.nan, "rest_ev": r["ev"].mean() if len(r) else np.nan,
            "draw_total": d["ev"].sum(), "p_better": _boot(per, "draw", "rest"),
            "rho": t["score"].rank().corr(t["ev"].rank()) if len(t) > 2 else np.nan}


def head_to_head(t: pd.DataFrame, champ: str, chall: str) -> dict:
    a, b = t[t["recipe"] == champ], t[t["recipe"] == chall]
    common = sorted(set(a["date"]) & set(b["date"]))
    a, b = a[a["date"].isin(common) & a["draw"]], b[b["date"].isin(common) & b["draw"]]
    per = pd.DataFrame({"chall_sum": b.groupby("date")["ev"].sum(), "chall_n": b.groupby("date").size(),
                        "champ_sum": a.groupby("date")["ev"].sum(), "champ_n": a.groupby("date").size()},
                       index=common).fillna(0)
    res = {"days": len(common), "chall_draws": len(b), "champ_draws": len(a),
           "chall_ev": b["ev"].mean() if len(b) else np.nan, "champ_ev": a["ev"].mean() if len(a) else np.nan,
           "p_better": _boot(per, "chall", "champ") if len(common) >= 2 else np.nan}
    res["qualifies"] = bool(res["days"] >= PROMOTE_MIN_DAYS and res["chall_draws"] >= PROMOTE_MIN_DRAWS
                            and res["p_better"] >= PROMOTE_CONFIDENCE and res["chall_ev"] > res["champ_ev"])
    return res


def _f(x, fmt="{:+.1f}"):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else fmt.format(x)


def write_report(root: Path = FWD_DIR, recipe_dir: Path = RECIPE_DIR, path: Path = REPORT) -> list[str]:
    recipes = load_recipes(recipe_dir)
    t = scored_table(root)
    days = _read(root / "days.csv")
    lines = ["# Forward test", "",
             "Live days scored by recipes frozen before them (tools/forward_test.py). Points per pool counts",
             "untapped pools as 0. Roll weeks are left out. The recaps trade the champion's draws (v0.9).", ""]
    n_logged = int((days["status"] == "logged").sum()) if len(days) else 0
    lines.append(f"Days logged: {n_logged}" + (f" ({days['date'].min()} to {days['date'].max()})" if len(days) else ""))
    lines.append("")
    if not len(t):
        lines.append("No scored days yet.")
    else:
        lines += ["| Recipe | Role | Days | Pools | Draws | Draws tapped | Won (of tapped) | Points per drawn pool "
                  "| Per other pool | Draws total | Draws better (day resample) | Rank corr |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in recipes:
            x = t[t["recipe"] == r["name"]]
            if not len(x):
                continue
            s = recipe_summary(x)
            lines.append(f"| {r['name']} | {r.get('status')} | {s['days']} | {s['pools']} | {s['draws']} | "
                         f"{_f(s['draw_tapped'], '{:.0%}')} | {_f(s['draw_won'], '{:.0%}')} | {_f(s['draw_ev'])} | "
                         f"{_f(s['rest_ev'])} | {_f(s['draw_total'], '{:+.0f}')} | {_f(s['p_better'], '{:.0%}')} | "
                         f"{_f(s['rho'], '{:+.2f}')} |")
        champ = champion(recipes)
        x = t[t["recipe"] == champ["name"]].copy()
        if len(x):
            x["band"] = pd.cut(x["score"], [0, 40, 45, 50, 55, 60, 65, 100])
            g = x.groupby("band", observed=True).agg(pools=("pool", "size"), tapped=("tapped", "mean"), ev=("ev", "mean"))
            lines += ["", f"### {champ['name']} by score", "", "| Score | Pools | Tapped | Points per pool |", "|---|---|---|---|"]
            lines += [f"| {b} | {int(r.pools)} | {r.tapped:.0%} | {r.ev:+.1f} |" for b, r in g.iterrows()]
            per = x[x["draw"]].groupby("date")["ev"].sum()
            lines += ["", f"Recent days ({champ['name']} draws): " + ", ".join(
                f"{d[5:]} {v:+.0f}" for d, v in per.tail(10).items())]
        for c in [r for r in recipes if r.get("status") == "challenger"]:
            h = head_to_head(t, champ["name"], c["name"])
            lines += ["", f"### Challenger {c['name']} vs {champ['name']} (same days since {c['frozen']})", "",
                      f"{h['days']} days · {c['name']} {h['chall_draws']} draws, {_f(h['chall_ev'])} per drawn pool · "
                      f"{champ['name']} {h['champ_draws']} draws, {_f(h['champ_ev'])} · {c['name']} better in "
                      f"{_f(h['p_better'], '{:.0%}')} of day resamples."]
            lines.append(f"**{c['name']} qualifies for promotion.** It needs Thomas's approval: "
                         f"`python tools/forward_test.py promote {c['name']} --approved \"...\"`" if h["qualifies"] else
                         f"Not yet: promotion needs {PROMOTE_MIN_DAYS}+ days, {PROMOTE_MIN_DRAWS}+ draws and "
                         f"{PROMOTE_CONFIDENCE:.0%}+ of resamples better.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


# ---------------------------------------------------------------- improving

def refit(name: str, frozen: date, *, root: Path = FWD_DIR, recipe_dir: Path = RECIPE_DIR,
          train_csv: Path = TRAIN_CSV, forward_weight: float = 2.0, lam: float = 50.0) -> dict:
    """A challenger with the champion's rule bins and refitted points.

    Fitted on the training pools (2022-2025) plus every forward day logged so far (weighted
    `forward_weight`, so live behaviour counts for more). The points are scaled to the
    champion's spread and the draw line set so it draws the same share of pools."""
    champ = champion(load_recipes(recipe_dir))
    parts = []
    if train_csv.exists():
        tr = pd.read_csv(train_csv)
        parts.append(tr[tr["date"] < "2026-01-01"].assign(_w=1.0))
    fw = _read(root / "pools.csv")
    if len(fw):
        parts.append(fw[~fw["near_roll"].astype(bool)].assign(_w=forward_weight))
    d = pd.concat(parts, ignore_index=True)
    ev = np.where(d["o_untouched"].astype(bool), 0.0, d["o_points_total"])
    bins = term_bins(champ, d)
    cols, X = [], []
    for t in champ["terms"]:
        for i in range(len(t["rules"])):
            cols.append((t["name"], i))
            X.append((bins[t["name"]].to_numpy() == i).astype(float))
    X = np.column_stack(X)
    w = d["_w"].to_numpy()
    y = ev - np.average(ev, weights=w)
    Xw = X * w[:, None]
    coef = np.linalg.solve(X.T @ Xw + lam * np.eye(X.shape[1]), Xw.T @ y)
    s0 = score(champ, d)["score"].to_numpy(dtype=float)
    raw = X @ coef
    k = s0.std() / raw.std() if raw.std() > 0 else 1.0
    new = {"name": name, "status": "challenger", "frozen": frozen.isoformat(),
           "note": f"refit of {champ['name']} on {len(d)} pools ({len(fw)} forward, weight {forward_weight:g})",
           "terms": []}
    pts = {}
    for (tn, i), c in zip(cols, coef):
        pts[(tn, i)] = int(round(k * c))
    for t in champ["terms"]:
        new["terms"].append({"name": t["name"], "rules": [dict(r, points=pts[(t["name"], i)])
                                                          for i, r in enumerate(t["rules"])]})
    total = X @ np.array([pts[c] for c in cols], dtype=float)
    new["base"] = int(round(s0.mean() - total.mean()))
    share = float((s0 >= champ["draw_at"]).mean())
    cand = new["base"] + total
    new["draw_at"] = int(np.ceil(np.quantile(cand, 1 - share)))
    out = dict(new)
    path = recipe_dir / f"{name}.yaml"
    head = (f"# Challenger recipe {name}, created {frozen} by tools/forward_test.py refit.\n"
            f"# Frozen: it only scores trading days after {frozen}. Don't edit it; refit again instead.\n")
    path.write_text(head + yaml.safe_dump(new, sort_keys=False), encoding="utf-8")
    out["path"] = path
    return out


def next_name(recipe_dir: Path = RECIPE_DIR) -> str:
    nums = [int(p.stem[1:]) for p in recipe_dir.glob("r*.yaml") if p.stem[1:].isdigit()]
    return f"r{max(nums, default=0) + 1}"


def maybe_refit(today: date, root: Path = FWD_DIR, recipe_dir: Path = RECIPE_DIR) -> str | None:
    recipes = [r for r in load_recipes(recipe_dir) if r.get("status") != "retired"]
    if sum(r.get("status") == "challenger" for r in recipes) >= MAX_CHALLENGERS:
        return None
    newest = max(r["frozen"] for r in recipes)
    days = _read(root / "days.csv")
    if not len(days):
        return None
    new = days[(days["status"] == "logged") & (days["date"] > newest.isoformat())]
    if len(new) < REFIT_EVERY_DAYS or new["pools"].sum() < REFIT_MIN_POOLS:
        return None
    r = refit(next_name(recipe_dir), today, root=root, recipe_dir=recipe_dir)
    return f"created challenger {r['name']} (draw at {r['draw_at']}), on trial from {today + timedelta(days=1)}"


def promote(name: str, approved: str, recipe_dir: Path = RECIPE_DIR, today: date | None = None) -> str:
    if not approved.strip():
        raise ValueError("promotion needs Thomas's approval text")
    today = today or date.today()
    recipes = load_recipes(recipe_dir)
    target = next((r for r in recipes if r["name"] == name), None)
    if target is None or target.get("status") != "challenger":
        raise ValueError(f"{name} is not a challenger")
    for r in recipes:
        if r.get("status") == "champion" or r["name"] == name:
            text = r["path"].read_text(encoding="utf-8")
            old = "champion" if r["name"] != name else "challenger"
            new = "retired" if r["name"] != name else "champion"
            text = text.replace(f"status: {old}", f"status: {new}", 1)
            text += f"\n# {today}: {old} -> {new}. {approved}\n"
            r["path"].write_text(text, encoding="utf-8")
    _append(recipe_dir / "promotions.csv", pd.DataFrame([{"date": today.isoformat(), "champion": name,
                                                          "approved": approved}]))
    return f"{name} is now the champion"


# ---------------------------------------------------------------- the scheduled step

def update(settings: dict, *, max_days: int = 2, now: datetime | None = None, root: Path = FWD_DIR,
           recipe_dir: Path = RECIPE_DIR, demo: bool = False) -> list[str]:
    """Log finished days (a few per run), refit if due, rewrite the report. Cheap when idle."""
    now = now or datetime.now(tz(settings))
    todo = pending_days(settings, now, root)[:max_days]
    if not todo:
        return []
    out = []
    if not demo:
        from recap.data import databento_available_end
        avail = databento_available_end()
        if avail is None:
            return ["can't check Databento's data range, will retry"]
        ready = [d for d in todo if pd.Timestamp(trading_day_window(settings, d)[1]) <= avail]
        if not ready:
            return []
        todo = ready
    for d in todo:
        out.append(log_day(d, settings, demo=demo, root=root, recipe_dir=recipe_dir, now=now))
    msg = maybe_refit(now.date(), root, recipe_dir)
    if msg:
        out.append(msg)
    write_report(root, recipe_dir, REPORT if root == FWD_DIR else root / "Forward.md")
    return out
