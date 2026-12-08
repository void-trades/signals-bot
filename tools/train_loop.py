"""Train the pool drawing on Thomas's labels, one session at a time.

  python tools\\train_loop.py --from 2025-11-03 --to 2025-11-28
  python tools\\train_loop.py --status                 # what's been learnt so far
  python tools\\train_loop.py --import-labels output\\compare\\2025-11-03_2025-11-28_v1.12   # once

Each round:
  1. The next session in the range is drawn with the current training settings: the script's
     picture (every pool live in the session, numbered) and Claude's picks (with the lessons so far).
  2. You label it, as in tools/label_compare.py: c / w / s per pool, notes, missed swings (m = click
     the start and end on the picture).
  3. Learning, from ALL your labels so far (never just the last session):
       - the swing settings are re-tuned: each one is tried at the values around it and kept where
         it draws more of the pools you marked correct or missed and fewer you marked wrong;
       - Claude rewrites its drawing lessons (vault/Drawing.md) from your verdicts and notes. The
         review picks read them.
  4. The next session is drawn with the new settings. q stops; the same command carries on.

Training settings live in research/training/state.json, labels in research/training/labels.jsonl.
The live recap keeps its settings until Thomas says to promote the trained ones (then the settings,
version and STRATEGY notes are updated together, as for any model change). Use months from the free
training period (2022-2025).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recap.config import ROOT, instrument_config, load_settings, to_display, trading_day_window  # noqa: E402
from recap.data import load_bars, resample  # noqa: E402
from recap.geometry import atr  # noqa: E402
from recap.pick import featured  # noqa: E402
from recap.poolbook import run_pool_book  # noqa: E402
from recap.recap_select import SessionRecap, block_name, select_day, session_blocks  # noqa: E402
from recap.render.session_chart import render_session  # noqa: E402
from recap.swings import DEFAULTS, RULE_FEATURES, RULE_OPS, Swing, _score, find_swings, swing_features  # noqa: E402

TRAIN = ROOT / "research" / "training"
STATE = TRAIN / "state.json"
LABELS = TRAIN / "labels.jsonl"
LESSONS = ROOT / "vault" / "Drawing.md"
SESSION_ORDER = ["Asia", "London", "Business + New York"]

# The settings the tuner may move, and the values it may try (nearest steps around the current one).
GRID = {
    "minor_atr": [1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0],
    "major_atr": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0],
    "protection_min_atr": [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5],
    "protection_confirm_atr": [0.4, 0.6, 0.8, 1.0, 1.2, 1.4],
    "protection_reversal_atr": [1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 3.4],
    "protection_min_bars": [2, 3, 4, 5, 6],                  # v1.15: shortest protection swing
    "protection_max_bars": [5, 6, 8, 10, 12, 15, 20],
    "drop_partial": ["none", "end", "start", "either"],     # drop pools drawn from part of a swing
}
# Score of a settings set: +1 per pool you marked correct that it draws, +1.5 per missed swing it now
# draws, -1 per pool you marked wrong that it still draws, -NOISE per pool it draws in a labelled
# session that you never saw (most of what you see you mark, so unseen extras are mostly noise).
NOISE = 0.15
MIN_GAIN = 1.0          # a change must be worth at least one pool


# ------------------------------------------------------------------ state and labels

def load_state(S) -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    base = {k: v for k, v in dict(DEFAULTS, **(S.get("swings") or {})).items() if k in GRID}
    return {"params": base, "reviewed": [], "changes": []}


def save_state(st: dict) -> None:
    TRAIN.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=2), encoding="utf-8")


def load_labels() -> list[dict]:
    if not LABELS.exists():
        return []
    return [json.loads(x) for x in LABELS.read_text(encoding="utf-8").splitlines() if x.strip()]


def add_labels(rows: list[dict]) -> None:
    TRAIN.mkdir(parents=True, exist_ok=True)
    with LABELS.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def swing_params(S, st) -> dict:
    return {**DEFAULTS, **(S.get("swings") or {}), "swing_units": "atr", "label_by_bars": True, **st["params"],
            "rules": [dict(r) for r in st.get("rules", [])]}


# ------------------------------------------------------------------ data

class Days:
    """3-minute bars per day, loaded once."""

    def __init__(self, S):
        self.S = S
        self.inst, self.p = instrument_config(S, "NQ")
        self.cache: dict = {}

    def get(self, d: date) -> pd.DataFrame | None:
        if d not in self.cache:
            try:
                self.cache[d] = resample(load_bars("NQ", self.inst, self.S, d), 3)
            except Exception as e:
                print(f"{d}: no data ({type(e).__name__})")
                self.cache[d] = None
        return self.cache[d]


def session_window(df, S, d: date, name: str):
    ds, de = trading_day_window(S, d)
    from recap.config import session_instances
    sessions = session_instances(S, pd.Timestamp(ds).to_pydatetime() - timedelta(days=1), pd.Timestamp(de).to_pydatetime())
    for a, b in session_blocks(sessions):
        if b > pd.Timestamp(ds) and a < pd.Timestamp(de) and block_name(a, sessions) == name:
            return a, b
    return None


def near(i: int, j: int, k: int = 2) -> bool:
    return abs(i - j) <= k


# ------------------------------------------------------------------ the tuner

_SWINGS: dict = {}


def score(params: dict, labels: list[dict], days: Days, S, detail: bool = False, complete: set | None = None):
    """How well swings drawn with `params` match the labels (see GRID/NOISE above)."""
    total, parts = 0.0, {"correct": 0, "missed": 0, "wrong": 0, "unseen": 0}
    by_session: dict = {}
    for r in labels:
        by_session.setdefault((r["date"], r["session"]), []).append(r)
    for (ds_, name), rows in by_session.items():
        d = date.fromisoformat(ds_)
        df = days.get(d)
        if df is None:
            continue
        idx = df.index
        ck = (ds_, json.dumps(params, sort_keys=True, default=str))     # every setting, rules included
        sw = _SWINGS.get(ck)
        if sw is None:
            sw = _SWINGS[ck] = find_swings(df, params)
        ends = [(s.start_idx, s.end_idx, s.confirm_idx) for s in sw]
        seen_marked = set()
        for r in rows:
            a, b = int(idx.searchsorted(pd.Timestamp(r["origin"]))), int(idx.searchsorted(pd.Timestamp(r["extreme"])))
            hit = next((k for k, (s0, e0, _) in enumerate(ends) if near(s0, a) and near(e0, b)), None)
            if hit is not None:
                seen_marked.add(hit)
            if r["verdict"] == "correct" and hit is not None:
                total += 1
                parts["correct"] += 1
            elif r["verdict"] == "missed" and hit is not None:
                total += 1.5
                parts["missed"] += 1
            elif r["verdict"] == "wrong" and hit is not None:
                total -= 1
                parts["wrong"] += 1
        win = session_window(df, S, d, name)
        if win and (complete is None or f"{ds_}|{name}" in complete):   # only sessions fully labelled
            ia, ib = int(idx.searchsorted(win[0])), int(idx.searchsorted(win[1]))
            extra = sum(1 for k, (_, _, c) in enumerate(ends) if ia <= c < ib and k not in seen_marked)
            total -= NOISE * extra
            parts["unseen"] += extra
    return (total, parts) if detail else total


def _with_rule(params: dict, rid: str, v) -> dict:
    out = dict(params)
    out["rules"] = [dict(r, v=v) if r["id"] == rid else dict(r) for r in params.get("rules") or []]
    return out


def tune(st: dict, labels: list[dict], days: Days, S) -> list[str]:
    """Coordinate search from the current settings over GRID (two steps either side) and over each
    kept rule's values (or off), on all labels. A change is kept only if it's worth at least
    MIN_GAIN. Returns what changed."""
    base = swing_params(S, st)
    comp = set(st["reviewed"])
    best = score(base, labels, days, S, complete=comp)
    changed = []
    for _ in range(3):                                   # a few passes: settings interact
        moved = False
        for key, values in GRID.items():
            cur = base.get(key, values[0])
            if isinstance(values[0], str):                  # a switch: try every option
                near_vals = values
            else:
                k = min(range(len(values)), key=lambda i: abs(values[i] - cur))
                near_vals = values[max(0, k - 2):k + 3]
            tried = [(score(dict(base, **{key: v}), labels, days, S, complete=comp), v)
                     for v in near_vals if v != cur]
            if tried:
                s_, v = max(tried, key=lambda x: x[0])
                if s_ >= best + MIN_GAIN:
                    base[key], best = v, s_
                    changed.append(f"{key} {cur} -> {v}")
                    moved = True
        for r in list(base.get("rules") or []):             # Claude's rules: their value, or off
            cur = r.get("v")
            tried = [(score(_with_rule(base, r["id"], v), labels, days, S, complete=comp), v)
                     for v in list(r.get("grid") or []) + [None] if v != cur]
            if tried:
                s_, v = max(tried, key=lambda x: x[0])
                if s_ >= best + MIN_GAIN:
                    base, best = _with_rule(base, r["id"], v), s_
                    changed.append(f"rule {r['id']} {cur} -> {'off' if v is None else v}")
                    moved = True
        if not moved:
            break
    if changed:
        st["params"] = {k: base[k] for k in GRID if k in base}
        st["rules"] = base.get("rules") or []
    return changed


# ------------------------------------------------------------------ Claude's rules

def label_table(st: dict, labels: list[dict], days: Days, S) -> list[dict]:
    """Every labelled swing with its RULE_FEATURES (drawn pools as the current settings draw them, and
    the missed swings), for Claude to look for patterns in."""
    params = swing_params(S, st)
    out = []
    for r in labels:
        d = date.fromisoformat(r["date"])
        df = days.get(d)
        if df is None:
            continue
        idx = df.index
        a, b = int(idx.searchsorted(pd.Timestamp(r["origin"]))), int(idx.searchsorted(pd.Timestamp(r["extreme"])))
        if not (0 <= a < b < len(df)):
            continue
        ref = pd.Series(atr(df, 14)).rolling(40, min_periods=1).mean().to_numpy()
        H, L = df["high"].to_numpy(), df["low"].to_numpy()
        up = H[b] - L[a] >= H[a] - L[b]
        sw = Swing(a, b, min(b + 1, len(df) - 1), float(L[a] if up else H[a]), float(H[b] if up else L[b]),
                   r.get("type") if r.get("type") in ("protection", "minor", "major") else
                   ("protection" if b - a <= params.get("protection_max_bars", 10) else "minor"))
        _score(sw, df, atr(df, 14))
        f = swing_features(sw, df, ref)
        out.append({"verdict": r["verdict"], "take": r.get("take"), "note": (r.get("note") or "")[:60],
                    **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in f.items()}})
    return out


def valid_rule(r: dict) -> dict | None:
    try:
        rid = re.sub(r"[^a-z0-9_]", "_", str(r["id"]).lower())[:40]
        when = [list(c) for c in r["when"]]
        if not when or len(when) > 4 or sum(1 for c in when if c[2] == "$v") != 1:
            return None
        for feat, op, val in when:
            if feat not in RULE_FEATURES or op not in RULE_OPS:
                return None
            if not isinstance(val, (int, float, str, bool)):
                return None
        grid = [g for g in r["grid"] if isinstance(g, (int, float)) and not isinstance(g, bool)][:8]
        if len(grid) < 2:
            return None
        return {"id": rid, "why": str(r.get("why", ""))[:200], "when": when, "grid": grid, "v": None}
    except Exception:
        return None


def propose_rules(st: dict, labels: list[dict], days: Days, S, use_claude: bool) -> list[str]:
    """Claude looks at all the labels and proposes up to 2 new rules; each is kept only if, at its
    best value, it fits the labels better by at least MIN_GAIN. Returns what happened."""
    if not use_claude:
        return []
    from recap.claude_caption import run_claude
    table = label_table(st, labels, days, S)
    cols = list(table[0].keys()) if table else []
    csv_rows = "\n".join([",".join(cols)] + [",".join(str(t[c]).replace(",", ";") for c in cols) for t in table[-400:]])
    prompt = (
        "You help tune a script that draws liquidity pools from price swings. Thomas labels the pools it draws "
        "as correct or wrong drawings (with notes), says which correct ones he'd take, and marks swings it missed. "
        "The script already has these settings: " + json.dumps(st["params"]) + ".\n"
        "Rules already kept: " + json.dumps([{k: r[k] for k in ('id', 'when', 'v')} for r in st.get('rules', [])]) + "\n"
        "Rules tried and rejected (don't repeat them): " + json.dumps(st.get("rejected_rules", [])[-12:]) + "\n\n"
        "A rule drops a swing when all its conditions hold. Conditions are [feature, op, value]; exactly one "
        "value must be \"$v\", the adjustable threshold, and 'grid' lists the values of $v to try (2-8 numbers). "
        f"Features: {json.dumps(RULE_FEATURES)}. Ops: {sorted(RULE_OPS)}.\n\n"
        "Labelled swings (verdict correct/wrong/missed; 'missed' ones should NOT be dropped):\n" + csv_rows + "\n\n"
        "Propose at most 2 new rules that would drop many 'wrong' swings and few 'correct' or 'missed' ones. "
        'Reply with JSON only: {"rules": [{"id": "short_name", "why": "...", "when": [...], "grid": [...]}]} '
        '(or {"rules": []} if nothing is worth trying).')
    text, why = run_claude(prompt, timeout=240)
    if not text:
        return [f"no rule proposals ({why})"]
    try:
        props = json.loads(re.search(r"\{.*\}", text, re.S).group(0)).get("rules", [])[:2]
    except Exception:
        return ["no rule proposals (reply wasn't JSON)"]
    comp = set(st["reviewed"])
    out = []
    for raw in props:
        r = valid_rule(raw)
        if r is None:
            out.append(f"rule proposal ignored (not valid): {str(raw)[:80]}")
            continue
        if any(x["id"] == r["id"] for x in st.get("rules", [])):
            r["id"] += "_2"
        base = swing_params(S, st)
        b0 = score(base, labels, days, S, complete=comp)
        base["rules"] = base["rules"] + [r]
        tried = [(score(_with_rule(base, r["id"], v), labels, days, S, complete=comp), v) for v in r["grid"]]
        best, v = max(tried, key=lambda x: x[0])
        if best >= b0 + MIN_GAIN:
            st.setdefault("rules", []).append(dict(r, v=v))
            out.append(f"new rule kept: {r['id']} = {v} ({r['why']}) match {pct(b0, labels)} -> {pct(best, labels)}")
        else:
            st.setdefault("rejected_rules", []).append({"id": r["id"], "when": r["when"], "grid": r["grid"],
                                                       "best_gain": round(best - b0, 1)})
            out.append(f"rule tried, not kept: {r['id']} (at best {pct(best, labels)} vs {pct(b0, labels)} now)")
    return out


# ------------------------------------------------------------------ Claude's lessons

def features(df, s0: int, e0: int) -> dict:
    a = pd.Series(atr(df, 14)).rolling(40, min_periods=1).mean().to_numpy()
    H, L = df["high"].to_numpy(), df["low"].to_numpy()
    up = H[e0] > L[s0]
    size = abs((H[e0] if up else L[e0]) - (L[s0] if up else H[s0]))
    return {"points": round(float(size)), "atr_multiple": round(float(size / max(a[e0], 1e-9)), 1),
            "candles": int(e0 - s0), "direction": "up" if up else "down"}


def update_lessons(session_rows: list[dict], days: Days, picked_verdicts: list[str]) -> str:
    from recap.claude_caption import run_claude
    cur = LESSONS.read_text(encoding="utf-8") if LESSONS.exists() else ""
    facts = []
    for r in session_rows:
        df = days.get(date.fromisoformat(r["date"]))
        if df is None:
            continue
        idx = df.index
        a, b = int(idx.searchsorted(pd.Timestamp(r["origin"]))), int(idx.searchsorted(pd.Timestamp(r["extreme"])))
        facts.append(dict(features(df, a, b), verdict=r["verdict"], type=r.get("type", ""), note=r.get("note", ""),
                          **({"would_take": r["take"]} if "take" in r else {})))
    totals: dict = {}
    for r in load_labels():
        totals[r["verdict"]] = totals.get(r["verdict"], 0) + 1
    prompt = (
        "You maintain the notes that teach Claude which pools Thomas (a liquidity-pool trader using the "
        "Quant X Compass) would draw, and which of those he would actually TAKE a trade from. He has just reviewed "
        "one more session: each pool the script drew is marked correct or wrong as a drawing (with his note), "
        "correct ones also say whether he'd take it ('would_take'), and 'missed' are swings he would have drawn "
        "that the script didn't. Sizes are in points and in multiples of recent volatility (ATR); candles = "
        "3-minute bars from the swing's start to its end.\n\n"
        f"Labels so far, all sessions: {json.dumps(totals)}.\n"
        f"Claude's picks this session were: {', '.join(picked_verdicts) or 'none'}.\n\n"
        f"This session:\n{json.dumps(facts, indent=1)}\n\n"
        f"Current notes:\n{cur or '(none yet)'}\n\n"
        "Rewrite the notes in two parts: '## Drawing' (what makes a swing worth a pool, what doesn't, how "
        "protection pools differ from swing pools) and '## Taking' (which correctly drawn pools he takes and "
        "which he leaves). Short bullets, each with how much evidence it rests on (counts of pools). Sharpen or "
        "drop lessons the new session contradicts. At most 50 lines, markdown, starting with "
        "'# Drawing lessons'. Reply with the notes only.")
    text, why = run_claude(prompt, timeout=180)
    if text and text.lstrip().startswith("#") and len(text) < 8000:
        LESSONS.write_text(text.strip() + "\n", encoding="utf-8")
        return "lessons updated"
    return f"lessons not updated ({why if not text else 'reply not in the expected form'})"


# ------------------------------------------------------------------ one session's pictures

def pool_facts(n: int, q, df, A, idx, hm, session_start) -> dict:
    """What a pool looked like when it was drawn (nothing after that)."""
    from recap.swings import Swing, _score
    sw = Swing(q.origin_idx, q.extreme_idx, q.ready_idx, float(q.origin), float(q.extreme), q.label)
    _score(sw, df, A)
    r = q.ready_idx
    seg = df[(idx >= session_start) & (idx <= idx[r])] if idx[r] >= session_start else df.iloc[max(0, r - 40):r + 1]
    hi, lo = float(seg["high"].max()), float(seg["low"].min())
    up = q.side == "buy"
    start_is = ("the session's low so far" if up and abs(q.origin - lo) < 0.01 else
                "the session's high so far" if not up and abs(q.origin - hi) < 0.01 else "inside the range")
    return {"pool": f"P{n}", "side": "bid (longs, below price)" if up else "offer (shorts, above price)",
            "type": q.label, "drawn_at": hm(min(r + 1, len(idx) - 1)),
            "swing": f"{hm(q.origin_idx)} {q.origin:.2f} -> {hm(q.extreme_idx)} {q.extreme:.2f}",
            "size_points": round(sw.size_points), "size_atr": round(float(sw.size_atr), 1),
            "candles": int(sw.bars), "deepest_pullback_inside": f"{round(100 * sw.retrace)}% of the swing",
            "straightness": round(float(sw.efficiency), 2),   # 1 = one clean push, low = choppy / sideways
            "swing_start_is": start_is,
            "pool_levels": [round(float(q.first), 2), round(float(q.far), 2)]}


def claude_pick_pools(name: str, facts: list[dict], use_claude: bool) -> tuple[list[str], str]:
    """The pools Claude thinks Thomas would draw (any number, none allowed)."""
    if not use_claude or not facts:
        return [], "Claude not used"
    from recap.claude_caption import run_claude
    lessons = LESSONS.read_text(encoding="utf-8") if LESSONS.exists() else "(none yet)"
    prompt = (
        f"The liquidity-pool script drew these pools in the {name} session, each described as it looked when it "
        "was drawn (nothing after). RogueTrader draws pools from clean, whole swings, and of those he only TAKES "
        "some: the ones worth trading. Pick every pool he would take a trade from, and only those (any number, "
        "none is fine).\n\n"
        f"What his labels have taught so far:\n{lessons}\n\n"
        f"Pools:\n{json.dumps(facts, indent=1)}\n\n"
        'Reply with JSON only: {"pools": ["P1", ...], "why": "one or two short sentences"}')
    text, why = run_claude(prompt, timeout=180)
    if not text:
        return [], why
    try:
        out = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        valid = {f["pool"] for f in facts}
        return [x for x in out.get("pools", []) if x in valid], str(out.get("why", ""))[:300]
    except Exception:
        return [], "Claude's reply wasn't JSON"


def draw_session(d: date, name: str, df, S, st, out: Path, use_claude: bool):
    """Training pictures for one session, pools only (no positions, executions or P&L): the script's
    every pool, and the pools Claude would draw. Returns (pool rows, script picture, Claude picture)."""
    inst, p = instrument_config(S, "NQ")
    ds, de = trading_day_window(S, d)
    _, pools, info = run_pool_book(df, S, p, swing_params(S, st), ds)
    idx = df.index
    blk = next(((a, b) for a, b in session_blocks(info["sessions"])
                if b > pd.Timestamp(ds) and a < pd.Timestamp(de) and block_name(a, info["sessions"]) == name), None)
    if blk is None:
        return None
    a, b = blk
    ia, ib = int(idx.searchsorted(a)), int(idx.searchsorted(b)) - 1
    if ib - ia < 20:
        return None
    exp = info.get("expiry") or {}
    order = sorted([q for q in pools if idx[min(q.ready_idx + 1, len(idx) - 1)] < b
                    and (exp.get(id(q)) is None or exp[id(q)] > a) and (q.end_idx is None or idx[q.end_idx] >= a)],
                   key=lambda q: q.ready_idx)
    if not order:
        return None
    labels = {id(q): f"P{k}" for k, q in enumerate(order, 1)}
    hm = lambda i: (f"{to_display(idx[i], S):%a %H:%M}" if to_display(idx[i], S).date() != d   # noqa: E731
                    else f"{to_display(idx[i], S):%H:%M}")
    A = atr(df, 14)
    facts = [pool_facts(k, q, df, A, idx, hm, a) for k, q in enumerate(order, 1)]
    chosen, why = claude_pick_pools(name, facts, use_claude)
    picked = [q for q in order if labels[id(q)] in chosen]
    sc = next((x for a0, b0, x, *_ in info.get("block_scales") or [] if a0 == a), None)
    rec = SessionRecap(name, a, b)
    rec.scale = sc if sc is not None else info.get("scale")
    rec.fit = sc is not None and bool(info.get("fit"))
    rec.projections = info.get("projections") or []
    rec.range_levels = info.get("projection_levels")
    stem = f"{d.isoformat()}_{name.lower().replace(' + ', '_').replace(' ', '_')}"
    a_png, b_png = out / f"{stem}_script.png", out / f"{stem}_claude.png"
    render_session(df, rec, S, d, a_png, items=[], label="TRAINING: EVERY POOL THE SCRIPT DREW",
                   pool_labels=labels, window=(ia, ib), extra_pools=order, coords=True, no_pnl=True,
                   caption=f"{len(order)} pools. Dashed boxes, numbered in the order they were drawn.")
    render_session(df, rec, S, d, b_png, items=[], label="TRAINING: POOLS CLAUDE WOULD DRAW",
                   pool_labels=labels, window=(ia, ib), extra_pools=picked, coords=True, no_pnl=True,
                   caption=(f"Claude: {', '.join(chosen) or 'none'}. {why}"))
    rows = [{"pool": labels[id(q)], "side": "bid" if q.side == "buy" else "offer", "type": q.label,
             "drawn": f["drawn_at"], "swing": f["swing"], "size": f"{f['size_points']} pts / {f['size_atr']} ATR / "
             f"{f['candles']} candles", "origin": idx[q.origin_idx].isoformat(), "extreme": idx[q.extreme_idx].isoformat(),
             "claude_picked": labels[id(q)] in chosen} for q, f in zip(order, facts)]
    return rows, a_png, b_png


# ------------------------------------------------------------------ importing earlier labels

def import_labels(folder: Path, days: Days, S, st) -> None:
    """pools.csv / sessions.csv / missed.json from tools/label_compare.py -> labels.jsonl."""
    pools = list(csv.DictReader((folder / "pools.csv").open(encoding="utf-8-sig")))
    sessions = list(csv.DictReader((folder / "sessions.csv").open(encoding="utf-8-sig")))
    missed = json.loads((folder / "missed.json").read_text(encoding="utf-8")) if (folder / "missed.json").exists() else []
    done = {(s["date"], s["session"]) for s in sessions if s.get("labelled") == "yes"}
    some = {(r["date"], r["session"]) for r in pools if r.get("verdict")} | done   # partly labelled too
    days_of_week = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    out, skipped = [], 0
    for r in pools:
        if not r.get("verdict") or (r["date"], r["session"]) not in some:
            continue
        d = date.fromisoformat(r["date"])
        df = days.get(d)
        m = re.match(r"(?:(\w{3}) )?(\d\d:\d\d) [\d.]+ -> (?:(\w{3}) )?(\d\d:\d\d) [\d.]+", r["swing"])
        if df is None or not m:
            skipped += 1
            continue
        disp = {}
        for i, ts in enumerate(df.index):
            t = to_display(ts, S)
            disp[(t.date(), f"{t:%H:%M}")] = i

        def find(wd, hm):
            dd = d
            if wd:
                back = (d.weekday() - days_of_week.index(wd)) % 7 or 7
                dd = d - timedelta(days=back)
            return disp.get((dd, hm))
        a, b = find(m.group(1), m.group(2)), find(m.group(3), m.group(4))
        if a is None or b is None:
            skipped += 1
            continue
        out.append({"date": r["date"], "session": r["session"], "origin": df.index[a].isoformat(),
                    "extreme": df.index[b].isoformat(), "type": r["type"], "side": r["side"],
                    "verdict": r["verdict"], "note": r.get("notes", ""), "source": folder.name})
    for m in missed:
        if (m["date"], m["session"]) in some:
            out.append({"date": m["date"], "session": m["session"], "origin": m["start"], "extreme": m["end"],
                        "type": m.get("kind", ""), "side": "", "verdict": "missed", "note": m.get("note", ""),
                        "source": folder.name})
    have = {(r["date"], r["session"], r["origin"], r["extreme"], r.get("source")) for r in load_labels()}
    out = [r for r in out if (r["date"], r["session"], r["origin"], r["extreme"], r["source"]) not in have]
    add_labels(out)
    for key in sorted(done):
        k = f"{key[0]}|{key[1]}"
        if k not in st["reviewed"]:
            st["reviewed"].append(k)
    save_state(st)
    print(f"imported {len(out)} labels from {len(some)} sessions, {len(done)} of them fully labelled "
          f"({skipped} pool rows couldn't be matched)")


# ------------------------------------------------------------------ the loop

def pct(score_: float, labels: list[dict]) -> str:
    """A match score as a share of the best possible: every correct pool and missed swing drawn,
    nothing wrong, nothing extra."""
    best = sum(1 for r in labels if r["verdict"] == "correct") + 1.5 * sum(1 for r in labels if r["verdict"] == "missed")
    return f"{100 * score_ / max(best, 1):.0f}%"


def four_lines(entries: list[dict], indent: str = "  ") -> str:
    """Thomas's four figures, from sessions judged before the settings learnt from them."""
    c = sum(e.get("correct", 0) for e in entries)
    w = sum(e.get("wrong", 0) for e in entries)
    m = sum(e.get("missed", 0) for e in entries)
    cl = [e for e in entries if "claude_right" in e]
    r_ = sum(e["claude_right"] for e in cl)
    w_ = sum(e["claude_wrong"] for e in cl)
    l_ = sum(e["claude_left_out"] for e in cl)
    pc = lambda a, b: f"{100 * a / b:.0f}%" if b else "-"          # noqa: E731
    rows = [("Pools selected match script drawings", c, c + w, "select"),
            ("Pools missed by script", m, c + m, "script_missed"),
            ("Pools drawn incorrectly by script", w, c + w, "script_wrong"),
            ("Taken pools match Claude's choices", r_, r_ + w_, "claude_match"),
            ("Taken pools missed by Claude", l_, r_ + l_, "claude_missed")]
    return "\n".join(f"{indent}{name:<38}{pc(a, b):>5}   {'(Target: ' + TARGETS[k] + ')':<22}({a} of {b})"
                     for name, a, b, k in rows)


# Where each figure should sit, over the last 5 sessions, before the trained settings go live
TARGETS = {"select": "90%+", "script_missed": "5% or less", "script_wrong": "10% or less",
           "claude_match": "85%+", "claude_missed": "15% or less"}
TARGET_CHECK = {"select": (">=", 90), "script_missed": ("<=", 5), "script_wrong": ("<=", 10),
                "claude_match": (">=", 85), "claude_missed": ("<=", 15)}
READY_STREAK = 5


def figures(entries: list[dict]) -> dict:
    """The five figures (percent, or None when there's nothing to count yet)."""
    c = sum(e.get("correct", 0) for e in entries)
    w = sum(e.get("wrong", 0) for e in entries)
    m = sum(e.get("missed", 0) for e in entries)
    cl = [e for e in entries if "claude_right" in e]
    r_ = sum(e["claude_right"] for e in cl)
    w_ = sum(e["claude_wrong"] for e in cl)
    l_ = sum(e["claude_left_out"] for e in cl)
    f = lambda a, b: 100 * a / b if b else None                    # noqa: E731
    return {"select": f(c, c + w), "script_missed": f(m, c + m), "script_wrong": f(w, c + w),
            "claude_match": f(r_, r_ + w_), "claude_missed": f(l_, r_ + l_)}


def targets_met(entries: list[dict]) -> bool:
    for k, v in figures(entries).items():
        op, t = TARGET_CHECK[k]
        if v is None or (v < t if op == ">=" else v > t):
            return False
    return True


def streak_line(st: dict) -> str:
    n = st.get("streak", 0)
    return (f"  [{n}/{READY_STREAK}] sessions in a row with every target met (last-5-session figures)"
            + ("  -> ready to promote: tell Claude 'promote'" if n >= READY_STREAK else ""))


DITTO = {'"', "''", '""', "ditto", "same", "same as above", "\u201d", "\u201c"}


def label_one(view, lc, rows: list[dict], left: Path, right: Path | None, title: str):
    """Interactive labelling of one session's pools. Returns (labels, missed, stop)."""
    view.show(title, left, right)
    missed = []
    answers: dict = {}                               # pool index -> its label (skipped pools have none)
    k = 0
    while k < len(rows):
        p = rows[k]
        picked = "   [Claude would draw it]" if p["claude_picked"] else ""
        print(f"  {p['pool']:>4}  {p['side']:<5} {p['type']:<10} drawn {p['drawn']:<9} swing {p['swing']}\n"
              f"        {p['size']}{picked}")
        a = lc.ask("        t = right & I'd take it, c = right, wouldn't take, w = wrong, s = skip, "
                   "u = undo the last answer, q = quit [t/c/w/s/u/q] ", "tcwsuq")
        if a == "u":                                 # back to the previous pool, its answer cleared
            if k == 0:
                print("        nothing to undo yet")
                continue
            k -= 1
            answers.pop(k, None)
            print(f"        undone: {rows[k]['pool']} again")
            continue
        if a == "q":
            view.close()
            return [answers[i] for i in sorted(answers)], missed, True
        if a in "tcw":
            note = lc.gui_input("        why (optional, Enter to skip; \" = same as the last one): ").strip() if a == "w" else ""
            if note.lower() in DITTO:                    # ditto: the last note given in this session
                note = next((answers[i]["note"] for i in sorted(answers, reverse=True) if answers[i].get("note")), "")
            answers[k] = dict(p, verdict="wrong" if a == "w" else "correct", take=(a == "t"), note=note)
        k += 1
    out = [answers[i] for i in sorted(answers)]
    print("  Pools the script missed: m = click one (start, then end, on the left picture), Enter when done")
    while True:
        a = lc.gui_input("  missed: ").strip().lower()
        if not a:
            break
        if a != "m":
            print("        (type m to click one; descriptions can't be learnt from)")
            continue
        sw = view.click_swing()
        if sw is None:
            continue
        (t0, iso0, p0), (t1, iso1, p1) = sw
        kind = "protection" if lc.ask("        protection or swing? [p/s] ", "ps") == "p" else "swing"
        note = lc.gui_input("        note (optional): ").strip()
        missed.append({"origin": iso0, "extreme": iso1, "type": kind, "note": note})
        print(f"        saved: {kind} {t0} {p0:,.2f} -> {t1} {p1:,.2f}")
    view.close()
    return out, missed, False


def status(st, labels, days, S) -> None:
    tot, parts = score(swing_params(S, st), labels, days, S, detail=True, complete=set(st['reviewed'])) if labels else (0, {})
    counts: dict = {}
    for r in labels:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print(f"sessions reviewed: {len(st['reviewed'])}   labels: {counts}")
    print(f"training settings: {st['params']}")
    if labels:
        print(f"with them: draws {parts['correct']} of {counts.get('correct', 0)} correct pools, "
              f"{parts['missed']} of {counts.get('missed', 0)} missed swings, still draws {parts['wrong']} of "
              f"{counts.get('wrong', 0)} wrong ones, plus {parts['unseen']} pools you haven't seen")
        best = counts.get("correct", 0) + 1.5 * counts.get("missed", 0)
        print(f"match score {tot:.1f} of a possible {best:.1f} ({100 * tot / max(best, 1):.0f}%): +1 per correct pool "
              f"drawn, +1.5 per missed swing drawn, -1 per wrong pool drawn, -0.15 per pool you never judged")
    log = st.get("sessions_log", [])
    if log:
        print("new sessions, judged before the settings learnt from them (correct / wrong / missed):")
        for e in log[-10:]:
            print(f"  {e['session']}: {e['correct']} / {e['wrong']} / {e['missed']}")
        print(f"last {min(5, len(log))} sessions:")
        print(four_lines(log[-5:]))
        print(streak_line(st))
        print(f"all {len(log)} sessions:")
        print(four_lines(log))
    for c in st["changes"][-8:]:
        print(f"  {c['after']}: {', '.join(c['changes'])}"
              + (f"  (match {pct(c['before'], labels)} -> {pct(c['score'], labels)} on today's labels)"
                 if c.get("before") else ""))
    for r in st.get("rules", []):
        print(f"  rule {r['id']}: {'off' if r.get('v') is None else r['v']}  when {r['when']}  ({r.get('why', '')})")
    if st.get("rejected_rules"):
        print(f"  {len(st['rejected_rules'])} rule proposal(s) tried and not kept")
    print(f"Claude's lessons: {LESSONS} ({'written' if LESSONS.exists() else 'none yet'})")


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start")
    ap.add_argument("--to", dest="end")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--import-labels", help="a tools/compare_month.py folder that has been labelled")
    ap.add_argument("--no-claude", action="store_true", help="scripted picks, no lesson updates")
    ap.add_argument("--propose", action="store_true", help="ask Claude for new rules from all labels now")
    args = ap.parse_args()
    S = load_settings()
    import recap.render.session_chart as sc
    sc.DEALER_BUBBLES = False
    st = load_state(S)
    days = Days(S)
    if args.import_labels:
        import_labels(Path(args.import_labels), days, S, st)
        labels = load_labels()
        changed = tune(st, labels, days, S)
        if changed:
            st["changes"].append({"after": "import", "changes": changed, "before": 0.0,
                                  "score": score(swing_params(S, st), labels, days, S, complete=set(st['reviewed']))})
            save_state(st)
            print("settings tuned on the imported labels: " + ", ".join(changed))
        return 0
    if args.status:
        status(st, load_labels(), days, S)
        return 0
    if args.propose:
        for line in propose_rules(st, load_labels(), days, S, True):
            print(line)
        changed = tune(st, load_labels(), days, S)
        if changed:
            print("settings changed: " + ", ".join(changed))
        save_state(st)
        return 0
    if not (args.start and args.end):
        ap.error("--from and --to are needed (or --status / --import-labels)")
    import label_compare as lc
    view = lc.Viewer()
    lc.VIEW = view
    out = TRAIN / "pictures"
    out.mkdir(parents=True, exist_ok=True)
    d, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    while d <= end:
        if d.weekday() >= 5:
            d += timedelta(days=1)
            continue
        df = days.get(d)
        if df is None:
            d += timedelta(days=1)
            continue
        for name in SESSION_ORDER:
            st = load_state(S)                    # pick up changes made outside this run (e.g. by Claude Code)
            key = f"{d.isoformat()}|{name}"
            if key in st["reviewed"]:
                continue
            got = draw_session(d, name, df, S, st, out, use_claude=not args.no_claude)
            if got is None:
                st["reviewed"].append(key)
                save_state(st)
                continue
            rows, left, right = got
            if not rows:
                st["reviewed"].append(key)
                save_state(st)
                continue
            print(f"\n=== {d}  {name}: {len(rows)} pools (training settings: "
                  + ", ".join(f"{k} {v}" for k, v in st["params"].items()) + ")")
            labs, missed, stop = label_one(view, lc, rows, left, right, f"{d} {name}")
            new = [{"date": d.isoformat(), "session": name, "origin": r["origin"], "extreme": r["extreme"],
                    "type": r["type"], "side": r["side"], "verdict": r["verdict"], "note": r["note"],
                    "take": r["take"], "claude_picked": r["claude_picked"], "source": "train_loop"} for r in labs]
            new += [{"date": d.isoformat(), "session": name, "origin": m["origin"], "extreme": m["extreme"],
                     "type": m["type"], "side": "", "verdict": "missed", "note": m["note"], "source": "train_loop"}
                    for m in missed]
            add_labels(new)
            if stop:
                print("Saved what you labelled. Run the same command to carry on (this session comes back).")
                return 0
            st["reviewed"].append(key)
            # How the settings did on this session BEFORE learning from it (the honest check)
            nc = sum(1 for r in labs if r["verdict"] == "correct")
            nw = sum(1 for r in labs if r["verdict"] == "wrong")
            # Claude is judged on the pools you'd TAKE (t), the script on correct drawing (t or c)
            cp = sum(1 for r in labs if r["claude_picked"] and r["take"])
            cw = sum(1 for r in labs if r["claude_picked"] and not r["take"])
            cm = sum(1 for r in labs if not r["claude_picked"] and r["take"])
            st.setdefault("sessions_log", []).append({"session": key, "correct": nc, "wrong": nw, "missed": len(missed),
                                                      "claude_right": cp, "claude_wrong": cw, "claude_left_out": cm,
                                                      "params": dict(st["params"])})
            print("  This session (before learning from it):")
            print(four_lines([st["sessions_log"][-1]], indent="    "))
            print("  Last 5 sessions:")
            print(four_lines(st["sessions_log"][-5:], indent="    "))
            st["streak"] = st.get("streak", 0) + 1 if targets_met(st["sessions_log"][-5:]) else 0
            st["sessions_log"][-1]["streak"] = st["streak"]
            print(streak_line(st))
            this_session = {"correct": nc, "wrong": nw, "missed": len(missed)}
            # Learn from everything so far
            labels = load_labels()
            before = score(swing_params(S, st), labels, days, S, complete=set(st['reviewed']))
            print("  learning...")
            changed = tune(st, labels, days, S)
            after = score(swing_params(S, st), labels, days, S, complete=set(st['reviewed']))
            if changed:
                st["changes"].append({"after": key, "changes": changed, "before": before, "score": after})
                print("  settings changed: " + ", ".join(changed) + f"  (match {pct(before, labels)} -> {pct(after, labels)})")
            else:
                print(f"  settings kept (match {pct(after, labels)})")
            if not args.no_claude:
                for line in propose_rules(st, labels, days, S, True):
                    print("  " + line)
                if any(r.get("v") is not None for r in st.get("rules", [])):
                    more = tune(st, labels, days, S)              # kept rules may shift the other settings
                    if more:
                        print("  settings changed: " + ", ".join(more))
                picked = [r["verdict"] for r in labs if r["claude_picked"]]
                print("  " + update_lessons(new, days, picked))
            save_state(st)
        d += timedelta(days=1)
    print("\nEnd of the range. python tools\\train_loop.py --status shows what's been learnt.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
