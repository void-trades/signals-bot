"""Teach Claude which of the script's pools were RELEVANT to what price did, one session at a time.

  python tools\\relevance_loop.py --from 2025-11-03 --to 2025-11-28
  python tools\\relevance_loop.py --status

The script draws its pools exactly as trained (research/training/state.json, never changed here).
Once a session is finished, Claude looks back over the whole of it, price and every pool, and picks
only the pools price actually respected: a bigger pool from an earlier session that held, a pool
price pulled back to and rejected from, a pool price sat in or just under/over for a while. Pools
that ended up irrelevant to what price did are left out. Two more kinds count as relevant (v2):
pools price never touched but ran from as it came close (a protection pool front-run before a rally
shows the stronger side), and larger-swing pools unbroken at the end of the session, to be left on
the chart as anchors for the next one (the script itself still expires pools with their session), and
"target" pools: the opposite-side pool drawn from the swing that brought price into a pool, the take
profit for a trade from it once executions are added. No executions or P&L yet.

Each round:
  1. One window: the script's pools (left, numbered P1..Pn) and Claude's picks (right).
  2. In PowerShell you label only Claude's picks:
       t = relevant and I'd take a trade from it   c = relevant, wouldn't take it
       w = not relevant (asks why)                 u = undo the last answer   q = save and stop
  3. Then the pools Claude missed, by their number on the LEFT chart and why, e.g.
       4 held the London low twice
     It asks whether you'd take each one. u removes the last one, Enter when done.
     Pools you don't mention count as agreed: not relevant.
  4. Learning, from all your labels so far: a small model fitted to your verdicts scores every pool
     ("pools like this were relevant N% of the time") and Claude rewrites its relevance lessons
     (vault/Relevance.md). Both go into Claude's next picks.

The t labels are kept for when executions are added back: Claude will then pick the trades from the
relevant pools, also looking back over the whole session.

State: research/relevance/state.json, labels: research/relevance/labels.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from recap.config import ROOT, instrument_config, load_settings, to_display, trading_day_window  # noqa: E402
from recap.geometry import atr  # noqa: E402
from recap.poolbook import run_pool_book  # noqa: E402
from recap.recap_select import SessionRecap, block_name, session_blocks  # noqa: E402
from recap.render.session_chart import render_session  # noqa: E402

import train_loop as tl  # noqa: E402  (the script's frozen training settings, data loading, pool facts)

REL = ROOT / "research" / "relevance"
STATE = REL / "state.json"
LABELS = REL / "labels.jsonl"
LESSONS = ROOT / "vault" / "Relevance.md"
SESSION_ORDER = tl.SESSION_ORDER

# Thomas's description, the starting point before any labels
BASELINE = """\
A pool is RELEVANT when price, looking back over the whole session, clearly respected it:
- a larger pool from an earlier session that held when price reached it;
- price pulled back into a pool and rejected off it (a clear move away afterwards);
- price sat inside a pool, or just under an offer pool / just over a bid pool, for a while.
- price never touched it but came close and then ran away from it hard: a protection pool left
  untouched before a rally (or a sell-off) shows the stronger side and the move that followed;
- a pool from a larger swing (minor/major, not a small protection) that price had not broken by the
  end of the session, even untouched: it can anchor price in the next session, so it should stay drawn.
- a "target": the pool on the opposite side drawn from the same swing that brought price into a pool.
  E.g. price swings down into a bid pool; the offer pool drawn from that swing down is the bid
  pool's target (where a long from the bid pool would take profit). Its facts say target_for.
Always pick the protection pool off the session's high and the one off its low (protects_session says
which): the first swing off the extreme. They are looked for in every session, whatever price did there;
kind "session protection".
Do not choose a pool if its origin sits in a small pullback in an aggressive swing: a pool drawn from a
higher low / lower high inside a bigger move the same way (origin_in_pullback_of names the bigger swing's
pool and how much of it the dip gave back). The bigger swing's own pool is the one that matters.
Likewise, do not choose a pool whose swing ends at a candle low/high inside a bigger swing
(ends_inside_bigger_swing_of): only the pool drawn to the actual low/high the swing reaches counts,
even if the others hold.
Say which kind each pick is: "session protection", "respected", "front-run", "anchor" or "target".
A pool is NOT relevant when price ignored it: never reached it, or sliced straight through with no
reaction, or it played no part in what price actually did that session.
Pick only the relevant ones (any number, none is fine)."""

TARGETS = {"precision": ("Claude's picks that were relevant", ">=", 85, "85%+"),
           "missed": ("Relevant pools missed by Claude", "<=", 15, "15% or less")}
READY_STREAK = 5


# ------------------------------------------------------------------ state and labels

def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"reviewed": [], "sessions_log": [], "streak": 0}


def save_state(st: dict) -> None:
    REL.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=2), encoding="utf-8")


def load_labels() -> list[dict]:
    if not LABELS.exists():
        return []
    return [json.loads(x) for x in LABELS.read_text(encoding="utf-8").splitlines() if x.strip()]


def add_labels(rows: list[dict]) -> None:
    REL.mkdir(parents=True, exist_ok=True)
    with LABELS.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ------------------------------------------------------------------ what price did at each pool

def interaction(q, df, A, ia: int, ib: int) -> dict:
    """How price treated pool `q` during the session (bars ia..ib), in hindsight.
    Bid pools sit below price (expect support), offer pools above (expect resistance). Counting
    stops when a candle closes through the far side of the pool (broken)."""
    lo, hi = sorted((float(q.first), float(q.far)))
    height = max(hi - lo, 1e-9)
    buy = q.side == "buy"
    # Hindsight (Thomas, 4 Dec): the pool's levels exist once its swing has ended, so touches count from
    # the candle after the swing's end, not from when the script confirmed the swing (it can confirm late,
    # after price has already come back through the pool: 10 Nov NY P20)
    start = max(ia, int(getattr(q, "extreme_idx", q.ready_idx)) + 1)
    H, L, C = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    a_ = float(np.asarray(A)[min(ib, len(A) - 1)]) or 1.0
    visits, inside, near, first_touch, broke_at, deepest = 0, 0, 0, None, None, 0.0
    in_visit, best_away, visit_start = False, 0.0, None
    for i in range(start, ib + 1):
        touch = L[i] <= hi if buy else H[i] >= lo
        if touch:
            if first_touch is None:
                first_touch = i
            if not in_visit:
                visits += 1
                visit_start = i
            in_visit = True
            pen = (hi - L[i]) if buy else (H[i] - lo)
            deepest = max(deepest, min(pen / height, 1.0))
        else:
            in_visit = False
        if lo <= C[i] <= hi:
            inside += 1
        elif (buy and hi < C[i] <= hi + height) or (not buy and lo - height <= C[i] < lo):
            near += 1
        if (buy and C[i] < lo) or (not buy and C[i] > hi):
            broke_at = i
            break
        # the reaction: how far price moved away from the pool within REACTION_BARS of a visit starting
        if visit_start is not None and i - visit_start <= REACTION_BARS:
            best_away = max(best_away, (H[i] - hi) if buy else (lo - L[i]))
    end = broke_at if broke_at is not None else ib
    # The closest price came (0 once touched) and how far it ran away from the pool afterwards
    dist = (L[start:end + 1] - hi) if buy else (lo - H[start:end + 1])
    if len(dist):
        j = start + int(np.argmin(dist))
        closest = max(0.0, float(dist.min()))
        stop = min(end, j + 2 * REACTION_BARS)
        ran = float((H[j:stop + 1].max() - L[j]) if buy else (H[j] - L[j:stop + 1].min()))
    else:
        j, closest, ran = None, None, 0.0
    return {
        "from_earlier_session": int(q.ready_idx) < ia,
        "reached": first_touch is not None,
        "separate_visits": visits,
        "deepest_into_pool": "through it" if broke_at is not None else f"{round(100 * deepest)}% of its height",
        "candles_closing_inside": inside,
        "candles_closing_just_outside_on_the_approach_side": near,
        "broke": broke_at is not None,
        "rejection_points": round(best_away) if first_touch is not None else 0,
        "rejection_atr": round(best_away / a_, 1) if first_touch is not None else 0.0,
        "candles_live_in_session": max(0, end - start + 1),
        "closest_approach_points": None if closest is None else round(closest),
        "closest_approach_atr": None if closest is None else round(closest / a_, 1),
        "closest_approach_pool_heights": None if closest is None else round(closest / height, 1),
        "ran_after_closest_points": round(ran),
        "ran_after_closest_atr": round(ran / a_, 1),
        "_closest_at": j,
        "_first_touch": first_touch, "_broke_at": broke_at,
    }


REACTION_BARS = 20         # 1 hour of 3-minute candles
TARGET_SLACK = 2           # candles between the turn at a pool and the end of the swing a target is drawn from

FEATURES = ["from_earlier_session", "reached", "separate_visits", "candles_closing_inside",
            "candles_closing_just_outside_on_the_approach_side", "broke", "rejection_atr",
            "size_atr", "is_protection", "candles_live_in_session", "closest_approach_atr",
            "ran_after_closest_atr", "unbroken_at_session_end", "is_target", "pullback_share_of_bigger_swing",
            "end_bounce_share"]


def feature_row(f: dict) -> list[float]:
    x = dict(f, is_protection=str(f.get("type", "")).lower().startswith("prot"), is_target=bool(f.get("target_for")))
    return [float(x.get(k) or 0) for k in FEATURES]


def baseline_relevant(f: dict) -> bool:
    """Scripted stand-in for Claude (--no-claude) and Thomas's description as a rule."""
    if f.get("protects_session"):
        return True                                      # the session high/low's protection pool: always
    if (f.get("pullback_share_of_bigger_swing") or 1.0) <= PULLBACK_SHARE:
        return False                                     # small pullback inside an aggressive swing
    if f.get("ends_inside_bigger_swing_of"):
        return False                                     # drawn to a candle inside a bigger swing, not its end
    if not f["reached"]:
        front_run = (str(f.get("type", "")).lower().startswith("prot")
                     and (f.get("closest_approach_pool_heights") or 99) <= 1.0
                     and (f.get("ran_after_closest_atr") or 0) >= 3.0)
        anchor = (f.get("unbroken_at_session_end") and not str(f.get("type", "")).lower().startswith("prot")
                  and (f.get("size_atr") or 0) >= 6)
        return bool(front_run or anchor)
    sat = f["candles_closing_inside"] + f["candles_closing_just_outside_on_the_approach_side"] >= 6
    rejected = f["rejection_atr"] >= 2.0
    held_big = f["from_earlier_session"] and not f["broke"]
    return bool(rejected or sat or held_big)


class Learnt:
    """Logistic regression on Thomas's verdicts (relevant = 1). Gives each pool a 'pools like this were
    relevant N% of the time' score. Needs 30+ labels with both outcomes."""

    def __init__(self, labels: list[dict]):
        rows = [r for r in labels if r.get("facts")]
        self.n = len(rows)
        y = np.array([1.0 if r["relevant"] else 0.0 for r in rows])
        self.ok = self.n >= 30 and 0 < y.sum() < self.n
        if not self.ok:
            return
        X = np.array([feature_row(r["facts"]) for r in rows])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        w, b = np.zeros(Z.shape[1]), 0.0
        for _ in range(3000):
            p = 1 / (1 + np.exp(-(Z @ w + b)))
            g = p - y
            w -= 0.1 * (Z.T @ g / self.n + 0.05 * w)
            b -= 0.1 * g.mean()
        self.w, self.b = w, b
        self.accuracy = float(((1 / (1 + np.exp(-(Z @ w + b))) >= 0.5) == (y == 1)).mean())

    def prob(self, f: dict) -> float | None:
        if not self.ok:
            return None
        z = (np.array(feature_row(f)) - self.mu) / self.sd
        return float(1 / (1 + np.exp(-(z @ self.w + self.b))))

    def summary(self) -> str:
        if not self.ok:
            return f"not fitted yet ({self.n} labels; needs 30 with both verdicts)"
        top = sorted(zip(FEATURES, self.w), key=lambda t: -abs(t[1]))[:5]
        return (f"fitted on {self.n} labels, agrees with you on {100 * self.accuracy:.0f}% of them; "
                "weighs most: " + ", ".join(f"{k} ({'+' if v > 0 else '-'})" for k, v in top))


# ------------------------------------------------------------------ Claude

def run_claude_image(prompt: str, image: Path | None, timeout: int = 240) -> tuple[str | None, str]:
    """Claude Code headless with the chart picture in its (otherwise empty) folder, allowed to Read it."""
    from recap.claude_caption import NO_WINDOW, run_claude
    exe = shutil.which("claude")
    if not exe or image is None or not image.exists():
        return run_claude(prompt, timeout=timeout)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(image, Path(tmp) / "chart.png")
        try:
            r = subprocess.run([exe, "-p", "--output-format", "json", "--max-turns", "4", "--allowedTools", "Read"],
                               input="First open chart.png in this folder with the Read tool and look at it.\n\n" + prompt,
                               capture_output=True, text=True, timeout=timeout, cwd=tmp, encoding="utf-8",
                               creationflags=NO_WINDOW)
        except subprocess.TimeoutExpired:
            return None, "Claude took too long"
    try:
        out = json.loads(r.stdout)
        text = str(out.get("result", "")).strip()
        if out.get("is_error") or not text:
            return run_claude(prompt, timeout=timeout)       # try once more without the picture
        return text, "ok"
    except (json.JSONDecodeError, AttributeError):
        return run_claude(prompt, timeout=timeout)


def price_path(df, ia: int, ib: int, S) -> str:
    """The session as 15-minute candles (UK time), for Claude."""
    seg = df.iloc[ia:ib + 1]
    r = seg.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return "\n".join(f"{to_display(t, S):%H:%M} O {o:.2f} H {h:.2f} L {l:.2f} C {c:.2f}"
                     for t, (o, h, l, c) in zip(r.index, r[["open", "high", "low", "close"]].to_numpy()))


def lessons_text() -> str:
    return LESSONS.read_text(encoding="utf-8") if LESSONS.exists() else "(none yet)"


def baseline_kinds(facts: list[dict]) -> dict:
    """Respected / front-run / anchor by baseline_relevant, then targets of the relevant pools."""
    out = _baseline_kinds(facts)
    for f in facts:
        if f["pool"] not in out and any(t in out for t in f.get("target_for") or []):
            out[f["pool"]] = "target"
    return out


def _baseline_kinds(facts: list[dict]) -> dict:
    return {f["pool"]: ("session protection" if f.get("protects_session") else "respected" if f["reached"] else "front-run" if not f.get("unbroken_at_session_end")
                        or str(f.get("type", "")).lower().startswith("prot") else "anchor")
            for f in facts if baseline_relevant(f)}


def claude_pick(name: str, facts: list[dict], path: str, image: Path, use_claude: bool) -> tuple[dict, str]:
    if not use_claude:
        return baseline_kinds(facts), "scripted baseline (no Claude)"
    show = [{k: v for k, v in f.items() if not k.startswith("_")} for f in facts]
    prompt = (
        f"This is a finished {name} session on NQ futures (3-minute candles) with every liquidity pool the script "
        "drew, numbered P1, P2... in the order they were drawn. You are looking back over the WHOLE session: "
        "hindsight is the point. Pick only the pools that turned out RELEVANT to what price actually did.\n\n"
        f"RogueTrader's description:\n{BASELINE}\n\n"
        f"What his labels have taught so far:\n{lessons_text()}\n\n"
        "Each pool's facts say what price did there (target_for: the pools it is the opposite-side target of; "
        "targets: its own targets and whether price got there; closest_approach / ran_after_closest: how near price came and "
        "how far it ran away afterwards; unbroken_at_session_end: price never closed through it). 'past_labels_say' (when present) is how often pools like it "
        "were relevant in his labels so far: a strong hint, not a rule.\n"
        f"Pools:\n{json.dumps(show, indent=1)}\n\n"
        f"The session as 15-minute candles (UK time):\n{path}\n\n"
        'Reply with JSON only: {"pools": [{"pool": "P1", "kind": "respected|front-run|anchor"}, ...], '
        '"why": "a short reason per pick, 600 characters at most"}')
    text, why = run_claude_image(prompt, image)
    if not text:
        return baseline_kinds(facts), f"Claude unavailable ({why}), baseline used"
    try:
        out = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        valid = {f["pool"] for f in facts}
        picks = {}
        for x in out.get("pools", []):
            name_, kind = (x.get("pool"), x.get("kind", "")) if isinstance(x, dict) else (x, "")
            if name_ in valid:
                picks[name_] = str(kind)
        return picks, str(out.get("why", "")).strip()
    except Exception:
        return baseline_kinds(facts), "Claude's reply wasn't JSON, baseline used"


def update_lessons(labels: list[dict], use_claude: bool) -> str:
    if not use_claude:
        return "lessons not updated (no Claude)"
    from recap.claude_caption import run_claude
    recent = labels[-160:]
    ex = [{"verdict": ("relevant, would take" if r.get("take") else "relevant") if r["relevant"] else "not relevant",
           "claude_picked": r.get("claude_picked"), "claude_kind": r["facts"].get("claude_kind", ""),
           "note": r.get("note", ""),
           **{k: r["facts"].get(k) for k in ["type", "side", "size_atr", *FEATURES] if k in r["facts"]}}
          for r in recent if r.get("facts")]
    prompt = (
        "You are learning which liquidity pools RogueTrader counts as RELEVANT to a session's price action, "
        "judged in hindsight over the whole session.\n\n"
        f"His description:\n{BASELINE}\n\n"
        f"Your current lessons:\n{lessons_text()}\n\n"
        f"His verdicts on recent pools (with what price did at each, and his notes):\n{json.dumps(ex, indent=0)}\n\n"
        "Rewrite the lessons: at most 20 short bullet points, concrete (numbers where his verdicts support them), "
        "most important first, grouped by kind (respected, front-run, anchor, target). Keep lessons that still hold, drop or fix ones his verdicts contradict, especially "
        "where you picked pools he called not relevant or missed pools he called relevant. Also keep a short "
        "'Taking' section: what the pools he'd take a trade from have in common. Reply with the markdown only.")
    text, why = run_claude(prompt, timeout=240)
    if text and text.lstrip().startswith(("-", "#", "*")):
        LESSONS.parent.mkdir(parents=True, exist_ok=True)
        LESSONS.write_text(text.strip() + "\n", encoding="utf-8")
        return "Claude's relevance lessons updated"
    return f"lessons not updated ({why if not text else 'reply not in the expected form'})"


# ------------------------------------------------------------------ one session

PROT_EXTREME_ATR = 0.25   # the swing start within this many ATR of the session's high/low so far
PROT_RANGE_ATR = 0.5      # ... or within this many ATR of the session's average-range projection


def recognised_protection(q, df, starts: list[int], UP, DN, A) -> bool:
    """Thomas (4 Dec): a protection pool protects a session high or low. It is one only when the script drew
    it as a short (protection) swing AND its swing starts at the session's high (offer pool) / low (bid
    pool) so far, or at the session's average-range projection (a bounce at the range high/low). A short
    swing in the middle of a bigger move is an ordinary swing pool."""
    if q.label != "protection":
        return False
    oi, r = int(q.origin_idx), int(q.ready_idx)
    s0 = max([x for x in starts if x <= oi], default=None)
    if s0 is None:
        return False
    H, L = df["high"].to_numpy(), df["low"].to_numpy()
    a_ = float(np.asarray(A)[oi]) or 1.0
    up = q.side == "buy"                                  # bid pool: swing up from a low
    at_extreme = (q.origin <= L[s0:r + 1].min() + PROT_EXTREME_ATR * a_) if up else \
        (q.origin >= H[s0:r + 1].max() - PROT_EXTREME_ATR * a_)
    lvl = (DN if up else UP)
    at_range = lvl is not None and not np.isnan(lvl[oi]) and abs(q.origin - float(lvl[oi])) <= PROT_RANGE_ATR * a_
    return bool(at_extreme or at_range)


def session_context(d: date, name: str, df, S, model: Learnt, live: bool = False) -> dict | None:
    """The script's pools in one session with what price did at each (no pictures, no Claude).
    live: the promoted settings (config/settings.yaml swings, v1.16) instead of the training state."""
    inst, p = instrument_config(S, "NQ")
    ds, de = trading_day_window(S, d)
    if live:
        from recap.swings import DEFAULTS as SW_DEFAULTS
        sp = {**SW_DEFAULTS, **(S.get("swings") or {}), "swing_units": "atr", "label_by_bars": True}
    else:
        sp = tl.swing_params(S, tl.load_state(S))      # frozen script settings, read only
    _, pools, info = run_pool_book(df, S, p, sp, ds)
    # Thomas (7 Dec): the swing off every session's high and low is looked for: learnt rules never drop it
    H_, L_ = df["high"].to_numpy(), df["low"].to_numpy()
    spare = []
    for x0, x1 in session_blocks(info["sessions"]):
        i0, i1 = int(df.index.searchsorted(x0)), int(df.index.searchsorted(x1)) - 1
        if i1 > i0:
            spare += [i0 + int(np.argmax(H_[i0:i1 + 1])), i0 + int(np.argmin(L_[i0:i1 + 1]))]
    if sp.get("rules"):
        _, pools, info = run_pool_book(df, S, p, dict(sp, spare_starts=sorted(set(spare))), ds)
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
    UPDN = info.get("projection_levels") or (None, None)
    starts = sorted(int(idx.searchsorted(x)) for x, _ in session_blocks(info["sessions"]))
    for q in order:
        q.is_protection = recognised_protection(q, df, starts, *UPDN, A)
    # The protection pool off this session's high and low (Thomas, 7 Dec: looked for in every session): the
    # first swing off the extreme (a protection-label swing if the script drew one, else the shortest)
    H_, L_ = df["high"].to_numpy(), df["low"].to_numpy()
    session_prot = {}
    session_ext = {"high": ia + int(np.argmax(H_[ia:ib + 1])), "low": ia + int(np.argmin(L_[ia:ib + 1]))}
    for side, ext in (("sell", ia + int(np.argmax(H_[ia:ib + 1]))), ("buy", ia + int(np.argmin(L_[ia:ib + 1])))):
        cand = [q for q in order if q.side == side and int(q.origin_idx) == ext]
        if cand:
            q = min(cand, key=lambda x: (x.label != "protection", int(x.extreme_idx)))
            q.is_protection = True
            session_prot[id(q)] = "high" if side == "sell" else "low"
    facts = []
    for k, q in enumerate(order, 1):
        f = tl.pool_facts(k, q, df, A, idx, hm, a)
        # The script's own label stays for drawing; what the pool IS comes from where it sits
        f["type"] = "protection" if q.is_protection else ("minor" if q.label == "protection" else q.label)
        f["protects_session"] = session_prot.get(id(q))
        it = interaction(q, df, A, ia, ib)
        f.update(it)
        f["first_reached_at"] = hm(it["_first_touch"]) if it["_first_touch"] is not None else None
        f["broke_at"] = hm(it["_broke_at"]) if it["_broke_at"] is not None else None
        f["closest_at"] = hm(it["_closest_at"]) if it["_closest_at"] is not None else None
        # The script expires pools with their session; this asks whether price had broken it by the end
        f["unbroken_at_session_end"] = not it["broke"]
        pr = model.prob(f)
        if pr is not None:
            f["past_labels_say"] = f"relevant {round(100 * pr)}% of the time"
        facts.append(f)
    link_targets(order, facts, df, hm)
    mark_pullback_origins(order, facts, df, A)
    mark_partial_ends(order, facts, df)
    # The session high/low protection pool is the first swing off the extreme that runs to the swing's actual end
    # (not one drawn to a candle inside it: 18 Nov NY P11/P12 vs P13)
    for side, key in (("sell", "high"), ("buy", "low")):
        cand = [(q, f) for q, f in zip(order, facts) if f.get("protects_session") == key
                or (q.side == side and session_ext.get(key) == int(q.origin_idx))]
        if not cand:
            continue
        for q, f in cand:
            f["protects_session"] = None
        ok = [x for x in cand if not x[1].get("ends_inside_bigger_swing_of")] or cand
        q, f = min(ok, key=lambda x: (bool(x[1].get("ends_inside_bigger_swing_of")), int(x[0].extreme_idx)))
        f["protects_session"], f["type"] = key, "protection"
        q.is_protection = True
    sc = next((x for a0, b0, x, *_ in info.get("block_scales") or [] if a0 == a), None)
    rec = SessionRecap(name, a, b)
    rec.scale = sc if sc is not None else info.get("scale")
    rec.fit = sc is not None and bool(info.get("fit"))
    rec.projections = info.get("projections") or []
    rec.range_levels = info.get("projection_levels")
    stem = f"{d.isoformat()}_{name.lower().replace(' + ', '_').replace(' ', '_')}"
    return {"order": order, "facts": facts, "labels": labels, "rec": rec, "info": info, "ia": ia, "ib": ib,
            "a": a, "b": b, "hm": hm, "A": A, "stem": stem, "p": p}


def draw_session(d: date, name: str, df, S, out: Path, model: Learnt, use_claude: bool):
    c = session_context(d, name, df, S, model)
    if c is None:
        return None
    order, facts, labels, rec, ia, ib, stem = (c[k] for k in ("order", "facts", "labels", "rec", "ia", "ib", "stem"))
    idx = df.index
    a_png, b_png = out / f"{stem}_script.png", out / f"{stem}_relevant.png"
    render_session(df, rec, S, d, a_png, items=[], label="EVERY POOL THE SCRIPT DREW",
                   pool_labels=labels, window=(ia, ib), extra_pools=order, coords=True, no_pnl=True,
                   caption=f"{len(order)} pools, numbered in the order they were drawn.")
    chosen, why = claude_pick(name, facts, price_path(df, ia, ib, S), a_png, use_claude)
    picked = [q for q in order if labels[id(q)] in chosen]
    shown = ", ".join(f"{k} ({v})" if v else k for k, v in chosen.items()) or "none"
    render_session(df, rec, S, d, b_png, items=[], label="POOLS CLAUDE FOUND RELEVANT",
                   pool_labels=labels, window=(ia, ib), extra_pools=picked, coords=True, no_pnl=True,
                   caption=f"Claude: {shown}. {why}")
    rows = [dict(f, claude_picked=f["pool"] in chosen, claude_kind=chosen.get(f["pool"], ""), origin=idx[q.origin_idx].isoformat(),
                 extreme=idx[q.extreme_idx].isoformat()) for q, f in zip(order, facts)]
    return rows, a_png, b_png, why


PULLBACK_SHARE = 0.35    # a dip giving back at most this share of the bigger swing is a small pullback


def mark_pullback_origins(order, facts, df, A) -> None:
    """Hindsight: a pool whose swing starts inside a bigger same-way swing (another pool's swing starts
    earlier and ends at or beyond this one's end). pullback_share_of_bigger_swing: how much of the bigger
    swing's move before this start the dip gave back, as a share of the whole bigger swing (1 = none)."""
    H, L = df["high"].to_numpy(), df["low"].to_numpy()
    for q, f in zip(order, facts):
        f["pullback_share_of_bigger_swing"], f["origin_in_pullback_of"] = 1.0, None
        best = None
        for q2, f2 in zip(order, facts):
            if q2 is q or q2.side != q.side or not (q2.origin_idx < q.origin_idx < q2.extreme_idx):
                continue
            up = q.side == "buy"
            if (q2.extreme < q.extreme) if up else (q2.extreme > q.extreme):
                continue                                 # must carry on at least as far
            size = abs(float(q2.extreme) - float(q2.origin))
            if size <= 0:
                continue
            seg = slice(int(q2.origin_idx), int(q.origin_idx) + 1)
            dip = (float(H[seg].max()) - float(q.origin)) if up else (float(q.origin) - float(L[seg].min()))
            share = max(0.0, dip) / size
            if best is None or size > best[0]:
                best = (size, share, f2["pool"])
        if best:
            f["pullback_share_of_bigger_swing"] = round(best[1], 2)
            f["origin_in_pullback_of"] = f"{best[2]} (the dip gave back {round(100 * best[1])}% of it)"


END_SHARE = 0.35         # price bounced at most this share of the bigger swing before carrying on: not its end


def mark_partial_ends(order, facts, df) -> None:
    """Hindsight (Thomas, 7 Dec): a pool whose swing ends at a candle low/high inside a bigger same-way swing
    (a pool whose swing starts no later and reaches further) instead of the low/high the move actually
    reaches. ends_inside_bigger_swing_of names that swing's pool, and how far price bounced off this end before
    carrying on, as a share of the bigger swing."""
    H, L = df["high"].to_numpy(), df["low"].to_numpy()
    for q, f in zip(order, facts):
        f["ends_inside_bigger_swing_of"], f["end_bounce_share"] = None, 1.0
        best = None
        for q2, f2 in zip(order, facts):
            if q2 is q or q2.side != q.side or int(q2.origin_idx) > int(q.origin_idx) \
                    or int(q2.extreme_idx) <= int(q.extreme_idx):
                continue
            up = q.side == "buy"                         # bid pool: a swing up, its end a high
            if (q2.extreme <= q.extreme) if up else (q2.extreme >= q.extreme):
                continue
            size = abs(float(q2.extreme) - float(q2.origin))
            seg = slice(int(q.extreme_idx) + 1, int(q2.extreme_idx) + 1)
            bounce = (float(q.extreme) - float(L[seg].min())) if up else (float(H[seg].max()) - float(q.extreme))
            share = max(0.0, bounce) / size if size > 0 else 1.0
            if share <= END_SHARE and (best is None or size < best[2]):   # the nearest bigger swing
                best = (share, f2["pool"], size)
        if best:
            f["end_bounce_share"] = round(best[0], 2)
            f["ends_inside_bigger_swing_of"] = (f"{best[1]} (price bounced only {round(100 * best[0])}% of it off "
                                                "this end before carrying on)")


def link_targets(order, facts, df, hm) -> None:
    """For each pool price reached: the turn it made there (lowest low for a bid pool, highest high for an
    offer pool, within the hour after the first touch) is the end of the swing that brought price in.
    Opposite-side pools drawn from a swing ending at that turn (within TARGET_SLACK candles) are its
    targets: target_for on the target, targets on the pool."""
    H, L = df["high"].to_numpy(), df["low"].to_numpy()
    for q, f in zip(order, facts):
        f.setdefault("target_for", [])
        f.setdefault("targets", [])
    for q, f in zip(order, facts):
        ft = f.get("_first_touch")
        if ft is None:
            continue
        stop = min(len(H) - 1, ft + REACTION_BARS, f["_broke_at"] if f.get("_broke_at") is not None else len(H))
        seg = slice(max(0, ft - TARGET_SLACK), stop + 1)
        j = seg.start + int(np.argmin(L[seg]) if q.side == "buy" else np.argmax(H[seg]))
        for q2, f2 in zip(order, facts):
            if q2.side != q.side and abs(int(q2.extreme_idx) - j) <= TARGET_SLACK and int(q2.origin_idx) < j:
                f2["target_for"].append(f["pool"])
                f["targets"].append(f2["pool"] + (f" (reached {f2['first_reached_at']})" if f2["reached"]
                                                  else " (not reached)"))


# ------------------------------------------------------------------ labelling

def describe(f: dict) -> str:
    if not f["reached"]:
        what = (f"never reached: closest {f['closest_approach_points']} pts away"
                + (f" at {f['closest_at']}" if f.get("closest_at") else "")
                + f", then ran {f['ran_after_closest_points']} pts"
                + (", unbroken at the end" if f.get("unbroken_at_session_end") else ""))
    else:
        what = (f"reached {f['first_reached_at']}, {f['separate_visits']} visit(s), "
                f"bounced {f['rejection_points']} pts within the hour, {f['candles_closing_inside']} candles closed inside"
                + (f", broke {f['broke_at']}" if f["broke"] else ", held"))
    return (f"  {f['pool']:>4}  {f['side'].split()[0]:<5} {f['type']:<10} drawn {f['drawn_at']:<9} swing {f['swing']}"
            + ("  [earlier session]" if f["from_earlier_session"] else "")
            + (f"  <- Claude: {f['claude_kind']}" if f.get("claude_kind") else "") + f"\n        {what}"
            + (f"\n        target for {', '.join(f['target_for'])}" if f.get("target_for") else ""))


def label_session(view, lc, rows: list[dict], left: Path, right: Path, title: str):
    """Returns (verdicts on Claude's picks, missed pools, stop)."""
    view.show(title, left, right)
    picks = [r for r in rows if r["claude_picked"]]
    answers: dict = {}
    if picks:
        print(f"  Claude's picks ({len(picks)}): t = relevant & I'd take it, c = relevant, wouldn't take, "
              "w = not relevant, u = undo, q = quit")
    else:
        print("  Claude picked no pools.")
    k = 0
    while k < len(picks):
        p = picks[k]
        print(describe(p))
        a = lc.ask("        [t/c/w/u/q] ", "tcwuq")
        if a == "u":
            if k == 0:
                print("        nothing to undo yet")
                continue
            k -= 1
            answers.pop(k, None)
            print(f"        undone: {picks[k]['pool']} again")
            continue
        if a == "q":
            view.close()
            return [], [], True
        note = lc.gui_input("        why (optional, Enter to skip): ").strip() if a == "w" else ""
        answers[k] = dict(p, relevant=a != "w", take=a == "t", note=note)
        k += 1
    by_num = {r["pool"].upper(): r for r in rows}
    missed: list[dict] = []
    print("  Pools Claude missed: the number on the LEFT chart and why (e.g. 4 held the London low twice), "
          "u = undo the last one, Enter when done")
    while True:
        a = lc.gui_input("  missed: ").strip()
        if not a:
            break
        if a.lower() == "u":
            if missed:
                print(f"        removed {missed.pop()['pool']}")
            else:
                print("        nothing to undo")
            continue
        m = re.match(r"[pP]?(\d+)\b[\s,:.-]*(.*)", a)
        key = f"P{m.group(1)}" if m else ""
        if key not in by_num:
            print("        start with a pool number from the left chart, e.g. 4 held the London low twice")
            continue
        if by_num[key]["claude_picked"]:
            print(f"        {key} was one of Claude's picks (labelled above)")
            continue
        if any(x["pool"] == key for x in missed):
            print(f"        {key} is already in the list")
            continue
        take = lc.ask("        would you take a trade from it? [y/n] ", "yn") == "y"
        missed.append(dict(by_num[key], relevant=True, take=take, note=(m.group(2) or "").strip()))
        print(f"        saved: {key}" + (" (would take)" if take else ""))
    view.close()
    return [answers[i] for i in sorted(answers)], missed, False


# ------------------------------------------------------------------ figures

def figures(entries: list[dict]) -> dict:
    r = sum(e["right"] for e in entries)
    w = sum(e["wrong"] for e in entries)
    m = sum(e["missed"] for e in entries)
    t = sum(e["take"] for e in entries)
    f = lambda a, b: (100 * a / b if b else None, a, b)       # noqa: E731
    return {"precision": f(r, r + w), "missed": f(m, r + m), "take": f(t, r + w)}


def lines(entries: list[dict], indent: str = "    ") -> str:
    fg = figures(entries)
    out = []
    for k, (name, _, _, tgt) in TARGETS.items():
        v, a, b = fg[k]
        out.append(f"{indent}{name:<36}{('-' if v is None else f'{v:.0f}%'):>5}   {'(Target: ' + tgt + ')':<22}({a} of {b})")
    v, a, b = fg["take"]
    out.append(f"{indent}{'Claude picks you would take':<36}{('-' if v is None else f'{v:.0f}%'):>5}   "
               f"{'(no target yet)':<22}({a} of {b})")
    return "\n".join(out)


def targets_met(entries: list[dict]) -> bool:
    fg = figures(entries)
    for k, (_, op, t, _) in TARGETS.items():
        v = fg[k][0]
        if v is None or (v < t if op == ">=" else v > t):
            return False
    return True


def streak_line(st: dict) -> str:
    n = st.get("streak", 0)
    return (f"    [{n}/{READY_STREAK}] sessions in a row with both targets met (last-5-session figures)"
            + ("  -> Claude's relevance picks are ready" if n >= READY_STREAK else ""))


def status(st: dict) -> None:
    labels = load_labels()
    log = st.get("sessions_log", [])
    rel = sum(1 for r in labels if r["relevant"])
    print(f"sessions reviewed: {len(st['reviewed'])}   labels: {len(labels)} ({rel} relevant, "
          f"{sum(1 for r in labels if r.get('take'))} you'd take)")
    print("learnt model: " + Learnt(labels).summary())
    if log:
        for e in log[-10:]:
            print(f"  {e['session']}: right {e['right']}, not relevant {e['wrong']}, missed {e['missed']}")
        print(f"  last {min(5, len(log))} sessions:")
        print(lines(log[-5:]))
        print(streak_line(st))
        print(f"  all {len(log)} sessions:")
        print(lines(log))
    print(f"Claude's lessons: {LESSONS} ({'written' if LESSONS.exists() else 'none yet'})")


# ------------------------------------------------------------------ main

def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start")
    ap.add_argument("--to", dest="end")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--no-claude", action="store_true", help="scripted baseline picks, no lesson updates")
    args = ap.parse_args()
    S = load_settings()
    import recap.render.session_chart as scm
    scm.DEALER_BUBBLES = False
    st = load_state()
    if args.status:
        status(st)
        return 0
    if not (args.start and args.end):
        ap.error("--from and --to are needed (or --status)")
    import label_compare as lc
    view = lc.Viewer()
    lc.VIEW = view
    days = tl.Days(S)
    out = REL / "pictures"
    out.mkdir(parents=True, exist_ok=True)
    use_claude = not args.no_claude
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
            st = load_state()
            key = f"{d.isoformat()}|{name}"
            if key in st["reviewed"]:
                continue
            print(f"\n=== {d}  {name}: drawing and asking Claude...")
            got = draw_session(d, name, df, S, out, Learnt(load_labels()), use_claude)
            if got is None:
                st["reviewed"].append(key)
                save_state(st)
                continue
            rows, left, right, why = got
            print(f"  {len(rows)} pools drawn, Claude picked {sum(r['claude_picked'] for r in rows)}. {why}")
            judged, missed, stop = label_session(view, lc, rows, left, right, f"{d} {name}")
            if stop:
                print("Nothing saved for this session. Run the same command to carry on (it comes back).")
                return 0
            mentioned = {r["pool"] for r in judged} | {r["pool"] for r in missed}
            agreed = [dict(r, relevant=False, take=False, note="") for r in rows if r["pool"] not in mentioned]
            keep = lambda r, how: {"date": d.isoformat(), "session": name, "pool": r["pool"],     # noqa: E731
                                   "origin": r["origin"], "extreme": r["extreme"], "relevant": r["relevant"],
                                   "take": r["take"], "note": r["note"], "claude_picked": r["claude_picked"],
                                   "how": how, "facts": {k: v for k, v in r.items() if k not in
                                   ("claude_picked", "origin", "extreme", "relevant", "take", "note")
                                   and not k.startswith("_")}}
            add_labels([keep(r, "pick") for r in judged] + [keep(r, "missed") for r in missed]
                       + [keep(r, "agreed_not_relevant") for r in agreed])
            right_, wrong_ = sum(r["relevant"] for r in judged), sum(not r["relevant"] for r in judged)
            st["reviewed"].append(key)
            st["sessions_log"].append({"session": key, "right": right_, "wrong": wrong_, "missed": len(missed),
                                       "take": sum(r["take"] for r in judged)})
            print("  This session:")
            print(lines([st["sessions_log"][-1]]))
            print("  Last 5 sessions:")
            print(lines(st["sessions_log"][-5:]))
            st["streak"] = st.get("streak", 0) + 1 if targets_met(st["sessions_log"][-5:]) else 0
            st["sessions_log"][-1]["streak"] = st["streak"]
            print(streak_line(st))
            save_state(st)
            print("  learning...")
            labels = load_labels()
            print("  model: " + Learnt(labels).summary())
            print("  " + update_lessons(labels, use_claude))
        d += timedelta(days=1)
    print("\nEnd of the range. python tools\\relevance_loop.py --status shows what's been learnt.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
