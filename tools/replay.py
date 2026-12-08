"""Train Claude's signal filter on Thomas's answers, a session at a time, in time order.

  python tools\\replay.py --from 2022-01-03 --to 2022-03-31
  python tools\\replay.py --status
  python tools\\replay.py --tv data\\tv_xauusd_3m.csv --from 2026-12-01 --to 2026-12-08 --no-claude   # offline check

For each session (Asia, London, New York on the recap bot's times; signals between sessions go with the one before):
  1. Claude judges every Clear Edge signal of the session in time order, each with only the candles up to its close
     (as it will live), a few at once to save time.
  2. One window: left, every signal numbered on the EMA cloud; right, the same numbers for Claude's takes only, with
     the context (projected session highs/lows, the session's high/low, the bigger pools).
  3. In PowerShell, Claude's reason for each signal, then you list what it got wrong, one per line:
       takes that shouldn't have gone through:   3 bought straight into the London high's offer pool
       skips that should have been taken:        5 clean bounce off the Asia low's bid pool
     Enter on an empty line ends each list; u removes the last line; q saves and stops (the session comes back).
     Everything you don't list counts as Claude being right.
Learning after each session: the model of your answers is refitted and Claude rewrites its lessons (vault/Signals.md).
Figures per session and over the last 5: Claude's takes you'd take (85%+) and your takes Claude skipped (15% or less),
with the [N/5] counter. Outcomes (stops/targets) are not used here.
2022-2025 only (2026 is held out) unless --tv is given.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from recap.config import load_settings  # noqa: E402
from recap.recap_select import block_name  # noqa: E402
from signals import data  # noqa: E402
from signals.clear_edge import Params, compute, signals as find_signals  # noqa: E402
from signals.context import Book  # noqa: E402
from signals.judge import judge  # noqa: E402
from signals.learn import Learnt, update_lessons  # noqa: E402
from signals.render import render, render_session_pic  # noqa: E402

TRAIN = ROOT / "research" / "signals"
STATE, LABELS = TRAIN / "state.json", TRAIN / "labels.jsonl"
PICS = TRAIN / "pictures"
TARGETS = {"precision": ("Claude's takes you'd take", ">=", 85, "85%+"),
           "missed": ("Your takes Claude skipped", "<=", 15, "15% or less")}
READY = 5
HOLDOUT = date(2026, 1, 1)
PARALLEL = 4                      # Claude calls at once
NY = "America/New_York"


def cfg() -> dict:
    return yaml.safe_load((ROOT / "config" / "signals.yaml").read_text(encoding="utf-8"))


def params(c: dict) -> Params:
    return Params(**{k: v for k, v in (c.get("clear_edge") or {}).items() if k in Params().to_dict()})


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"done": [], "log": [], "streak": 0}


def save_state(st: dict) -> None:
    TRAIN.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=1), encoding="utf-8")


def load_labels() -> list[dict]:
    return [json.loads(x) for x in LABELS.read_text(encoding="utf-8").splitlines() if x.strip()] if LABELS.exists() else []


def figures(entries: list[dict]) -> dict:
    ct = sum(e["claude_take"] for e in entries)
    both = sum(e["both_take"] for e in entries)
    you = sum(e["you_take"] for e in entries)
    f = lambda a, b: (100 * a / b if b else None, a, b)        # noqa: E731
    return {"precision": f(both, ct), "missed": f(you - both, you)}


def lines(entries: list[dict], indent: str = "    ") -> str:
    fg, out = figures(entries), []
    for k, (name, _, _, tgt) in TARGETS.items():
        v, a, b = fg[k]
        out.append(f"{indent}{name:<30}{('-' if v is None else f'{v:.0f}%'):>5}   {'(Target: ' + tgt + ')':<22}({a} of {b})")
    return "\n".join(out)


def met(entries: list[dict]) -> bool:
    for k, (_, op, t, _) in TARGETS.items():
        v = figures(entries)[k][0]
        if v is None or (v < t if op == ">=" else v > t):
            return False
    return True


def windows(book: Book, a_: pd.Timestamp, b_: pd.Timestamp) -> list[tuple[str, int, int]]:
    """The trading day's sessions as picture windows: each from its start to the next session's start (the gap after
    a session goes with it), on the recap bot's session times."""
    idx = book.df.index
    starts = [(block_name(s, book.info["sessions"]), s) for s, e in book.blocks if a_ <= s < b_]
    out = []
    for k, (name, s) in enumerate(starts):
        e = starts[k + 1][1] if k + 1 < len(starts) else b_
        i0, i1 = int(idx.searchsorted(s)), int(idx.searchsorted(e)) - 1
        if k == 0:
            i0 = int(idx.searchsorted(a_))                      # 18:00 to the first session's start goes with it
        if i1 > i0:
            out.append((name, i0, i1))
    return out


def ask_list(lc, prompt: str, valid: set) -> list[tuple[int, str]] | None:
    """Lines 'number reason'; Enter ends; u undoes the last; q -> None."""
    print(prompt)
    got: list = []
    while True:
        a = lc.gui_input("  > ").strip()
        if not a:
            return got
        if a.lower() == "q":
            return None
        if a.lower() == "u":
            print(f"        removed {got.pop()[0]}" if got else "        nothing to undo")
            continue
        m = re.match(r"(\d+)\b[\s,:.-]*(.*)", a)
        if not m or int(m.group(1)) not in valid:
            print(f"        start with one of these numbers: {', '.join(map(str, sorted(valid))) or '(none)'}")
            continue
        got.append((int(m.group(1)), m.group(2).strip()))
        print(f"        noted {m.group(1)}")


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start")
    ap.add_argument("--to", dest="end")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--no-claude", action="store_true", help="the scripted stand-in judges; no lesson updates")
    ap.add_argument("--tv", help="a TradingView export instead of OANDA (offline check)")
    args = ap.parse_args()
    st, c = load_state(), cfg()
    if args.status:
        log = st["log"]
        print(f"signals answered: {len(load_labels())}   sessions: {len(log)}")
        print("model: " + Learnt(load_labels()).summary())
        if log:
            print("  last 5 sessions:\n" + lines(log[-5:]))
            print(f"    [{st.get('streak', 0)}/{READY}] sessions in a row with both targets met")
        return 0
    if not (args.start and args.end):
        ap.error("--from and --to are needed (or --status)")
    d0, d1 = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if not args.tv and d1 >= HOLDOUT:
        ap.error("2026 is held out: train on 2022-2025")
    S, P = load_settings(), params(c)
    use_claude = not args.no_claude and c["judge"].get("use_claude", True)
    import label_compare as lc
    view = lc.Viewer()
    lc.VIEW = view
    tv = data.from_tradingview(args.tv) if args.tv else None
    d = d0
    while d <= d1:
        if d.weekday() == 5:
            d += timedelta(days=1)
            continue
        a_ = pd.Timestamp(datetime.combine(d - timedelta(days=1), datetime.min.time()), tz=NY) + pd.Timedelta(hours=18)
        b_ = a_ + pd.Timedelta(hours=23)
        lo = a_ - pd.Timedelta(days=16)                         # warm-up, older pools, 10 sessions of range history
        df = tv[(tv.index >= lo) & (tv.index < b_)] if tv is not None else \
            data.load(lo.to_pydatetime(), b_.to_pydatetime())
        if len(df) < 500 or df.index[-1] < a_:
            d += timedelta(days=1)
            continue
        book, ce = None, compute(df, P)
        all_sig = find_signals(df, P)
        day_sig = all_sig[(all_sig.time >= a_) & (all_sig.time < b_)]
        todo = [x for x in day_sig.itertuples() if f"{x.time.isoformat()}|{x.side}" not in set(st["done"])]
        if not todo:
            d += timedelta(days=1)
            continue
        print(f"\n=== {d}: building the pool book...")
        book = Book(df, S)
        model = Learnt(load_labels())
        for name, i0, i1 in windows(book, a_, b_):
            st = load_state()
            sig = [x for x in day_sig.itertuples() if i0 <= x.i <= i1]
            if not sig or all(f"{x.time.isoformat()}|{x.side}" in set(st["done"]) for x in sig):
                continue
            key = f"{d}|{name}"
            print(f"\n--- {d} {name}: {len(sig)} signals, Claude judging each at its candle's close...")

            # Pictures in the main thread (the picture window's Tk can't be touched from others); only Claude's calls
            # run side by side
            inputs = []
            for x in sig:
                i = int(x.i)
                ctx = book.context(i, x.side, float(x.entry))
                png = PICS / "input" / f"{x.time:%Y%m%d_%H%M}_{x.side}.png"
                render(df, ce, i, S, png, [(i, x.side)], context=ctx, params=P)
                inputs.append((ctx, png))

            def one(item):
                ctx, png = item
                take, why, who = judge(ctx, png, use_claude, model.prob(ctx), c["judge"].get("timeout", 150))
                return ctx, take, why, who

            with ThreadPoolExecutor(max_workers=PARALLEL if use_claude else 1) as ex:
                calls = list(ex.map(one, inputs))
            nums = {k: (x, *res) for k, (x, res) in enumerate(zip(sig, calls), 1)}
            stem = f"{d}_{name.lower().replace(' + ', '_').replace(' ', '_')}"
            left, right = PICS / f"{stem}_script.png", PICS / f"{stem}_claude.png"
            render_session_pic(df, ce, i0, i1, S, left, [(int(x.i), x.side, k) for k, (x, *_r) in nums.items()],
                               book=book, title=f"Every signal · {name} · {d:%a %d %b %Y}", params=P)
            render_session_pic(df, ce, i0, i1, S, right,
                               [(int(x.i), x.side, k) for k, (x, _c, take, *_r) in nums.items() if take],
                               book=book, pools=True, title=f"Claude's takes · {name} · {d:%a %d %b %Y}", params=P)
            for k, (x, ctx, take, why, who) in nums.items():
                print(f"  {k:>3}  {ctx['signal']['time']}  {'long ' if x.side == 'buy' else 'short'} @ {x.entry:.2f}   "
                      f"{'TAKE' if take else 'skip'}  {why}")
            view.show(f"{d} {name}", left, right)
            takes = {k for k, v in nums.items() if v[2]}
            wrong_takes = ask_list(lc, "  Takes that shouldn't have gone through (number and why; Enter when done):", takes)
            wrong_skips = None if wrong_takes is None else \
                ask_list(lc, "  Skips that should have been taken (number and why; Enter when done):", set(nums) - takes)
            view.close()
            if wrong_takes is None or wrong_skips is None:
                print("Nothing saved for this session. Run the same command to carry on (it comes back).")
                return 0
            notes = dict(wrong_takes + wrong_skips)
            TRAIN.mkdir(parents=True, exist_ok=True)
            e = {"session": key, "signals": len(nums), "claude_take": 0, "you_take": 0, "both_take": 0}
            with LABELS.open("a", encoding="utf-8") as f:
                for k, (x, ctx, take, why, who) in nums.items():
                    you = (not take) if k in notes else take
                    f.write(json.dumps({"id": f"{x.time.isoformat()}|{x.side}", "time": x.time.isoformat(),
                                        "side": x.side, "entry": float(x.entry), "number": k, "session": key,
                                        "take": you, "claude_take": take, "who": who, "why": why,
                                        "note": notes.get(k, ""),
                                        "context": {kk: v for kk, v in ctx.items() if not kk.startswith("_")}},
                                       default=str) + "\n")
                    e["claude_take"] += int(take)
                    e["you_take"] += int(you)
                    e["both_take"] += int(take and you)
                    st["done"].append(f"{x.time.isoformat()}|{x.side}")
            st["log"].append(e)
            st["streak"] = st.get("streak", 0) + 1 if met(st["log"][-5:]) else 0
            save_state(st)
            print("  This session:\n" + lines([e]) + "\n  Last 5 sessions:\n" + lines(st["log"][-5:])
                  + f"\n    [{st['streak']}/{READY}] sessions in a row with both targets met")
            labels = load_labels()
            model = Learnt(labels)
            print("  model: " + model.summary())
            print("  " + update_lessons(labels, use_claude))
        d += timedelta(days=1)
    print("\nEnd of the range. python tools\\replay.py --status shows the figures.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
