"""Train the signals filter on Thomas's answers: a chronological replay, signal by signal, no hindsight.

  python tools\\replay.py --from 2022-01-03 --to 2022-03-31
  python tools\\replay.py --status
  python tools\\replay.py --tv data\\tv_xauusd_3m.csv --from 2026-12-01 --to 2026-12-08 --no-claude   # offline check

For every Clear Edge signal (the script's alerts, the latest Pine version, on OANDA XAUUSD 3-minute), in order:
  left   the script's view: the EMA cloud and every signal, ending at the signal candle
  right  Claude's view: the context it judged with (the bigger pools standing, the session's high/low so far and its
         range levels) and only the signals it would take; this one grey if it skips it, its reason on top
  You answer what you'd do at that candle's close:  t = take it   s = skip it   u = undo   q = save and stop
  When you disagree with Claude it asks why (Enter to skip). Nothing after the signal candle is shown.
How each signal played out (stop/target from config/signals.yaml) is stored with the label for optimisation
(tools/optimise.py), never shown here.
Learning: after each session (Asia / London / New York) with answers: the model of your answers is refitted and
Claude rewrites its lessons (vault/Signals.md). Figures per session and over the last 5 sessions:
  Claude's takes you'd take (target 85%+)  and  your takes Claude skipped (target 15% or less)
2022-2025 only (2026 is held out) unless --tv is given for an offline check.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from recap.config import load_settings  # noqa: E402
from signals import data  # noqa: E402
from signals.clear_edge import Params, compute, signals as find_signals  # noqa: E402
from signals.context import Book  # noqa: E402
from signals.judge import judge  # noqa: E402
from signals.learn import Learnt, update_lessons  # noqa: E402
from signals.outcome import levels, play  # noqa: E402
from signals.render import render  # noqa: E402

TRAIN = ROOT / "research" / "signals"
STATE, LABELS = TRAIN / "state.json", TRAIN / "labels.jsonl"
PICS = TRAIN / "pictures"
TARGETS = {"precision": ("Claude's takes you'd take", ">=", 85, "85%+"),
           "missed": ("Your takes Claude skipped", "<=", 15, "15% or less")}
READY = 5
HOLDOUT = date(2026, 1, 1)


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


def add_label(row: dict) -> None:
    TRAIN.mkdir(parents=True, exist_ok=True)
    with LABELS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def figures(entries: list[dict]) -> dict:
    ct = sum(e["claude_take"] for e in entries)                # Claude took
    both = sum(e["both_take"] for e in entries)                # Claude took and you would
    you = sum(e["you_take"] for e in entries)                  # you would take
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


def session_key(ctx: dict, t: pd.Timestamp) -> str:
    return f"{t.tz_convert('America/New_York'):%Y-%m-%d}|{(ctx.get('session') or {}).get('name', '?')}"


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
    S = load_settings()
    P = params(c)
    use_claude = not args.no_claude and c["judge"].get("use_claude", True)
    import label_compare as lc
    view = lc.Viewer()
    lc.VIEW = view
    tv = data.from_tradingview(args.tv) if args.tv else None
    d = d0
    while d <= d1:
        if d.weekday() == 5:                                   # gold closes Friday evening to Sunday evening
            d += timedelta(days=1)
            continue
        # the trading day: 18:00 New York the evening before to 17:00
        ny = "America/New_York"
        a_ = pd.Timestamp(datetime.combine(d - timedelta(days=1), datetime.min.time()), tz=ny) + pd.Timedelta(hours=18)
        b_ = a_ + pd.Timedelta(hours=23)
        lo = a_ - pd.Timedelta(days=6)                         # history: warm-up and older pools
        df = tv[(tv.index >= lo) & (tv.index < b_ + pd.Timedelta(hours=8))] if tv is not None else \
            data.load(lo.to_pydatetime(), (b_ + pd.Timedelta(hours=8)).to_pydatetime())
        if len(df) < 500:
            d += timedelta(days=1)
            continue
        sig = find_signals(df, P)
        sig = sig[(sig.time >= a_) & (sig.time < b_)]
        sig = sig[[f"{t.isoformat()}|{s}" not in set(st["done"]) for t, s in zip(sig.time, sig.side)]]
        if not len(sig):
            d += timedelta(days=1)
            continue
        print(f"\n=== {d}: {len(sig)} signals to answer (building the pool book...)")
        book = Book(df, S)
        ce = compute(df, P)
        model = Learnt(load_labels())
        all_sig = find_signals(df, P)
        taken_before: list = []                                 # Claude's takes so far today (drawn on the right)
        for r in sig.itertuples():
            st = load_state()
            i, sid = int(r.i), f"{r.time.isoformat()}|{r.side}"
            ctx = book.context(i, r.side, float(r.entry))
            key = session_key(ctx, r.time)
            stem = f"{r.time:%Y%m%d_%H%M}_{r.side}"
            raw_png, ctx_png = PICS / f"{stem}_script.png", PICS / f"{stem}_claude.png"
            render(df, ce, i, S, ctx_png, taken_before + [(i, r.side)], context=ctx, params=P,
                   caption=f"{r.side.upper()} signal {ctx['signal']['time']} @ {r.entry:.2f}")
            take, why, who = judge(ctx, ctx_png, use_claude, model.prob(ctx), c["judge"].get("timeout", 150))
            render(df, ce, i, S, raw_png, [(int(x.i), x.side) for x in all_sig.itertuples() if x.i <= i], params=P,
                   caption=f"{r.side.upper()} signal {ctx['signal']['time']} @ {r.entry:.2f}")
            render(df, ce, i, S, ctx_png, taken_before + ([(i, r.side)] if take else []), context=ctx, params=P,
                   current=("take" if take else "skip", r.side), caption=f"{who}: {'TAKE' if take else 'SKIP'} - {why}")
            print(f"  {ctx['signal']['time']}  {r.side:<4} @ {r.entry:.2f}   {who}: {'TAKE' if take else 'SKIP'} - {why}")
            view.show(f"{ctx['signal']['time']} {r.side}", raw_png, ctx_png)
            a = lc.ask("        t = take it, s = skip it, u = undo the last answer, q = quit [t/s/u/q] ", "tsuq")
            if a == "q":
                view.close()
                print("Saved. Run the same command to carry on.")
                return 0
            if a == "u":
                labels = load_labels()
                if labels:
                    last = labels.pop()
                    LABELS.write_text("".join(json.dumps(x, default=str) + "\n" for x in labels), encoding="utf-8")
                    st["done"] = [x for x in st["done"] if x != last["id"]]
                    save_state(st)
                    print(f"        undone: {last['id']} (it comes back after this one's day is redone: run again)")
                view.close()
                return 0
            you = a == "t"
            note = lc.gui_input("        why (optional, Enter to skip): ").strip() if you != take else ""
            view.close()
            stop, tgts = levels(r.side, float(r.entry), ctx["signal"]["atr_3m"], c["trade"]["stop_atr"],
                                c["trade"]["targets_atr"])
            out = play(df, i, r.side, float(r.entry), stop, tgts, c["trade"]["max_hours"])
            add_label({"id": sid, "time": r.time.isoformat(), "side": r.side, "entry": float(r.entry), "take": you,
                       "claude_take": take, "who": who, "why": why, "note": note, "session": key,
                       "context": {k: v for k, v in ctx.items() if not k.startswith("_")},
                       "outcome": {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in out.items()
                                   if k != "targets_hit"}, "stop": stop, "targets": tgts})
            st["done"].append(sid)
            if take:
                taken_before.append((i, r.side))
            # session bookkeeping: figures and learning when a session's signals are done
            log = st["log"]
            if not log or log[-1]["session"] != key:
                if log:
                    st["streak"] = st.get("streak", 0) + 1 if met(log[-5:]) else 0
                    labels = load_labels()
                    print(f"  session {log[-1]['session']} done:\n" + lines([log[-1]]) + "\n  last 5 sessions:\n"
                          + lines(log[-5:]) + f"\n    [{st['streak']}/{READY}] sessions in a row with both targets met")
                    print("  model: " + Learnt(labels).summary())
                    print("  " + update_lessons(labels, use_claude))
                    model = Learnt(labels)
                log.append({"session": key, "claude_take": 0, "you_take": 0, "both_take": 0, "signals": 0})
            e = log[-1]
            e["signals"] += 1
            e["claude_take"] += int(take)
            e["you_take"] += int(you)
            e["both_take"] += int(take and you)
            save_state(st)
        d += timedelta(days=1)
    print("\nEnd of the range. python tools\\replay.py --status shows the figures.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
