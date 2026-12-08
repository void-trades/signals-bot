"""The live signals bot: run once per 3-minute candle (a scheduled task), shortly after each candle closes.

  python -m signals.live              # check the latest candle; post a taken signal; follow up open trades
  python -m signals.live --dry-run    # the same, but print the messages instead of posting (nothing recorded)

On each run:
  1. the latest complete OANDA XAUUSD 3-minute candles (config/signals.yaml live.candles; ~5 days of history);
  2. open trades: did a later candle reach the stop or a target? -> a follow-up message (stop / target prices, points);
  3. a Clear Edge alert on the latest closed candle not handled yet -> the context -> Claude's call -> if taken, the
     signal message: direction, entry (XAUUSD and GC), target(s) and stop. Skips post nothing.
State (handled signals, open trades) in research/live/state.json. GC = XAUUSD + the current GC-XAUUSD gap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "research" / "live" / "state.json"
PICS = ROOT / "research" / "live" / "pictures"


def _state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"handled": [], "open": [], "closed": []}


def _save(st: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    st["handled"] = st["handled"][-500:]
    st["closed"] = st["closed"][-500:]
    STATE.write_text(json.dumps(st, indent=1, default=str), encoding="utf-8")


def fmt(x: float | None) -> str:
    return "-" if x is None else f"{x:,.2f}"


def signal_text(side: str, entry: float, stop: float, targets: list[float], basis: float | None, why: str) -> str:
    gc = (lambda v: f" (GC {fmt(v + basis)})") if basis is not None else (lambda v: "")
    head = "🟢 <b>LONG XAUUSD</b>" if side == "buy" else "🔴 <b>SHORT XAUUSD</b>"
    tg = "\n".join(f"Target{'' if len(targets) == 1 else ' ' + str(k)}: {fmt(t)}{gc(t)}" for k, t in enumerate(targets, 1))
    return f"{head}\nEntry: {fmt(entry)}{gc(entry)}\n{tg}\nStop: {fmt(stop)}{gc(stop)}"


def result_text(tr: dict, kind: str, price: float, pts: float) -> str:
    side = "long" if tr["side"] == "buy" else "short"
    head = "✅ <b>Target hit</b>" if kind == "target" else "❌ <b>Stop hit</b>"
    tg = ", ".join(fmt(t) for t in tr["targets"])
    return (f"{head} · XAUUSD {side} from {fmt(tr['entry'])}\nTarget: {tg}\nStop: {fmt(tr['stop'])}\n"
            f"{'+' if pts >= 0 else ''}{pts:.2f} points")


def follow_up(df: pd.DataFrame, st: dict, post, max_hours: float) -> None:
    H, L, C = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    still = []
    for tr in st["open"]:
        t0 = pd.Timestamp(tr["time"])
        after = df.index > t0
        if not after.any():
            still.append(tr)
            continue
        buy = tr["side"] == "buy"
        done = None
        for j in range(int(after.argmax()), len(df)):
            if df.index[j] <= pd.Timestamp(tr.get("checked_to", tr["time"])):
                continue
            if (L[j] <= tr["stop"]) if buy else (H[j] >= tr["stop"]):
                done = ("stop", tr["stop"])
                break
            k = tr.get("hits", 0)
            if k < len(tr["targets"]) and ((H[j] >= tr["targets"][k]) if buy else (L[j] <= tr["targets"][k])):
                tr["hits"] = k + 1
                if tr["hits"] == len(tr["targets"]):
                    done = ("target", tr["targets"][-1])
                    break
            if df.index[j] - t0 > pd.Timedelta(hours=max_hours):
                done = ("time", float(C[j]))
                break
        tr["checked_to"] = str(df.index[-1])
        if done is None:
            still.append(tr)
            continue
        kind, px = done
        pts = round((px - tr["entry"]) if buy else (tr["entry"] - px), 2)
        text = result_text(tr, kind, px, pts) if kind != "time" else \
            (f"⏱ <b>Closed after {max_hours:g} hours</b> · XAUUSD {'long' if buy else 'short'} from {fmt(tr['entry'])} at "
             f"{fmt(px)}\n{'+' if pts >= 0 else ''}{pts:.2f} points")
        post(text, None, tr.get("message_id"))
        st["closed"].append({**tr, "result": kind, "exit": px, "points": pts})
    st["open"] = still


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-claude", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from recap.config import load_settings
    from signals import data
    from signals.clear_edge import Params, compute
    from signals.context import Book
    from signals.judge import judge
    from signals.learn import Learnt
    from signals.outcome import levels
    from signals.render import render
    c = yaml.safe_load((ROOT / "config" / "signals.yaml").read_text(encoding="utf-8"))
    P = Params(**{k: v for k, v in (c.get("clear_edge") or {}).items() if k in Params().to_dict()})
    S = load_settings()
    st = _state()

    def post(text: str, photo, reply_to=None):
        if args.dry_run:
            print("---- would post ----\n" + text + ("\n[with chart]" if photo else "") + "\n--------------------")
            return None
        from signals.telegram import send
        return send(text, photo, reply_to)

    df = data.live(int(c["live"]["candles"]))
    if len(df) < 500:
        print("not enough candles from OANDA")
        return 1
    follow_up(df, st, post, float(c["trade"]["max_hours"]))
    ce = compute(df, P)
    i = len(df) - 1                                            # the latest complete candle
    side = "buy" if ce["alert_buy"].iloc[i] else "sell" if ce["alert_sell"].iloc[i] else None
    sid = f"{df.index[i].isoformat()}|{side}"
    if side and sid not in st["handled"]:
        entry = float(df["close"].iloc[i])
        book = Book(df, S)
        ctx = book.context(i, side, entry)
        png = PICS / f"{df.index[i]:%Y%m%d_%H%M}_{side}.png"
        render(df, ce, i, S, png, [(i, side)], context=ctx, params=P)
        labels_file = ROOT / "research" / "signals" / "labels.jsonl"
        labels = [json.loads(x) for x in labels_file.read_text(encoding="utf-8").splitlines() if x.strip()] \
            if labels_file.exists() else []
        take, why, who = judge(ctx, png, not args.no_claude and c["judge"].get("use_claude", True),
                               Learnt(labels).prob(ctx), c["judge"].get("timeout", 150))
        print(f"{ctx['signal']['time']} {side} @ {entry:.2f}: {who} {'TAKE' if take else 'SKIP'} - {why}")
        if take:
            stop, tgts = levels(side, entry, ctx["signal"]["atr_3m"], c["trade"]["stop_atr"], c["trade"]["targets_atr"])
            basis = data.gc_basis(entry)
            msg_id = post(signal_text(side, entry, stop, tgts, basis, why), png)
            st["open"].append({"id": sid, "time": str(df.index[i]), "side": side, "entry": entry, "stop": stop,
                               "targets": tgts, "basis": basis, "message_id": msg_id, "why": why})
        st["handled"].append(sid)
    if not args.dry_run:
        _save(st)
    return 0


if __name__ == "__main__":
    sys.exit(main())
