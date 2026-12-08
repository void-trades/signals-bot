"""Clear Edge Signals notes: a chart with only the 8/21 EMA cloud heatmap and the BUY/SELL signals,
and a hyped caption, posted when the signals kept catching the pullbacks. Not part of the reviews.

Two kinds (thresholds in settings `signals_note`):
- Session note, after each session block (Asia, London, Business + New York): the signals mostly on
  one side and most of those working. A "fast" session, where price ran and never came back to a
  pool (the pool trades caught little of the move), gets a looser bar and a caption that says so:
  this is where the signals get you in instead. 2024-25: about 2-3 session notes a week.
- Day note, after New York: the whole day zoomed out (about one day in 2-3 weeks), unless two
  session notes already went out that day.

A signal 'worked' if price ran `target_atr` x ATR its way within `horizon` bars before going
`stop_atr` x ATR against it (recap/clear_edge.py). Captions don't lead with these statistics.
"""
from __future__ import annotations

import json
import random
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from .clear_edge import compute, day_summary, outcomes
from .config import ROOT, instrument_config, to_display, trading_day_window
from .data import load_bars, resample

OUT = ROOT / "output" / "signals"
STATE = OUT / "state.json"
DEFAULTS = {"min_signals": 12, "min_rate": 0.60, "min_share": 0.65, "target_atr": 1.0, "stop_atr": 1.0,
            "horizon": 20,
            # sessions: share of signals on the main side, and how many of those worked
            "session_min_signals": 6, "session_min_share": 0.70, "session_min_rate": 0.65,
            # fast sessions (the pool trades missed the move)
            "fast_min_signals": 5, "fast_min_share": 0.65, "fast_min_rate": 0.60,
            "fast_max_capture": 0.25,   # the best pool trade caught under this share of the session range
            "max_session_notes": 2}     # per day


def _state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def evaluate(df: pd.DataFrame, a, b, cfg: dict) -> dict:
    ce = compute(df)
    oc = outcomes(df, ce, horizon=cfg["horizon"], target_atr=cfg["target_atr"], stop_atr=cfg["stop_atr"])
    if len(oc):
        oc = oc[(oc["time"] >= a) & (oc["time"] < b)]
    s = day_summary(oc)
    if s.get("signals"):
        main_n = int(round(s["main_share"] * s["signals"]))
        s["main_rate"] = round(s["main_worked"] / max(main_n, 1), 3)
    s["qualifies"] = bool(s.get("signals", 0) >= cfg["min_signals"] and s.get("rate", 0) >= cfg["min_rate"]
                          and s.get("main_share", 0) >= cfg["min_share"])
    return {k: (float(v) if hasattr(v, "item") else v) for k, v in s.items()}


SCRIPTED = {
    "day": ["Look at all those {side} signals at the pullbacks {e1} every time price came back into the cloud, "
            "Clear Edge was there to get you in. Any one of these was a ride {e2}",
            "{Day} was a Clear Edge kind of day {e1} {side} signal after {side} signal, right at the pullbacks. "
            "Pick any of them and you were on the right side {e2}",
            "Zoom out and just LOOK at that {e1} the cloud held the trend all day and the {side} signals kept "
            "marking the pullbacks to jump in on {e2}"],
    "session": ["{Session} was signal heaven {e1} look at those {side} signals at every pullback, you could've got "
                "in on any one of these {e2}",
                "{Session} = Clear Edge on autopilot {e1} pullback into the cloud, {side} signal, away it goes. "
                "Again. And again {e2}",
                "How clean were the Clear Edge {side} signals this {Session}?! {e1} every pullback marked out for you {e2}"],
    "fast": ["{Session} ran too fast to come back to a pool {e1} but no pool, no problem: Clear Edge kept printing "
             "{side} signals at every pullback. That's how you get in on a move like this {e2}",
             "Price never looked back at a pool this {Session} {e1} the {side} signals at the pullbacks were your way in "
             "the whole way {e2}",
             "The pools barely got a look in this {Session}, the move just went {e1} that's when Clear Edge earns its keep: {side} signal "
             "on every pullback into the cloud {e2}"],
}
EMOJI = {"sell": ("📉", "🔥", "👀", "💰"), "buy": ("📈", "🚀", "👀", "💰")}


def caption(s: dict, day: date, use_claude: bool = True, session: str | None = None,
            fast: dict | None = None) -> tuple[str, str]:
    """Hyped and generic: the signals at the pullbacks, not the statistics."""
    side = "sell" if s.get("main_side") == "sell" else "buy"
    kind = "fast" if fast else "session" if session else "day"
    facts = {"chart": "the whole trading day" if not session else f"the {session} session",
             "day": f"{day:%A}", "side": f"{side} signals", "trend": "down" if side == "sell" else "up"}
    if fast:
        facts["price_action"] = ("price ran too fast for the liquidity pools: it didn't come back to one in a way "
                                 "that caught the move; the signals at the pullbacks were the way in")
    if use_claude:
        from .claude_caption import check, run_claude
        prompt = (
            "Write a short, hyped caption for a trading Telegram channel, under a chart of NQ showing only the "
            "Clear Edge signals (BUY/SELL labels) and the 8/21 EMA cloud heatmap. Same energy as the channel's "
            "other captions: upbeat, enthusiastic, casual, 2 emoji, 1 to 2 lines. Point at the chart: all those "
            f"{side} signals sitting right at the pullbacks into the cloud, any one of them a way in. The tone to "
            "aim for (don't copy it): \"look at all those sell signals at the pullbacks to enter on! you could've got "
            "in on any one of these and made a killing!\" Keep it generic: no statistics, no counts or win rates, "
            "no prices or points. "
            + ("Make the story that price was moving too fast to come back to a pool, and these signals are how you "
               "get in on a move like that instead. " if fast else "")
            + "No hashtags, no links, nothing about future results.\n\n"
            f"Facts: {json.dumps(facts)}\n\nReply with the caption only.")
        text, why = run_claude(prompt)
        if text and not check(text, {}) and len(text) <= 300:
            return text.strip().strip('"'), "written by Claude"
    e = EMOJI[side]
    line = random.choice(SCRIPTED[kind])
    sess = (session or "").replace("Business + ", "")
    return line.format(side=side, Day=f"{day:%A}", Session=sess, e1=e[0], e2=random.choice(e[1:])), "scripted line"


def _qualifies(s: dict, cfg: dict, fast: bool) -> bool:
    k = "fast" if fast else "session"
    return bool(s.get("signals", 0) >= cfg[f"{k}_min_signals"] and s.get("main_share", 0) >= cfg[f"{k}_min_share"]
                and s.get("main_rate", 0) >= cfg[f"{k}_min_rate"])


def _post(img: Path, text: str) -> dict:
    from .telegram import compose_caption, credentials, send_photo
    token, chats = credentials()
    sent = {}
    for chat in chats:
        try:
            sent[chat] = send_photo(token, chat, img, compose_caption(text))
        except SystemExit:
            pass
    return sent


def _save(st: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=2), encoding="utf-8")


def _avg_range(day: date, key: str, n: int = 10) -> float | None:
    """Average range of this session block over the last `n` recap days before `day`."""
    vals = []
    for f in sorted((ROOT / "output" / "recap").glob("*/sessions.json"), reverse=True):
        if f.parent.name >= day.isoformat():
            continue
        try:
            for b in json.loads(f.read_text(encoding="utf-8")):
                if b.get("key") == key and b.get("complete") and b.get("range_points"):
                    vals.append(float(b["range_points"]))
        except Exception:
            continue
        if len(vals) >= n:
            break
    return sum(vals) / len(vals) if vals else None


def fast_session(day: date, block: dict, cfg: dict) -> dict | None:
    """Price ran (range at least its recent average) and the pool trades caught little of it:
    {range, best_pool_trade} or None. Reads the recap's sessions.json / images.json."""
    rng = float(block.get("range_points") or 0)
    avg = _avg_range(day, block["key"])
    if not rng or (avg and rng < avg):
        return None
    best = 0.0
    try:
        images = json.loads((ROOT / "output" / "recap" / day.isoformat() / "images.json").read_text(encoding="utf-8"))
        best = max([float(v["best"]["points"]) for v in images.values() if v.get("session") == block["name"]] or [0.0])
    except Exception:
        pass
    if block.get("trades", 0) and best >= cfg["fast_max_capture"] * rng:
        return None
    return {"range_points": round(rng), "best_pool_trade": round(best), "average_range": round(avg) if avg else None}


def plan_session(day: date, block: dict, settings: dict, use_claude: bool = True) -> dict | None:
    """For the backfill: the session note that would have posted ({key, image, text, record}) or None.
    Ignores the per-day cap (the caller counts)."""
    cfg = dict(DEFAULTS, **(settings.get("signals_note") or {}))
    inst, _ = instrument_config(settings, "NQ")
    df = resample(load_bars("NQ", inst, settings, day), 3)
    a, b = pd.Timestamp(block["start"]), pd.Timestamp(block["end"])
    s = evaluate(df, a, b, cfg)
    fast = fast_session(day, block, cfg)
    if not (_qualifies(s, cfg, fast=False) or (fast is not None and _qualifies(s, cfg, fast=True))):
        return None
    from .render.signals_chart import render
    i0, i1 = int(df.index.searchsorted(a)), int(df.index.searchsorted(b)) - 1
    img = render(df, max(i0, 0), min(i1, len(df) - 1), settings, OUT / f"{day.isoformat()}_{block['key']}.png")
    text, _ = caption(s, day, use_claude, session=block["name"], fast=fast)
    return {"key": f"{day.isoformat()}|{block['key']}", "image": img, "text": text,
            "record": {"summary": s, "session": block["name"], "fast": fast, "caption": text}}


def plan_day(day: date, settings: dict, use_claude: bool = True) -> dict | None:
    """For the backfill: the whole-day note that would have posted, or None."""
    cfg = dict(DEFAULTS, **(settings.get("signals_note") or {}))
    inst, _ = instrument_config(settings, "NQ")
    df = resample(load_bars("NQ", inst, settings, day), 3)
    a, b = trading_day_window(settings, day)
    s = evaluate(df, pd.Timestamp(a), pd.Timestamp(b), cfg)
    if not s["qualifies"]:
        return None
    from .render.signals_chart import render
    i0, i1 = int(df.index.searchsorted(pd.Timestamp(a))), int(df.index.searchsorted(pd.Timestamp(b))) - 1
    img = render(df, i0, min(i1, len(df) - 1), settings, OUT / f"{day.isoformat()}.png")
    text, _ = caption(s, day, use_claude)
    return {"key": day.isoformat(), "image": img, "text": text, "record": {"summary": s, "caption": text}}


def record_post(key: str, record: dict, chats: dict) -> None:
    """Note a post made elsewhere (the backfill) so the live job never posts it again."""
    st = _state()
    st[key] = dict(record, posted=bool(chats), chats=chats, at=datetime.now().isoformat(timespec="seconds"))
    _save(st)


def run_session(day: date, block: dict, settings: dict, send: bool = False, force: bool = False,
                use_claude: bool = True) -> list[str]:
    """Session note for one block of sessions.json ({name, key, start, end, ...})."""
    cfg = dict(DEFAULTS, **(settings.get("signals_note") or {}))
    st = _state()
    key = f"{day.isoformat()}|{block['key']}"
    if key in st and (st[key].get("posted") or st[key].get("checked")) and not force:
        return [f"{key}: signals note already handled"]
    done_today = sum(1 for k, v in st.items() if k.startswith(day.isoformat() + "|") and v.get("posted"))
    inst, _ = instrument_config(settings, "NQ")
    df = resample(load_bars("NQ", inst, settings, day), 3)
    a, b = pd.Timestamp(block["start"]), pd.Timestamp(block["end"])
    s = evaluate(df, a, b, cfg)
    fast = fast_session(day, block, cfg)
    # a consistent session posts; a fast one (pools missed the move) posts on a looser bar, with that angle
    ok = _qualifies(s, cfg, fast=False) or (fast is not None and _qualifies(s, cfg, fast=True))
    line = (f"{key}: {s.get('signals', 0)} signals, {round(100 * s.get('main_share', 0))}% {s.get('main_side', '-')}s, "
            f"{round(100 * s.get('main_rate', 0))}% of those worked" + (f", fast session {fast}" if fast else ""))
    if not (ok or force) or (done_today >= cfg["max_session_notes"] and not force):
        why = "not a standout session" if not ok else f"already {done_today} session notes today"
        if send:
            st[key] = {"posted": False, "checked": True, "summary": s}
            _save(st)
        return [line + f": {why}, no note"]
    from .render.signals_chart import render
    i0 = int(df.index.searchsorted(a))
    i1 = int(df.index.searchsorted(b)) - 1
    img = render(df, max(i0, 0), min(i1, len(df) - 1), settings, OUT / f"{day.isoformat()}_{block['key']}.png")
    text, how = caption(s, day, use_claude, session=block["name"], fast=fast)
    if not send:
        return [line, f"would post {img.name}: {text}  [{how}]"]
    sent = _post(img, text)
    st[key] = {"posted": bool(sent), "summary": s, "session": block["name"], "fast": fast, "caption": text,
               "chats": sent, "at": datetime.now().isoformat(timespec="seconds")}
    _save(st)
    return [line, f"posted {img.name} to {len(sent)} chat(s)"]


def run_day(day: date, settings: dict, send: bool = False, force: bool = False, use_claude: bool = True) -> list[str]:
    cfg = dict(DEFAULTS, **(settings.get("signals_note") or {}))
    st = _state()
    key = day.isoformat()
    if key in st and (st[key].get("posted") or "summary" in st[key]) and not force:
        return [f"{day}: signals note already handled"]
    sessions_today = sum(1 for k, v in st.items() if k.startswith(key + "|") and v.get("posted"))
    inst, _ = instrument_config(settings, "NQ")
    df = resample(load_bars("NQ", inst, settings, day), 3)
    a, b = trading_day_window(settings, day)
    s = evaluate(df, pd.Timestamp(a), pd.Timestamp(b), cfg)
    line = (f"{day}: {s.get('signals', 0)} signals, {s.get('worked', 0)} worked ({round(100 * s.get('rate', 0))}%), "
            f"{round(100 * s.get('main_share', 0))}% {s.get('main_side', '-')}s")
    if sessions_today >= 2 and not force:
        s["qualifies"] = False
        line += f" (skipped: {sessions_today} session notes already today)"
    if not (s["qualifies"] or force):
        st[key] = {"posted": False, "summary": s}
        if send:
            OUT.mkdir(parents=True, exist_ok=True)
            STATE.write_text(json.dumps(st, indent=2), encoding="utf-8")
        return [line + ": not a standout day, no note"]
    from .render.signals_chart import render
    i0 = int(df.index.searchsorted(pd.Timestamp(a)))
    i1 = int(df.index.searchsorted(pd.Timestamp(b))) - 1
    img = render(df, i0, min(i1, len(df) - 1), settings, OUT / f"{key}.png")
    text, how = caption(s, day, use_claude)
    if not send:
        return [line, f"would post {img.name}: {text}  [{how}]"]
    sent = _post(img, text)
    st[key] = {"posted": bool(sent), "summary": s, "caption": text, "chats": sent,
               "at": datetime.now().isoformat(timespec="seconds")}
    OUT.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=2), encoding="utf-8")
    return [line, f"posted {img.name} to {len(sent)} chat(s)"]
