"""Trade alerts: post a trade shortly after it hits its target (runs beside the session recaps).

Every 10 minutes during a session (tools/live_alerts.py, its own scheduled task):
  1. Get the freshest data we can: a cached copy of Databento's bars for the day's window,
     topped up with only the new bars since the last run, then Yahoo's latest minutes (used only
     where they agree with Databento, as in recap/data.py).
  2. Run the pool book and the v0.9 recap rules (pools scored 55+ when drawn, one position at a
     time in time order), exactly as the session recap will later, so the numbers match.
  3. A trade qualifies when it reached the session's average-range projection (any session),
     or, in New York, its lane target from a pool scored NY_LANE_MIN_SCORE+ (a clean setup).
  4. Each qualifying trade is posted once, with just the chart screenshot (no card) and a short caption
     ("anyone catch this short? +$750") written by Claude, or a scripted line if Claude isn't
     available. Trades found more than MAX_AGE after they hit (PC asleep) are skipped, never
     posted late.

Only winners are posted for now. Nothing here changes the session recaps.
"""
from __future__ import annotations

import json
import os
import random
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from .caption import _usd
from .claude_caption import check, run_claude
from .config import ROOT, instrument_config, load_settings, session_instances, to_display, trading_day_window, tz
from .poolbook import run_pool_book, session_blocks
from .recap_select import SessionRecap, select_day
from .swings import DEFAULTS

ALERT_DIR = ROOT / "output" / "alerts"
LOG = ROOT / "output" / "live_alerts.log"
NY_LANE_MIN_SCORE = 60          # New York lane-target alerts need a pool scored this high (clean setup)
MAX_AGE = timedelta(minutes=40)  # don't post a trade found longer than this after it hit
AFTER_SESSION = timedelta(minutes=30)  # keep checking this long after a session closes
MAX_PER_SESSION = 3
DATABENTO_STEP = timedelta(minutes=20)  # top up the Databento copy when it's this far behind
SHORT = {"Business + New York": "New York"}


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# ------------------------------------------------------------------ when

def trading_day(now: datetime) -> date:
    return (now + timedelta(hours=6)).date()           # after 18:00 New York the next day has begun


def active_session(settings: dict, day: date, now: datetime) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """The session block that's running (or closed less than AFTER_SESSION ago), if any."""
    start, end = trading_day_window(settings, day)
    for a, b in session_blocks(session_instances(settings, start, end)):
        if a <= pd.Timestamp(now) <= b + pd.Timedelta(AFTER_SESSION):
            return a, b
    return None


# ------------------------------------------------------------------ data

def live_bars(settings: dict, day: date, now: datetime) -> tuple[pd.DataFrame, str]:
    """1-minute bars for the day's window up to now: cached Databento + only its new bars + Yahoo."""
    from recap.data import (RAW_DIR, _normalise, _read_cache, data_window, databento_available_end,
                            fetch_databento, fetch_yahoo, merge_yahoo)

    inst, _ = instrument_config(settings, "NQ")
    start, end = data_window(settings, day)
    cache = ALERT_DIR / "cache" / f"NQ_{day.isoformat()}.csv"
    if cache.exists():
        base = _read_cache(cache, settings)
    else:                                   # seed from the last complete day the recaps cached
        base = pd.DataFrame()
        h = settings["day"]["history_days"]
        for k in range(1, 5):
            seed = RAW_DIR / f"NQ_{(day - timedelta(days=k)).isoformat()}_h{h}.csv"
            if seed.exists():
                base = _read_cache(seed, settings)
                base = base[base.index >= pd.Timestamp(start)]
                break
    avail = databento_available_end()
    stop = min(pd.Timestamp(end), pd.Timestamp(now) - pd.Timedelta(minutes=15))
    if avail is not None:
        stop = min(stop, avail)
    have = pd.Timestamp(base.index[-1]) if len(base) else pd.Timestamp(start)
    if stop - have > pd.Timedelta(DATABENTO_STEP):
        new = fetch_databento(inst["symbol"], (have + pd.Timedelta(minutes=1)).to_pydatetime(), stop.to_pydatetime())
        if len(new):
            new = _normalise(new, settings)
            base = pd.concat([base, new]) if len(base) else new
            base = base[~base.index.duplicated(keep="last")].sort_index()
            cache.parent.mkdir(parents=True, exist_ok=True)
            base.to_csv(cache)
    if base.empty:
        return base, "no Databento data"
    y = _normalise(fetch_yahoo("NQ", pd.Timestamp(base.index[-1]) - pd.Timedelta(hours=3), now), settings)
    return merge_yahoo(base, y, pd.Timestamp(now))


# ------------------------------------------------------------------ which trades

def qualify(t, session_name: str) -> str | None:
    """'session range', 'lane target' or None."""
    if t.lanes < 1 or t.tp_idx is None:
        return None
    if t.range_hit:
        return "session range"
    if ("New York" in session_name and t.target_lanes and t.lanes >= t.target_lanes
            and getattr(t, "draw_score", 0) >= NY_LANE_MIN_SCORE):
        return "lane target"
    return None


def trade_key(df: pd.DataFrame, t) -> str:
    return f"{df.index[t.tap_idx]:%Y%m%dT%H%M}_{t.side}_{t.entry:.2f}"


def find_hits(df1: pd.DataFrame, settings: dict, day: date):
    """(3-minute frame, the day's recaps so far, [(recap, trade, kind, hit time)])."""
    from recap.data import resample

    _, p = instrument_config(settings, "NQ")
    df = resample(df1, 3)
    ds, de = trading_day_window(settings, day)
    trades, pools, info = run_pool_book(df, settings, p, dict(DEFAULTS, **(settings.get("swings") or {})), ds)
    recaps = select_day(df, trades, info, ds, de, pools=pools, settings=settings)
    df.attrs["sessions"], df.attrs["day_start"] = info["sessions"], ds    # for describing the setup
    hits = []
    for rec in recaps:
        for t in rec.trades:
            kind = qualify(t, rec.name)
            if kind:
                hits.append((rec, t, kind, df.index[t.tp_idx] + pd.Timedelta(minutes=3)))
    return df, recaps, hits


# ------------------------------------------------------------------ the post

def facts(rec, t, kind: str, hit: pd.Timestamp, settings: dict, follow_up: bool = False, df=None) -> dict:
    f = {"direction": "short" if t.side == "sell" else "long",
            "session": SHORT.get(rec.name, rec.name),
            "hit_at": f"{to_display(hit, settings):%H:%M}",
            "points": f"{t.points:+.0f}", "dollars_1_NQ": _usd(t.points),
            "touch": getattr(t, "tap_number", 1),
            "entry": ("over and under: the offer pool broke above, then price closed back below it"
                      if getattr(t, "kind", "tap") == "ou" and t.side == "sell" else
                      "under and over: the bid pool broke below, then price closed back above it"
                      if getattr(t, "kind", "tap") == "ou" else "a touch of the pool"),
            "pool_holds": sum(1 for x in getattr(rec, "trades", [t]) if getattr(x, "pool", None) is getattr(t, "pool", 0) and x.lanes >= 1),
            "target": (f"the {SHORT.get(rec.name, rec.name)} average range" if kind == "session range"
                       else "its lane target")}
    if df is not None:
        from .render.dealer import volume_at
        v = volume_at(df, t)
        if v:
            f["volume_at_pool"] = v
    if df is not None and df.attrs.get("sessions"):
        from .caption import setup_text
        f["setup"] = setup_text(t, df, df.attrs["sessions"], df.attrs.get("day_start"))
    if follow_up:
        f["update"] = "this is a follow-up: the same trade was posted when it hit its lane target and has now run on to the session range"
    return f


ALERT_STYLE = ROOT / "config" / "alert_style.md"
RECENT = ALERT_DIR / "recent_captions.json"      # the last few captions, so Claude doesn't repeat itself

# Scripted lines (when Claude isn't available): built from parts, so they rarely repeat.
EMOJI = {"short": ["📉", "🩸", "🐻", "🪂", "🥶", "💥", "🔥", "💰", "🎯", "⚡", "🤑", "💸"],
         "long": ["📈", "🚀", "🐂", "🔥", "💥", "💰", "🎯", "⚡", "🤑", "💸", "🙌", "💯"]}
OPEN = ["{P} PTS {e1}{e2}", "{D} ON 1 NQ {e1}", "BOOM {e1} {P} PTS", "{P} POINTS {e1}{e2}",
        "{session} {DIR} SENT IT {e1}", "THAT {DIR} {e1} {P} PTS", "{D} {e1}{e2}", "LETS GOOO {e1} {P} PTS"]
BODY = ["{setup} straight to {target} {e3}", "{setup}, ran to {target} {e3}", "{setup} {e3} {D} on a single contract",
        "cheeky {setup} {e3}", "{setup} sent it to {target} {e3}", "{setup} {e3} {P} pts in the bag"]
ASK = ["anyone catch it? 👀", "who was on this?? {e4}", "anyone in? {e4}", "hands up if you took it 🙋",
       "tell me someone caught this {e4}", "anyone ride it? {e4}", "who caught that one {e4}"]
FOLLOW = ["AND IT KEPT GOING {e1}{e2} that {direction} ran all the way to the session range, {D} now {e3}",
          "UPDATE {e1} didnt stop at the lane target, full session range {e2} {P} pts ({D})",
          "still running {e1} {session} {direction} made it to the session range {e2} {D} on 1 NQ",
          "{P} PTS NOW {e1}{e2} that {direction} went all the way to the session range"]


def scripted(f: dict, rnd=random) -> str:
    e = rnd.sample(EMOJI[f["direction"]], 4)
    v = dict(f, setup=f.get("setup") or f"{f['session']} {f['direction']} off the pool", P=f["points"], D=f["dollars_1_NQ"], DIR=f["direction"].upper(),
             e1=e[0], e2=e[1], e3=e[2], e4=e[3])
    if "update" in f:
        return rnd.choice(FOLLOW).format(**v)
    head, ask = rnd.choice(OPEN), rnd.choice(ASK)
    body = rnd.choice([x for x in BODY if not any(k in head and k in x for k in ("{P}", "{D}"))])
    shape = rnd.choice(["{h} {b}\n{a}", "{a}\n{h} {b}", "{h}\n{b}\n{a}", "{h} {b} {a}"])
    return shape.format(h=head, b=body, a=ask).format(**v)


def _recent() -> list[str]:
    try:
        return json.loads(RECENT.read_text(encoding="utf-8"))[-8:]
    except Exception:
        return []


def _remember(text: str) -> None:
    try:
        RECENT.parent.mkdir(parents=True, exist_ok=True)
        RECENT.write_text(json.dumps((_recent() + [text])[-8:], ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def write_caption(f: dict, use_claude: bool = True) -> tuple[str, str]:
    why = "Claude not used"
    if use_claude:
        style = ALERT_STYLE.read_text(encoding="utf-8") if ALERT_STYLE.exists() else ""
        recent = _recent()
        prompt = ("Write a very short, hyped message for a trading Telegram channel about a trade that has just "
                  "hit its target, asking if anyone caught it. Examples of the energy (don't copy them): "
                  "\"+150 PTS BOOM 💥 anyone catch that short? 🩸\", \"who was on this long?? 🚀 +$3,010 on 1 NQ 🔥\". "
                  "Include a quick, casual line on the setup from the facts' \"setup\" and \"target\" (e.g. "
                  "\"cheeky protection of the Business low rocketed to the NY average range\"), reworded in your own "
                  "words; don't invent details beyond them.\n\n"
                  f"Style guide:\n{style}\n\nFacts (use only these numbers):\n{json.dumps(f, indent=2, ensure_ascii=False)}\n\n"
                  + (f"Recent captions (write something clearly different from all of these):\n"
                     + "\n".join(f"- {r}" for r in recent) + "\n\n" if recent else "")
                  + f"Twist for this one: {random.choice(['question first', 'number first', 'two short lines', 'one punchy line', 'dollars first', 'mention the session'])}.\n"
                  "No advice, no calls to enter. If the facts say it's a follow-up, write it as an update on "
                  "the earlier post (it kept running). Reply with the message only.")
        text, why = run_claude(prompt)
        if text:
            why = check(text, f) or (None if len(text) <= 220 else f"too long ({len(text)} chars)")
            if not why:
                _remember(text)
                return text, "written by Claude"
    text = scripted(f)
    _remember(text)
    return text, f"scripted line ({why})"


def render(df, rec, t, recaps, settings, day, out: Path) -> Path:
    from recap.render.session_chart import render_session

    one = SessionRecap(rec.name, rec.start, rec.end)
    one.trades, one.shown = [t], [(t, "held")]
    one.scale = getattr(rec, "scale", None)
    one.projections = getattr(rec, "projections", [])
    one.range_levels = getattr(rec, "range_levels", None)
    one.shown_number = {id(t): 1}
    return render_session(df, one, settings, day, out, items=[(t, "held")], day_recaps=recaps,
                          chart_only=True)


def alert_chats() -> tuple[str, list[str]]:
    """TELEGRAM_ALERT_CHAT_ID if set (e.g. only the channel), else the recap chats.
    LIVE_ALERTS_TO overrides both (tools/live_alerts.py --to, for tests)."""
    from recap.telegram import credentials
    token, chats = credentials()
    raw = os.environ.get("LIVE_ALERTS_TO") or os.environ.get("TELEGRAM_ALERT_CHAT_ID", "")
    alt = [c.strip() for c in raw.split(",") if c.strip()]
    return token, (alt or chats)


def post(img: Path, text: str) -> dict:
    from recap.telegram import compose_caption, send_photo
    token, chats = alert_chats()
    sent = {}
    for chat in chats:
        try:
            sent[chat] = send_photo(token, chat, img, compose_caption(text))
        except SystemExit as e:
            log(f"alert to {chat} failed: {e}")
    return sent


# ------------------------------------------------------------------ the run

def state_path(day: date) -> Path:
    return ALERT_DIR / day.isoformat() / "alerts.json"


def load_state(day: date) -> dict:
    p = state_path(day)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_state(day: date, st: dict) -> None:
    p = state_path(day)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(st, indent=2), encoding="utf-8")


def run(settings: dict | None = None, *, now: datetime | None = None, bars: pd.DataFrame | None = None,
        dry_run: bool = False, use_claude: bool = True, record: bool = True) -> list[str]:
    """One check. `bars` (with `now`) replays a past moment from cached data, for testing."""
    settings = settings or load_settings()
    now = now or datetime.now(tz(settings))
    day = trading_day(now)
    if day.weekday() >= 5 or active_session(settings, day, now) is None:
        return []
    if bars is None:
        df1, note = live_bars(settings, day, now)
    else:
        df1, note = bars[bars.index < pd.Timestamp(now) - pd.Timedelta(minutes=1)], "replay"
    if df1.empty:
        return [f"{day}: no data ({note})"]
    df, recaps, hits = find_hits(df1, settings, day)
    st = load_state(day) if (record and not dry_run) else {}
    out = []
    for rec, t, kind, hit in hits:
        # One post per trade, plus one follow-up if a New York lane-target alert then runs on to
        # the session range (the bigger move is worth showing, the lane alert came first).
        base_key = trade_key(df, t)
        key = f"{base_key}|{kind}"
        follow_up = kind == "session range" and st.get(f"{base_key}|lane target", {}).get("status") == "posted"
        if key in st or (kind == "lane target" and f"{base_key}|session range" in st):
            continue
        if pd.Timestamp(now) - hit > pd.Timedelta(MAX_AGE):
            st[key] = {"status": "too late to post", "hit": hit.isoformat(), "kind": kind}
            out.append(f"{day} {rec.name}: {kind} hit at {to_display(hit, settings):%H:%M}, found too late, not posted")
            continue
        if not follow_up and sum(1 for v in st.values()
                                 if v.get("session") == rec.name and v.get("status") == "posted") >= MAX_PER_SESSION:
            continue
        f = facts(rec, t, kind, hit, settings, follow_up, df=df)
        text, how = write_caption(f, use_claude)
        img = render(df, rec, t, recaps, settings, day,
                     ALERT_DIR / day.isoformat() / f"{to_display(hit, settings):%H%M}_{t.side}.png")
        if dry_run:
            out.append(f"{day} {rec.name}: would post {img.name} ({kind}): {text}  [{how}]")
            continue
        sent = post(img, text)
        st[key] = {"status": "posted" if sent else "failed", "session": rec.name, "kind": kind,
                   "hit": hit.isoformat(), "caption": text, "chats": sent, "facts": f,
                   "at": datetime.now(tz(settings)).isoformat(timespec="seconds")}
        out.append(f"{day} {rec.name}: posted {img.name} ({kind}) to {len(sent)} chat(s): {text}  [{how}]")
    if record and not dry_run:
        save_state(day, st)
    if note and "Yahoo filled" not in note and note != "replay" and not hits:
        out.append(f"{day}: data note: {note}")
    return out
