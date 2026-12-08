"""Load settings.yaml, resolve per-instrument parameters, and handle trading-day time."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS = ROOT / "config" / "settings.yaml"


def load_settings(path: str | Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_SETTINGS
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def instrument_config(settings: dict, code: str) -> tuple[dict, dict]:
    """Return (instrument, strategy_params) with per-instrument overrides applied."""
    if code not in settings["instruments"]:
        raise KeyError(f"Unknown instrument '{code}'. Add it to config/settings.yaml.")
    inst = dict(settings["instruments"][code])
    inst["code"] = code
    params = dict(settings["strategy"])
    params.update(inst.get("strategy") or {})
    return inst, params


def tz(settings: dict) -> ZoneInfo:
    """Exchange timezone: sessions and the trading day are defined in this."""
    return ZoneInfo(settings["timezone"])


def display_tz(settings: dict) -> ZoneInfo:
    """Timezone used for times printed on charts and in Discord."""
    return ZoneInfo(settings.get("display_timezone", settings["timezone"]))


def to_display(ts, settings: dict) -> pd.Timestamp:
    return pd.Timestamp(ts).tz_convert(display_tz(settings))


def _hm(value: str) -> time:
    h, m = value.split(":")
    return time(int(h), int(m))


def trading_day_window(settings: dict, day: date) -> tuple[datetime, datetime]:
    """CME-style trading day: starts the previous evening, ends the afternoon of `day`."""
    zone = tz(settings)
    start = datetime.combine(day - timedelta(days=1), _hm(settings["day"]["start"]), zone)
    end = datetime.combine(day, _hm(settings["day"]["end"]), zone)
    return start, end


def session_instances(settings: dict, start: datetime, end: datetime) -> list[tuple[str, datetime, datetime]]:
    """Every session occurrence overlapping [start, end), in time order.

    A session whose end time is earlier than its start (e.g. Asia 19:00-00:00) ends
    on the following calendar day.
    """
    zone = tz(settings)
    out = []
    d = (start - timedelta(days=1)).date()
    while d <= end.date() + timedelta(days=1):
        for s in settings["sessions"]:
            s_start = datetime.combine(d, _hm(s["start"]), zone)
            s_end = datetime.combine(d, _hm(s["end"]), zone)
            if s_end <= s_start:
                s_end += timedelta(days=1)
            if s_end > start and s_start < end:
                out.append((s["name"], s_start, s_end))
        d += timedelta(days=1)
    return sorted(out, key=lambda x: x[1])


def session_label(ts, sessions: list[tuple[str, datetime, datetime]]) -> str:
    """Name of the session `ts` falls in (the most recently started one if they overlap)."""
    best = None
    for name, s, e in sessions:
        if s <= ts < e and (best is None or s > best[1]):
            best = (name, s)
    return best[0] if best else "Off-session"
