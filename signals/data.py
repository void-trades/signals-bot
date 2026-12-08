"""XAUUSD 3-minute candles from OANDA (history, cached by month, and live), and the GC price for messages.

  load(start, end)          complete M3 candles (mid prices) for [start, end), from data/oanda/ when cached
  live(count=1500)          the latest complete M3 candles, straight from OANDA (no cache)
  gc_basis(xau_close, at)   GC minus XAUUSD now (Yahoo GC=F, ~10 min delayed): GC entry = XAUUSD entry + basis
  from_tradingview(path)    a TradingView "Export chart data" CSV (offline tests)

OANDA needs OANDA_TOKEN (and OANDA_ENV=practice|live) in .env. Candles are OANDA's mid prices, as TradingView's
OANDA:XAUUSD chart shows them; times are candle opens in UTC (a 3-minute candle stamped 14:00 closes at 14:03).
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "oanda"
INSTRUMENT = "XAU_USD"
COLUMNS = ["open", "high", "low", "close", "volume"]
FMT = "%Y-%m-%dT%H:%M:%SZ"


def _host() -> str:
    return "api-fxtrade.oanda.com" if os.environ.get("OANDA_ENV", "practice") == "live" else "api-fxpractice.oanda.com"


def _headers() -> dict:
    token = os.environ.get("OANDA_TOKEN")
    if not token:
        raise RuntimeError("OANDA_TOKEN is missing from .env")
    return {"Authorization": f"Bearer {token}"}


def _rows(candles: list, complete_only: bool = True) -> list[dict]:
    out = []
    for c in candles:
        if complete_only and not c.get("complete", True):
            continue
        m = c["mid"]
        out.append({"ts": pd.Timestamp(c["time"]).tz_convert("UTC"), "open": float(m["o"]), "high": float(m["h"]),
                    "low": float(m["l"]), "close": float(m["c"]), "volume": float(c.get("volume", 0))})
    return out


def _frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], tz="UTC"))
    df = pd.DataFrame(rows).set_index("ts")
    return df[~df.index.duplicated(keep="last")].sort_index()[COLUMNS]


def fetch(start: datetime, end: datetime, granularity: str = "M3") -> pd.DataFrame:
    """Straight from OANDA (5000 candles per call at most: 3-minute candles in 10-day chunks)."""
    rows, s = [], start
    step = timedelta(days=10)
    while s < end:
        e = min(end, s + step)
        for attempt in range(4):
            try:
                r = requests.get(f"https://{_host()}/v3/instruments/{INSTRUMENT}/candles", headers=_headers(),
                                 params={"granularity": granularity, "price": "M", "from": s.strftime(FMT),
                                         "to": e.strftime(FMT)}, timeout=30)
                r.raise_for_status()
                rows += _rows(r.json().get("candles", []))
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        s = e
    return _frame(rows)


def _month_file(y: int, m: int) -> Path:
    return CACHE / f"{INSTRUMENT}_M3_{y:04d}-{m:02d}.csv.gz"


def load(start: datetime, end: datetime) -> pd.DataFrame:
    """Complete 3-minute candles for [start, end). Finished months are cached in data/oanda/; the current month
    is always fetched fresh."""
    start, end = pd.Timestamp(start).tz_convert("UTC"), pd.Timestamp(end).tz_convert("UTC")
    now = pd.Timestamp.now(tz="UTC")
    parts, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        a = pd.Timestamp(datetime(y, m, 1), tz="UTC")
        b = pd.Timestamp(datetime(y + (m == 12), m % 12 + 1, 1), tz="UTC")
        f = _month_file(y, m)
        if f.exists():
            part = pd.read_csv(f, index_col=0, parse_dates=True)
            part.index = pd.DatetimeIndex(part.index).tz_convert("UTC") if part.index.tz else \
                pd.DatetimeIndex(part.index).tz_localize("UTC")
        else:
            part = fetch(a.to_pydatetime(), min(b, now).to_pydatetime())
            if b <= now - pd.Timedelta(hours=1) and len(part):       # a finished month: keep it
                CACHE.mkdir(parents=True, exist_ok=True)
                part.to_csv(f, compression="gzip")
        parts.append(part)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    df = pd.concat(parts) if parts else _frame([])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[(df.index >= start) & (df.index < end)]


def live(count: int = 1500) -> pd.DataFrame:
    """The latest `count` complete 3-minute candles."""
    r = requests.get(f"https://{_host()}/v3/instruments/{INSTRUMENT}/candles", headers=_headers(),
                     params={"granularity": "M3", "price": "M", "count": min(5000, count + 1)}, timeout=20)
    r.raise_for_status()
    return _frame(_rows(r.json().get("candles", [])))


def gc_basis(xau_close: float | None = None) -> float | None:
    """GC (front month, Yahoo GC=F, about 10 minutes delayed) minus XAUUSD at the same minute. The gap moves
    slowly, so a delayed GC is fine for converting an entry. None if Yahoo can't be reached."""
    try:
        r = requests.get("https://query1.finance.yahoo.com/v8/finance/chart/GC=F",
                         params={"interval": "1m", "range": "1d"}, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        r.raise_for_status()
        res = r.json()["chart"]["result"][0]
        ts, closes = res["timestamp"], res["indicators"]["quote"][0]["close"]
        pairs = [(t, c) for t, c in zip(ts, closes) if c is not None]
        if not pairs:
            return None
        t_gc, gc = pairs[-1]
        at = pd.Timestamp(t_gc, unit="s", tz="UTC").floor("1min")
        x = fetch((at - pd.Timedelta(minutes=2)).to_pydatetime(), (at + pd.Timedelta(minutes=2)).to_pydatetime(), "M1")
        xau = float(x["close"].iloc[-1]) if len(x) else xau_close
        return None if xau is None else round(float(gc) - xau, 2)
    except Exception:
        return None


def from_tradingview(path: str | Path) -> pd.DataFrame:
    """A TradingView chart export (time in Unix seconds, open/high/low/close [, Volume])."""
    raw = pd.read_csv(path)
    df = pd.DataFrame({k: raw[k] for k in ("open", "high", "low", "close")})
    df["volume"] = raw["Volume"] if "Volume" in raw.columns else 0.0
    df.index = pd.to_datetime(raw["time"], unit="s", utc=True)
    return df[COLUMNS]
