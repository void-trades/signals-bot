"""Market data: Databento (CME futures), OANDA (spot gold), and a demo generator.

Every loader returns a DataFrame indexed by bar open time (in the settings
timezone) with float columns: open, high, low, close, volume.
"""
from __future__ import annotations

import hashlib
import os
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from .config import ROOT, session_instances, trading_day_window, tz

COLUMNS = ["open", "high", "low", "close", "volume"]
RAW_DIR = ROOT / "data" / "raw"
SAFETY_LAG = timedelta(minutes=15)  # don't request bars that may not be published yet


def data_window(settings: dict, day: date) -> tuple[datetime, datetime]:
    """The recap day plus `history_days` before it (for squaring and older pools)."""
    start, end = trading_day_window(settings, day)
    return start - timedelta(days=settings["day"]["history_days"]), end


def load_bars(code: str, inst: dict, settings: dict, day: date, *,
              demo: bool = False, refresh: bool = False) -> pd.DataFrame:
    start, end = data_window(settings, day)
    if demo:
        return demo_bars(code, inst, settings, day, start, end)

    now = datetime.now(timezone.utc)
    end_eff = min(end, now - SAFETY_LAG)
    if end_eff <= start:
        raise RuntimeError(f"{code}: no data available yet for {day}.")

    # The window length is part of the name, so changing history_days never reuses a short cache.
    bulk = load_bulk(code, settings, start, end_eff)
    if bulk is not None:
        return bulk

    cache = RAW_DIR / f"{code}_{day.isoformat()}_h{settings['day']['history_days']}.csv"
    if cache.exists() and not refresh:
        return _read_cache(cache, settings)

    source = inst["source"]
    if source == "databento":
        df = fetch_databento(inst["symbol"], start, end_eff)
    elif source == "oanda":
        df = fetch_oanda(inst["symbol"], start, end_eff)
    else:
        raise ValueError(f"{code}: unknown data source '{source}'")

    df = _normalise(df, settings)
    # Only cache a complete day, so reruns cost nothing. Databento can publish today's bars hours
    # late, so check the data really reaches the end of the day, not just that we asked for it.
    complete = len(df) and pd.Timestamp(df.index[-1]) >= pd.Timestamp(end) - timedelta(minutes=10)
    if not complete and code in YAHOO_SYMBOLS:
        # Databento's same-day data runs ~8 hours late without a CME licence: fill the gap from
        # Yahoo for this run only (never cached), if it agrees with Databento where both have data.
        df = fill_from_yahoo(df, code, end_eff, settings)
    if end_eff >= end and complete:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache)
    return df


def estimate_cost(inst: dict, settings: dict, day: date) -> float | None:
    """USD cost Databento would charge for this request (None for non-Databento)."""
    if inst["source"] != "databento":
        return None
    import databento as db

    start, end = data_window(settings, day)
    end = min(end, datetime.now(timezone.utc) - SAFETY_LAG)
    client = db.Historical(os.environ["DATABENTO_API_KEY"])
    return float(client.metadata.get_cost(**_databento_kwargs(inst["symbol"], start, end)))


# --------------------------------------------------------------- Bulk months --
# research/build_dataset.py downloads whole months once into data/raw/bulk/.
# When the months covering a window are all there, load_bars slices them instead of
# downloading again, which makes year-long research runs fast and free.

BULK_DIR = RAW_DIR / "bulk"
_bulk_cache: dict[str, pd.DataFrame] = {}


def month_starts(start: datetime, end: datetime) -> list[datetime]:
    cur = datetime(start.astimezone(timezone.utc).year, start.astimezone(timezone.utc).month, 1, tzinfo=timezone.utc)
    out = []
    while cur < end:
        out.append(cur)
        cur = datetime(cur.year + (cur.month == 12), cur.month % 12 + 1, 1, tzinfo=timezone.utc)
    return out


def bulk_path(code: str, month: datetime):
    return BULK_DIR / f"{code}_{month:%Y-%m}.csv"


def load_bulk(code: str, settings: dict, start: datetime, end: datetime) -> pd.DataFrame | None:
    paths = [bulk_path(code, m) for m in month_starts(start, end)]
    if not paths or not all(p.exists() for p in paths):
        return None
    frames = []
    for p in paths:
        key = str(p)
        if key not in _bulk_cache:
            _bulk_cache[key] = _read_cache(p, settings)
        frames.append(_bulk_cache[key])
    df = pd.concat(frames)
    return df[(df.index >= start) & (df.index < end)]


# ---------------------------------------------------------------- Databento --

def _databento_kwargs(symbol: str, start: datetime, end: datetime) -> dict:
    return dict(
        dataset="GLBX.MDP3",
        schema="ohlcv-1m",
        symbols=[symbol],
        stype_in="continuous",
        start=start.astimezone(timezone.utc).isoformat(),
        end=end.astimezone(timezone.utc).isoformat(),
    )


# ------------------------------------------------------------------ Yahoo gap fill --
# Stopgap until a licensed real-time feed: Yahoo's 1-minute futures bars (~10 min behind).
# Used only after Databento's last bar, only for the current run, and only when the two agree
# on the bars they share (same contract, same prices). Otherwise the bot waits for Databento.

YAHOO_SYMBOLS = {"NQ": "NQ=F", "MGC": "MGC=F"}
YAHOO_MIN_OVERLAP = 20          # bars both sources must share to compare
YAHOO_MAX_MEDIAN_DIFF = 0.5     # points: closes must agree this closely (typical)...
YAHOO_CLOSE_DIFF = 1.0          # ...with at least YAHOO_MIN_AGREE of shared bars within this.
YAHOO_MIN_AGREE = 0.9           # A one-off odd bar is tolerated; a different contract (a steady
                                # offset) or bad data (many odd bars) is not.


def fetch_yahoo(code: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Yahoo 1-minute bars (UTC index). Empty frame if unavailable."""
    sym = YAHOO_SYMBOLS[code]
    start = max(pd.Timestamp(start), pd.Timestamp(datetime.now(timezone.utc)) - pd.Timedelta(days=7))
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
    params = {"interval": "1m", "period1": int(start.timestamp()), "period2": int(pd.Timestamp(end).timestamp()),
              "includePrePost": "true"}
    try:
        r = requests.get(url, params=params, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200:
            fetch_yahoo.last_error = f"Yahoo answered HTTP {r.status_code}"
            return pd.DataFrame(columns=COLUMNS)
        res = r.json()["chart"]["result"][0]
        q = res["indicators"]["quote"][0]
        df = pd.DataFrame({k: q.get(k) for k in COLUMNS},
                          index=pd.to_datetime(res["timestamp"], unit="s", utc=True))
    except Exception as e:
        fetch_yahoo.last_error = f"Yahoo request failed: {type(e).__name__}"
        return pd.DataFrame(columns=COLUMNS)
    fetch_yahoo.last_error = ""
    df["volume"] = df["volume"].fillna(0)
    return df.dropna()


def yahoo_last_bar(code: str) -> pd.Timestamp | None:
    """Time of Yahoo's latest bar (quick check for the scheduler), or None."""
    if code not in YAHOO_SYMBOLS:
        return None
    now = datetime.now(timezone.utc)
    y = fetch_yahoo(code, now - timedelta(hours=6), now)
    return pd.Timestamp(y.index[-1]) if len(y) else None


def merge_yahoo(db: pd.DataFrame, y: pd.DataFrame, end) -> tuple[pd.DataFrame, str]:
    """Append Yahoo bars after Databento's last bar if the two agree on the bars they share.
    Both frames must already share a timezone. Returns (data, note)."""
    if db.empty or y.empty:
        return db, "no Yahoo data"
    shared = db.index.intersection(y.index)
    shared = shared[shared >= db.index[-1] - pd.Timedelta(hours=3)]
    if len(shared) < YAHOO_MIN_OVERLAP:
        return db, f"only {len(shared)} bars overlap with Yahoo, not using it"
    diff = (db.loc[shared, "close"] - y.loc[shared, "close"]).abs()
    agree = float((diff <= YAHOO_CLOSE_DIFF).mean())
    if diff.median() > YAHOO_MAX_MEDIAN_DIFF or agree < YAHOO_MIN_AGREE:
        return db, (f"Yahoo disagrees with Databento (median {diff.median():.2f}, max {diff.max():.2f} pts, "
                    f"{agree:.0%} of bars within {YAHOO_CLOSE_DIFF:g} pt), not using it")
    tail = y[(y.index > db.index[-1]) & (y.index <= pd.Timestamp(end))]
    if tail.empty:
        return db, "Yahoo has nothing newer"
    out = pd.concat([db, tail])
    out.attrs["yahoo_from"] = tail.index[0]
    return out, (f"Yahoo filled {len(tail)} bars after Databento ({agree:.0%} of {len(shared)} shared bars "
                 f"within {YAHOO_CLOSE_DIFF:g} pt, max diff {diff.max():.2f})")


def fill_from_yahoo(db: pd.DataFrame, code: str, end, settings: dict) -> pd.DataFrame:
    if db.empty:
        return db
    y = fetch_yahoo(code, pd.Timestamp(db.index[-1]).tz_convert("UTC") - pd.Timedelta(hours=3), end)
    y = _normalise(y, settings)
    out, note = merge_yahoo(db, y, pd.Timestamp(end))
    if y.empty and getattr(fetch_yahoo, "last_error", ""):
        note = fetch_yahoo.last_error
    out.attrs["yahoo_note"] = note
    return out


def databento_available_end() -> pd.Timestamp | None:
    """How far Databento's CME data currently reaches (a free metadata call). None if unknown."""
    import databento as db

    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        return None
    try:
        end = pd.Timestamp(db.Historical(key).metadata.get_dataset_range(dataset="GLBX.MDP3")["end"])
    except Exception:
        return None
    return end.tz_localize("UTC") if end.tzinfo is None else end


def fetch_databento(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    import databento as db

    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        raise RuntimeError("DATABENTO_API_KEY is missing from .env")
    client = db.Historical(key)

    # Don't ask for more than the dataset currently has (avoids range errors intraday).
    try:
        available = client.metadata.get_dataset_range(dataset="GLBX.MDP3")
        avail_end = pd.Timestamp(available["end"])
        if avail_end.tzinfo is None:
            avail_end = avail_end.tz_localize("UTC")
        end = min(end, avail_end.to_pydatetime())
    except Exception:
        pass

    for attempt in range(4):                 # Databento occasionally times out (504); retry
        try:
            store = client.timeseries.get_range(**_databento_kwargs(symbol, start, end))
            break
        except Exception as exc:
            if attempt == 3 or "504" not in str(exc) and "timed out" not in str(exc).lower():
                raise
            import time
            time.sleep(5 * (attempt + 1))
    df = store.to_df()
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    return df[COLUMNS]


# -------------------------------------------------------------------- OANDA --

def fetch_oanda(instrument: str, start: datetime, end: datetime) -> pd.DataFrame:
    token = os.environ.get("OANDA_TOKEN")
    if not token:
        raise RuntimeError("OANDA_TOKEN is missing from .env")
    host = ("api-fxtrade.oanda.com" if os.environ.get("OANDA_ENV", "practice") == "live"
            else "api-fxpractice.oanda.com")
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    rows = []
    chunk_start = start
    while chunk_start < end:                     # OANDA returns at most 5000 candles per call
        chunk_end = min(end, chunk_start + timedelta(days=3))
        resp = requests.get(
            f"https://{host}/v3/instruments/{instrument}/candles",
            headers={"Authorization": f"Bearer {token}"},
            params={
                "granularity": "M1",
                "price": "M",
                "from": chunk_start.astimezone(timezone.utc).strftime(fmt),
                "to": chunk_end.astimezone(timezone.utc).strftime(fmt),
            },
            timeout=30,
        )
        resp.raise_for_status()
        for c in resp.json().get("candles", []):
            if not c.get("complete", True):
                continue
            m = c["mid"]
            rows.append({
                "ts": pd.Timestamp(c["time"]),
                "open": float(m["o"]), "high": float(m["h"]),
                "low": float(m["l"]), "close": float(m["c"]),
                "volume": float(c.get("volume", 0)),
            })
        chunk_start = chunk_end
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    return pd.DataFrame(rows).set_index("ts")


# --------------------------------------------------------------------- Demo --

def demo_bars(code: str, inst: dict, settings: dict, day: date,
              start: datetime, end: datetime) -> pd.DataFrame:
    """Synthetic 1-minute bars for testing. Reproducible per instrument + date.

    Demo data is fake. The CLI never posts demo output to Discord.
    """
    seed = int(hashlib.md5(f"{code}{day}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="1min", inclusive="left")
    # Futures hours: closed Fri 17:00 -> Sun 18:00, plus the daily 17:00-18:00 break.
    wd, hr = idx.weekday, idx.hour
    open_mask = ~((wd == 5) | ((wd == 4) & (hr >= 17)) | ((wd == 6) & (hr < 18)) | (hr == 17))
    idx = idx[open_mask]
    n = len(idx)
    tick = inst["tick_size"]
    base = float(inst.get("demo_price", 100.0))
    sigma = base * 0.00018

    vol = np.full(n, 0.45)
    for _, s_start, s_end in session_instances(settings, start, end):
        mask = (idx >= s_start) & (idx < s_end)
        vol[mask] = np.maximum(vol[mask], 1.0)

    # Regime-switching drift so the walk trends, ranges and reverses.
    drift = np.zeros(n)
    regime = 0.0
    for i in range(n):
        if i % 90 == 0:
            regime = rng.normal(0, 0.18)
        drift[i] = regime
    rets = (drift + rng.standard_t(4, n) * 0.7) * sigma * vol
    close = base + np.cumsum(rets)
    open_ = np.concatenate([[base], close[:-1]])
    wick_hi = np.abs(rng.normal(0, 0.55, n)) * sigma * vol
    wick_lo = np.abs(rng.normal(0, 0.55, n)) * sigma * vol
    high = np.maximum(open_, close) + wick_hi
    low = np.minimum(open_, close) - wick_lo

    def snap(x):
        return np.round(x / tick) * tick

    df = pd.DataFrame({
        "open": snap(open_), "high": snap(high), "low": snap(low), "close": snap(close),
        "volume": rng.integers(50, 900, n).astype(float) * vol,
    }, index=idx)
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    return df


def resample(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """1-minute bars -> `minutes` bars, labelled by their open time."""
    if minutes == 1:
        return df.copy()
    out = df.resample(f"{minutes}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return out.dropna(subset=["open"])


# ------------------------------------------------------------------- Helpers --

def _normalise(df: pd.DataFrame, settings: dict) -> pd.DataFrame:
    if df.empty:
        return df
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    df = df.copy()
    df.index = idx.tz_convert(settings["timezone"])
    df.index.name = "ts"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[COLUMNS].astype(float).dropna()


def _read_cache(path, settings: dict) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return _normalise(df, settings)
