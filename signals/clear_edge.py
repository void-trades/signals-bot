"""Clear Edge Signals (Rogue FOMOMOMO filtered), ported from Thomas's Pine script (8 Dec 2026 version).

Signal (unchanged original):
  BUY   close > EMA(21)  and low  < low[1]   and close > open
  SELL  close < EMA(21)  and high > high[1]  and close < open
Filters (each can be switched off; defaults as in the script):
  1 MA regime   close above EMA(89) for buys, below for sells                  (on)
  2 EMA slope   (EMA21 - EMA21[3]) / 3 above +0.3 points/bar for buys,
                below -0.3 for sells                                          (on)
  5 HTF lock    close above / below EMA(89) of the 15-minute chart            (off)
  6 Session     Asia 18:00-00:00, London 02:00-08:30, US 09:30-16:00 ET       (off)
Alert: a filtered signal on a candle whose previous candle wasn't one (TradingView's alertcondition
"x and not x[1]"): back-to-back signal candles fire once. The live bot acts on `alert`.
Entry is the signal candle's close (as the script's strategy mode).

Cloud (drawn on the training pictures): 8/21 EMA cloud, direction latched while price trades inside it;
proximity heatmap: distance from close to the cloud's nearest edge over 1.5 x ATR(10), linear ramp, 20%
minimum glow, 0% transparency at full glow, 5 bands fading from the 8 EMA to the 21 EMA, in the recap bot's green
(above) / red (below) rather than the script's lime / magenta.

Pine details matched: ta.ema seeded with the first close (pandas ewm adjust=False); ta.atr is an RMA of the
true range; the HTF EMA uses the 15-minute bar as it stands at each 3-minute close (what a live alert sees).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

# Cloud and EMA line colours: the recap bot's green / red (recap/render/session_chart.TV up/down), not the
# script's lime / magenta (Thomas, 8 Dec)
from recap.render.session_chart import TV as _TV   # noqa: E402
CLOUD_BULL = _TV["up"]
CLOUD_BEAR = _TV["down"]


@dataclass
class Params:
    ema_period: int = 21
    ema8_period: int = 8
    use_regime: bool = True
    regime_len: int = 89
    use_slope: bool = True
    slope_len: int = 21
    slope_bars: int = 3
    min_slope_rate: float = 0.3          # points per bar
    use_htf: bool = False
    htf_minutes: int = 15
    htf_len: int = 89
    use_session: bool = False
    sessions_et: dict = field(default_factory=lambda: {"asia": ("18:00", "00:00"), "london": ("02:00", "08:30"),
                                                       "us": ("09:30", "16:00")})
    heat_atr_len: int = 10
    heat_atr_mult: float = 1.5
    heat_min_glow: float = 0.20
    heat_peak_transp: float = 0.0
    heat_ramp: str = "Linear"            # Linear | Exponential
    heat_exp_base: float = 2.0
    bands: int = 5

    def to_dict(self) -> dict:
        return asdict(self)


def ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int) -> np.ndarray:
    pc = np.concatenate([[np.nan], c[:-1]])
    tr = np.where(np.isnan(pc), h - l, np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc))))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()          # Pine's RMA


def _in_window(t_et: pd.Series, start: str, end: str) -> np.ndarray:
    m = t_et.dt.hour * 60 + t_et.dt.minute
    s = int(start[:2]) * 60 + int(start[3:])
    e = int(end[:2]) * 60 + int(end[3:])
    if e == 0:
        e = 24 * 60
    return ((m >= s) & (m < e)).to_numpy() if s < e else ((m >= s) | (m < e)).to_numpy()


def htf_ema(df: pd.DataFrame, minutes: int, n: int) -> np.ndarray:
    """EMA(n) of the higher-timeframe closes, as it stands at each bar's close (the HTF bar still forming)."""
    c = df["close"]
    bucket = df.index.floor(f"{minutes}min")
    out, last_val, prev_bucket, alpha = np.empty(len(df)), np.nan, None, 2 / (n + 1)
    done = np.nan                                    # EMA after the last completed HTF bar
    for k, (b, px) in enumerate(zip(bucket, c.to_numpy())):
        if prev_bucket is not None and b != prev_bucket:
            done = last_val                          # the previous HTF bar closed at its last value
        last_val = px if np.isnan(done) else done + alpha * (px - done)
        out[k] = last_val
        prev_bucket = b
    return out


def compute(df: pd.DataFrame, p: Params | None = None) -> pd.DataFrame:
    """Per-candle values for `df` (open/high/low/close, a tz-aware DatetimeIndex)."""
    p = p or Params()
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    n = len(c)
    e21, e8 = ema(c, p.ema_period), ema(c, p.ema8_period)
    ph = np.concatenate([[np.nan], h[:-1]])
    pl = np.concatenate([[np.nan], l[:-1]])
    raw_buy = (c > e21) & (l < pl) & (c > o)
    raw_sell = (c < e21) & (h > ph) & (c < o)
    reg = ema(c, p.regime_len)
    se = ema(c, p.slope_len)
    rate = (se - np.concatenate([[np.nan] * p.slope_bars, se[:-p.slope_bars]])) / p.slope_bars
    ok_buy, ok_sell = np.ones(n, bool), np.ones(n, bool)
    if p.use_regime:
        ok_buy &= c > reg
        ok_sell &= c < reg
    if p.use_slope:
        ok_buy &= rate > p.min_slope_rate
        ok_sell &= rate < -p.min_slope_rate
    if p.use_htf:
        hm = htf_ema(df, p.htf_minutes, p.htf_len)
        ok_buy &= c > hm
        ok_sell &= c < hm
    if p.use_session:
        t_et = pd.Series(df.index.tz_convert("America/New_York"))
        sess = np.zeros(n, bool)
        for a, b in p.sessions_et.values():
            sess |= _in_window(t_et, a, b)
        ok_buy &= sess
        ok_sell &= sess
    buy, sell = raw_buy & ok_buy, raw_sell & ok_sell
    prev = lambda x: np.concatenate([[False], x[:-1]])                      # noqa: E731
    alert_buy, alert_sell = buy & ~prev(buy), sell & ~prev(sell)
    # cloud latch: bull while close is above both EMAs, bear below both, held inside
    latch, state = np.full(n, np.nan), np.nan
    top, bot = np.maximum(e8, e21), np.minimum(e8, e21)
    for i in range(n):
        if c[i] > top[i]:
            state = 1.0
        elif c[i] < bot[i]:
            state = 0.0
        latch[i] = state
    dist = np.where(c > top, c - top, np.where(c < bot, bot - c, 0.0))
    span = atr(h, l, c, p.heat_atr_len) * p.heat_atr_mult
    prox = np.where(span > 0, 1.0 - np.minimum(1.0, dist / np.where(span > 0, span, 1.0)), np.nan)
    ramped = prox if p.heat_ramp == "Linear" else (p.heat_exp_base ** prox - 1.0) / (p.heat_exp_base - 1.0)
    glow = p.heat_min_glow + (1.0 - p.heat_min_glow) * ramped
    return pd.DataFrame({"ema8": e8, "ema21": e21, "regime": reg, "slope_rate": rate,
                         "raw_buy": raw_buy, "raw_sell": raw_sell, "buy": buy, "sell": sell,
                         "alert_buy": alert_buy, "alert_sell": alert_sell,
                         "bull": latch, "heat_dist": dist, "prox": prox, "glow": glow}, index=df.index)


def band_alpha(glow: float, band: int, p: Params | None = None) -> float:
    """Opacity (0-1) of gradient band `band` (0 = against the 8 EMA) for a candle's glow, as the script's gradCol."""
    p = p or Params()
    pos = 1.0 - (band + 0.5) / p.bands
    t = 100.0 - (glow * pos) * (100.0 - p.heat_peak_transp)
    return 1.0 - max(0.0, min(100.0, round(t))) / 100.0


def signals(df: pd.DataFrame, p: Params | None = None) -> pd.DataFrame:
    """The alerts only: time, side, entry (the signal candle's close), bar index."""
    ce = compute(df, p)
    rows = []
    for i in np.flatnonzero(ce["alert_buy"].to_numpy() | ce["alert_sell"].to_numpy()):
        rows.append({"time": df.index[i], "i": int(i), "side": "buy" if ce["alert_buy"].iloc[i] else "sell",
                     "entry": float(df["close"].iloc[i])})
    return pd.DataFrame(rows, columns=["time", "i", "side", "entry"])
