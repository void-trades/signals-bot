"""signals/clear_edge.py against the Pine script's rules."""
import numpy as np
import pandas as pd

from signals.clear_edge import Params, band_alpha, compute, signals


def frame(rows):
    idx = pd.date_range("2025-03-04 14:00", periods=len(rows), freq="3min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float)


def rising(n=60, step=1.0):
    return [(100 + k * step, 100 + k * step + 1.2, 100 + k * step - 0.2, 100 + k * step + 1.0) for k in range(n)]


def test_buy_needs_a_dip_below_the_previous_low_and_a_green_close_above_ema21():
    rows = rising()
    o, h, l, c = rows[-1]
    rows.append((c, c + 1.5, rows[-1][2] - 0.5, c + 1.0))      # dips under the previous low, closes green
    ce = compute(frame(rows))
    assert ce["raw_buy"].iloc[-1] and ce["buy"].iloc[-1] and ce["alert_buy"].iloc[-1]
    rows[-1] = (c, c + 1.5, rows[-2][2] + 0.1, c + 1.0)        # no dip: no signal
    assert not compute(frame(rows))["raw_buy"].iloc[-1]


def test_slope_filter_needs_more_than_the_minimum_rate():
    rows = rising(step=0.25)                                    # EMA21 rises ~0.25 pts/bar < 0.3
    o, h, l, c = rows[-1]
    rows.append((c, c + 0.5, rows[-1][2] - 0.3, c + 0.2))
    ce = compute(frame(rows))
    assert ce["raw_buy"].iloc[-1] and not ce["buy"].iloc[-1]
    assert compute(frame(rows), Params(min_slope_rate=0.1))["buy"].iloc[-1]


def test_back_to_back_signal_candles_alert_once():
    rows = rising()
    for _ in range(2):
        o, h, l, c = rows[-1]
        rows.append((c, c + 1.5, rows[-1][2] - 0.5, c + 1.0))
    ce = compute(frame(rows))
    assert ce["buy"].iloc[-2] and ce["buy"].iloc[-1]
    assert ce["alert_buy"].iloc[-2] and not ce["alert_buy"].iloc[-1]
    assert len(signals(frame(rows))) == 1


def test_cloud_latch_holds_inside_and_gradient_matches_the_script():
    ce = compute(frame(rising()))
    assert ce["bull"].iloc[-1] == 1.0
    assert abs(band_alpha(1.0, 0) - 0.9) < 1e-9 and abs(band_alpha(1.0, 4) - 0.1) < 1e-9
