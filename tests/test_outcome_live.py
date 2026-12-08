"""signals/outcome.py and the live bot's messages and follow-ups."""
import numpy as np
import pandas as pd

from signals.live import follow_up, result_text, signal_text
from signals.outcome import levels, play


def frame(closes):
    c = np.array(closes, float)
    idx = pd.date_range("2025-03-04 14:00", periods=len(c), freq="3min", tz="UTC")
    return pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c}, index=idx)


def test_levels_and_play_stop_first_on_a_candle_reaching_both():
    stop, tg = levels("buy", 100.0, 2.0, 1.5, [2.0])
    assert stop == 97.0 and tg == [104.0]
    df = frame([100, 101, 103.5, 106])
    assert play(df, 0, "buy", 100.0, stop, tg)["result"] == "target"
    df = frame([100, 98, 96, 110])
    assert play(df, 0, "buy", 100.0, stop, tg)["result"] == "stop"


def test_messages_and_follow_up():
    t = signal_text("buy", 3600.0, 3595.0, [3610.0], 30.25, "room")
    assert "LONG XAUUSD" in t and "GC 3,630.25" in t and "Stop: 3,595.00" in t
    df = frame([3600, 3603, 3606, 3611])
    st = {"open": [{"id": "x", "time": str(df.index[0]), "side": "buy", "entry": 3600.0, "stop": 3595.0,
                    "targets": [3610.0]}], "closed": []}
    posted = []
    follow_up(df, st, lambda text, photo, reply: posted.append(text), 8)
    assert not st["open"] and st["closed"][0]["result"] == "target" and "+10.00 points" in posted[0]
    assert "Stop hit" in result_text({"side": "sell", "entry": 1.0, "targets": [0.5], "stop": 1.5}, "stop", 1.5, -0.5)
