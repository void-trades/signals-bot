"""Append every recapped trade to data/trade_log.csv: the model's running track record."""
from __future__ import annotations

from datetime import date

import pandas as pd

from .config import ROOT
from .strategy import Trade

LOG_PATH = ROOT / "data" / "trade_log.csv"


def record(day: date, trades: list[Trade], model_version: str) -> None:
    rows = [{
        "id": t.id,
        "date": day.isoformat(),
        "instrument": t.instrument,
        "direction": t.direction,
        "session": t.session,
        "session_pool": t.session_pool.label,
        "tap_time": t.times["tap"].isoformat(),
        "entry_time": t.times["entry"].isoformat(),
        "exit_time": t.times["exit"].isoformat(),
        "entry": t.entry,
        "stop": t.stop,
        "target": t.target,
        "exit": t.exit_price,
        "exit_reason": t.exit_reason,
        "r": t.r,
        "pnl_ticks": t.pnl_ticks,
        "pnl_usd": t.pnl_usd,
        "model_version": model_version,
    } for t in trades]
    new = pd.DataFrame(rows)
    existed = LOG_PATH.exists()
    if existed:
        old = pd.read_csv(LOG_PATH)
        old = old[old["date"] != day.isoformat()]      # re-running a day replaces it
        new = pd.concat([old, new], ignore_index=True) if len(new) else old
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if len(new):
        new.sort_values(["date", "entry_time"]).to_csv(LOG_PATH, index=False)
    elif existed:
        new.to_csv(LOG_PATH, index=False)
