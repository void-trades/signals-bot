"""One function that loads data and runs the model for one instrument and one day."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from .config import instrument_config
from .data import load_bars, resample
from .strategy import Pool, Trade, run_model


@dataclass
class DayResult:
    code: str
    inst: dict
    params: dict
    df1: pd.DataFrame
    df5: pd.DataFrame
    trades: list[Trade]
    pools: list[Pool]
    info: dict


def analyse_day(code: str, settings: dict, day: date, *, demo: bool = False,
                refresh: bool = False, overrides: dict | None = None,
                bars: tuple[pd.DataFrame, pd.DataFrame] | None = None) -> DayResult:
    """`overrides` replaces strategy parameters (for experiments); `bars` reuses loaded data."""
    inst, params = instrument_config(settings, code)
    if overrides:
        params.update(overrides)
    if bars is not None:
        df1, df5 = bars
        trades, pools, info = run_model(df5, df1, inst, params, settings, day)
        return DayResult(code, inst, params, df1, df5, trades, pools, info)
    df1 = load_bars(code, inst, settings, day, demo=demo, refresh=refresh)
    if df1.empty:
        raise RuntimeError(f"{code}: no bars for {day}")
    df5 = resample(df1, int(params["timeframe_minutes"]))
    trades, pools, info = run_model(df5, df1, inst, params, settings, day)
    return DayResult(code, inst, params, df1, df5, trades, pools, info)
