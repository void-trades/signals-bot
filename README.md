# Signals bot (XAUUSD / GC)

Clear Edge Algo signals on 3-minute XAUUSD (OANDA), filtered by Claude's reasoning (session ranges, liquidity
pools, the day's context), posted to the VIP Telegram signals topic: direction, entry (XAUUSD and GC), target(s)
and stop; a follow-up when the target or stop is hit, with points.

Pipeline (live): every 3-minute candle close -> the Clear Edge signal is computed in Python from OANDA candles ->
Claude judges it with the context available up to that candle -> taken signals are posted; nothing else is.

Training: a chronological replay (candle by candle, no hindsight) of 2022-2025; 2026 is held out. For each signal
the raw script's picture (EMA cloud + signals) next to Claude's (context + only the signals it would take); labels
take / skip / missed. Stops and targets optimised on the training years, checked on the held-out period.

Reused from the recap bot (C:\eod-recap): `recap/` (data, sessions, swings, pool book, Clear Edge port, charts) and
`tools/relevance_loop.py` (Claude's pool relevance).

Setup: `pip install -r requirements.txt`; copy `.env.example` to `.env` and fill it in.
