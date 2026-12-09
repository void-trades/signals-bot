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

## Pieces

| File | What it does |
|---|---|
| `signals/clear_edge.py` | Clear Edge Signals (8 Dec 2026 Pine version): signal, filters, alert (first of back-to-back), cloud/heatmap. Matched TradingView 94/94 buys and sells on 27 Nov - 8 Dec 2026. |
| `signals/data.py` | OANDA XAU_USD 3-minute candles (history cached by month in `data/oanda/`, live), GC-XAUUSD gap, TradingView CSV reader. |
| `signals/context.py` | The context at a signal candle, no hindsight: session (back-to-back windows, `config/settings.yaml`), its high/low so far and range levels, the pools standing (24 h or until broken) with size, protection, small-pullback / partial-swing flags, the nearest pool against and behind the trade, recent 15-minute candles; the bigger pools for the picture. |
| `signals/judge.py` | Claude's take/skip with the rules, its lessons (`vault/Signals.md`) and the model's hint; a scripted stand-in without Claude. |
| `signals/render.py` | The pictures (TradingView style, recap green/red cloud): the script's view and Claude's view with context. |
| `signals/outcome.py` | Stop/target play-out (ATR multiples, stop first on a candle reaching both, max hours). |
| `signals/learn.py` | The model of Thomas's answers and Claude's lesson rewrite. |
| `tools/replay.py` | Training, a session at a time in time order: Claude judges each signal at its candle's close; two session pictures (every signal numbered / Claude's takes with the context and projected session highs/lows); Thomas lists the takes that shouldn't have gone through and the skips that should have, by number, with a reason; figures and the [N/5] counter. |
| `tools/optimise.py` | The script's settings (slope minimum and bars, EMA and regime lengths, HTF lock) on 2022-2025: the most successful signals a day (price runs 2 ATR before 1 ATR against within 2 hours, `config/signals.yaml`) without too many for Claude. No stop/target yet. |
| `signals/live.py` | The live bot (`python -m signals.live [--dry-run]`): new signal -> context -> Claude -> post; follow-ups on target/stop. |
| `signals/telegram.py`, `tools/telegram_ids.py` | Posting to the VIP signals topic; finding its chat and topic ids. |
| `tools/setup_task.ps1` | The scheduled task: the live bot every 3 minutes. |
| `config/signals.yaml` | Signal filters, stop/target, judge and live settings. |

## Getting it running
1. `.env`: OANDA_TOKEN / OANDA_ENV (from the recap bot), DATABENTO_API_KEY (optional), TELEGRAM_SIGNALS_BOT_TOKEN.
2. `pip install -r requirements.txt`
3. Training: `python tools\replay.py --from 2022-01-03 --to 2022-03-31` (downloads and caches the OANDA months it needs).
4. Telegram: add the bot to the VIP group as an admin, post in the signals topic, `python tools\telegram_ids.py`, put the
   two ids in `.env`.
5. Live: `python -m signals.live --dry-run` on a few candles, then `tools\setup_task.ps1` (only once Thomas says go live).

## Optimisation loop

`python tools\optimise_loop.py [--rounds N] [--resume output\optimise_loop\<run>]`: the script tests detection
settings from `signals/detect.MENU`; each round Claude reads the 2022-2024 results and picks what to try next.
Every signal is judged by one fixed trade (`optimise:` in config/signals.yaml). 2025 is checked once at the end
(Claude never sees it); 2026 stays locked. Claude's ideas for new detection logic go to `research/optimise/ideas.md`
and are built into `signals/detect.py` in a working session. Round notes: `vault/Optimise.md`.
