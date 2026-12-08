# Signals bot: notes for Claude Code

XAUUSD (OANDA, 3-minute) Clear Edge Algo signals filtered by Claude, posted to the VIP Telegram signals topic.
See README.md for the plan.

## Rules
1. Never print, commit or send the contents of `.env`.
2. Never post to Telegram unless Thomas asks (or the scheduled live job runs). Use dry runs.
3. Training replays are chronological: a signal is judged only with data up to its candle's close. No hindsight.
4. 2022-2025 is for training and optimisation; 2026 is held out until Thomas says to test on it.
5. Points only (no P&L) until Thomas says otherwise.
6. `recap/` is copied from C:\eod-recap; changes made here don't affect the recap bot (and vice versa).
7. Thomas pushes to git himself: give him the commands.
