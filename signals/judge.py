"""Claude's call on a signal, with only the context up to its candle: take it or not.

Claude gets the signal, the context (signals/context.py), the chart picture (context drawn, the cloud), the rules
below, its lessons from Thomas's labels (vault/Signals.md) and, once fitted, how often Thomas took signals like it.
Without Claude a scripted rule stands in (baseline).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LESSONS = ROOT / "vault" / "Signals.md"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

RULES = """\
A Clear Edge signal is a pullback entry with the trend (a long: a green candle that dipped under the previous
low and closed above the 21 EMA, with price above the 89 EMA and the 21 EMA rising; a short is the mirror).
Take it only when the context gives it room and reason to work:
- Don't take a long straight into a session offer pool (sellers) or the session's upside range level close above,
  or a short straight into a session bid pool (buyers) or the downside level close below: price is likely to
  reverse there. Bigger pools matter (a pool protecting the session high/low, a major swing, a pool from a whole
  clean swing); small pools from a pullback inside a bigger swing, or drawn to a candle inside one, matter little.
- Don't take a signal against a bigger pool that is holding (e.g. a long while price is rejecting from a session
  offer pool overhead, or sitting under the session high's protection).
- A signal off a pool on its own side (a long bouncing from a bid pool) with room to the next pool against it is
  the best kind.
Judge only from what is known at the signal candle's close."""


def lessons_text() -> str:
    return LESSONS.read_text(encoding="utf-8") if LESSONS.exists() else "(none yet)"


def baseline(ctx: dict) -> tuple[bool, str]:
    """Scripted stand-in: skip when a sizeable pool against the trade, or the session's range level, is within
    1 ATR of the entry."""
    a_ = ctx["signal"]["atr_3m"] or 1.0
    ag = ctx.get("nearest_pool_against")
    if ag and ag["distance_atr"] <= 1.0 and (ag["protects"] or ag["swing_atr"] >= 4) and \
            not ag["from_small_pullback_in_bigger_swing"] and not ag["drawn_to_a_candle_inside_bigger_swing"]:
        return False, f"{ag['type']} {ag['side'].split()[0]} pool {ag['distance_points']} pts away"
    room = (ctx.get("session") or {}).get("room_to_target_level_points")
    if room is not None and room <= a_:
        return False, f"only {room} pts to the session's range level"
    return True, "room to the next pool against it"


def run_claude(prompt: str, image: Path | None, timeout: int = 150, model: str | None = None) -> tuple[str | None, str]:
    """One `claude -p` call. `model`: e.g. "sonnet" or "haiku" (cheaper on the usage limit); None = Claude Code's
    default."""
    exe = shutil.which("claude")
    if not exe:
        return None, "Claude Code (`claude`) isn't on PATH"
    with tempfile.TemporaryDirectory() as tmp:
        args = [exe, "-p", "--output-format", "json", "--max-turns", "1"]
        if image is not None and Path(image).exists():
            shutil.copy(image, Path(tmp) / "chart.png")
            args = [exe, "-p", "--output-format", "json", "--max-turns", "4", "--allowedTools", "Read"]
            prompt = "First open chart.png in this folder with the Read tool and look at it.\n\n" + prompt
        if model:
            args += ["--model", model]
        try:
            r = subprocess.run(args, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=tmp,
                               encoding="utf-8", creationflags=NO_WINDOW)
        except subprocess.TimeoutExpired:
            return None, "Claude took too long"
    try:
        out = json.loads(r.stdout)
        text = str(out.get("result", "")).strip()
        return (None, f"Claude reported an error: {text[:120]}") if out.get("is_error") or not text else (text, "ok")
    except (json.JSONDecodeError, AttributeError):
        return None, f"unexpected reply from Claude (exit {r.returncode})"


def judge(ctx: dict, image: Path | None, use_claude: bool = True, hint: float | None = None,
          timeout: int = 150) -> tuple[bool, str, str]:
    """(take, why, who) — who is 'claude' or 'baseline'."""
    if not use_claude:
        t, why = baseline(ctx)
        return t, why, "baseline"
    show = {k: v for k, v in ctx.items() if not k.startswith("_")}
    prompt = (
        "You filter live trading signals on XAUUSD (gold, 3-minute candles) for RogueTrader's VIP channel. A signal "
        "has just fired on the close of the latest candle. Decide whether he would take it.\n\n"
        f"Rules:\n{RULES}\n\n"
        f"What his labels have taught so far:\n{lessons_text()}\n\n"
        + (f"Signals like this one were taken {round(100 * hint)}% of the time in his labels so far (a hint).\n\n"
           if hint is not None else "")
        + f"The signal and its context:\n{json.dumps(show, indent=1)}\n\n"
        'Reply with JSON only: {"take": true|false, "why": "one short sentence"}')
    text, why = run_claude(prompt, image, timeout)
    if not text:
        t, w = baseline(ctx)
        return t, f"{w} (baseline: {why})", "baseline"
    try:
        out = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        return bool(out.get("take")), str(out.get("why", ""))[:300], "claude"
    except Exception:
        t, w = baseline(ctx)
        return t, f"{w} (baseline: Claude's reply wasn't JSON)", "baseline"
