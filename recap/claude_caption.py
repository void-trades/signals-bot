"""Have Claude Code write a recap caption (testing; the script captions stay the default).

Claude gets only the session's facts (every number it may use) plus the style guide in
config/caption_style.md, runs headless (`claude -p`) in an empty folder with no tools, and must
reply with just the caption. The reply is checked: any number not in the facts, or a caption
that's too long or empty, is rejected and the script's draft is used instead. Needs Claude Code
installed and signed in on this PC; each caption uses a little of your Claude allowance.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

# On Windows, `claude` is a console program: without this flag each call from the (windowless)
# scheduled tasks flashes a terminal window on the desktop. 0 elsewhere.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

from .caption import _short, _usd, pool_session
from .config import ROOT, to_display

STYLE = ROOT / "config" / "caption_style.md"
MAX_LEN = 450


def session_facts(rec, items, next_name, df, sessions, day_start, settings) -> dict:
    """Everything Claude may say, as plain facts. Numbers outside this are rejected."""
    hhmm = lambda t: f"{to_display(df.index[t.tap_idx], settings):%H:%M}"   # noqa: E731
    trades = sorted(rec.trades, key=lambda t: t.tap_idx)
    net = round(sum(t.points for t in trades), 2)
    winners = [t for t in trades if t.lanes >= 1]
    held = [t for t, k in items if k == "held"]
    rev = [t for t, k in rec.shown if k == "reversal"]
    facts = {
        "session": _short(rec.name), "next_session": _short(next_name) if next_name else "the close",
        "session_points": f"{net:+.0f}", "trades": len(trades),
        "flow": [f"{hhmm(t)} {'long' if t.side == 'buy' else 'short'} off a {'bid' if t.side == 'buy' else 'offer'} "
                 f"pool: {t.points:+.0f} pts" for t in trades if abs(t.points) > 1e-9],
    }
    if winners:
        best = max(held or winners, key=lambda t: t.points)
        src = pool_session(best.pool, df, sessions, day_start)
        kind = "bid" if best.side == "buy" else "offer"
        facts["best_move"] = {
            "time": hhmm(best), "direction": "long" if best.side == "buy" else "short",
            "pool": f"{src + ' ' if src and src != facts['session'] else ''}{kind} pool",
            "lanes": best.lanes, "points": f"{best.points:+.0f}", "dollars_1_NQ": _usd(best.points),
            "reached_full_session_range": bool(getattr(best, "range_hit", False)),
            "volume_at_pool": __import__("recap.render.dealer", fromlist=["volume_at"]).volume_at(df, best),
            "entry": ("over and under (offer pool broke above, closed back below)" if getattr(best, "kind", "") == "ou"
                      and best.side == "sell" else "under and over (bid pool broke below, closed back above)"
                      if getattr(best, "kind", "") == "ou" else "touch of the pool"),
        }
        won = sum(t.points for t in winners if t.points > 0)
        facts["one_and_done"] = bool(len(held) == 1 and not [t for t, k in items if k == "reversal"]
                                     and (len(winners) == 1 or held[0].points >= 0.4 * won))
    if rev:
        facts["direction_flip"] = (f"the {'offer' if rev[0].side == 'sell' else 'bid'} side gave way at {hhmm(rev[0])}, "
                                   f"flipping things {'up' if rev[0].side == 'sell' else 'down'}")
    return facts


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").lstrip("+-").lstrip("0") or "0" for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def check(caption: str, facts: dict) -> str | None:
    """None if fine, else why it was rejected."""
    if not caption.strip():
        return "empty reply"
    if len(caption) > MAX_LEN:
        return f"too long ({len(caption)} chars)"
    allowed = _numbers(json.dumps(facts)) | {"1"}           # "1 NQ"
    allowed |= {p for t in re.findall(r"\d\d:\d\d", json.dumps(facts)) for p in t.split(":")}
    extra = _numbers(caption) - allowed
    return f"numbers not in the facts: {', '.join(sorted(extra))}" if extra else None


def claude_caption(facts: dict, draft: str, timeout: int = 180) -> tuple[str | None, str]:
    """(caption or None, note). None means use the script's draft."""
    exe = shutil.which("claude")
    if not exe:
        return None, "Claude Code (`claude`) isn't installed or isn't on PATH"
    style = STYLE.read_text(encoding="utf-8") if STYLE.exists() else ""
    prompt = (
        "Write the caption for a trading session recap image that goes to a Telegram group.\n\n"
        f"Style guide:\n{style}\n\n"
        f"Session facts (use only these numbers, don't invent or work out new ones):\n"
        f"{json.dumps(facts, indent=2)}\n\n"
        f"For reference, the automatic draft was:\n{draft}\n\n"
        "Reply with the caption text only, nothing else."
    )
    with tempfile.TemporaryDirectory() as empty:            # no project files, no CLAUDE.md
        try:
            r = subprocess.run([exe, "-p", "--output-format", "json", "--max-turns", "1"], input=prompt,
                               capture_output=True, text=True, timeout=timeout, cwd=empty,
                               encoding="utf-8", creationflags=NO_WINDOW)
        except subprocess.TimeoutExpired:
            return None, "Claude took too long"
    try:
        out = json.loads(r.stdout)
        text = str(out.get("result", "")).strip().strip('"')
        if out.get("is_error"):
            return None, f"Claude reported an error: {text[:120]}"
    except (json.JSONDecodeError, AttributeError):
        return None, f"unexpected reply from Claude (exit {r.returncode})"
    why = check(text, facts)
    return (None, f"rejected: {why}") if why else (text, "ok")


def run_claude(prompt: str, timeout: int = 120) -> tuple[str | None, str]:
    """Ask Claude Code (headless, in an empty folder, one turn) for a short text. (text, note)."""
    exe = shutil.which("claude")
    if not exe:
        return None, "Claude Code (`claude`) isn't installed or isn't on PATH"
    with tempfile.TemporaryDirectory() as empty:
        try:
            r = subprocess.run([exe, "-p", "--output-format", "json", "--max-turns", "1"], input=prompt,
                               capture_output=True, text=True, timeout=timeout, cwd=empty, encoding="utf-8",
                               creationflags=NO_WINDOW)
        except subprocess.TimeoutExpired:
            return None, "Claude took too long"
    try:
        out = json.loads(r.stdout)
        text = str(out.get("result", "")).strip().strip('"')
        if out.get("is_error"):
            return None, f"Claude reported an error: {text[:120]}"
    except (json.JSONDecodeError, AttributeError):
        return None, f"unexpected reply from Claude (exit {r.returncode})"
    return text, "ok"
