"""The short message sent when a session had no trades (v0.9), written by Claude Code.

Claude gets the style guide (config/caption_style.md) and a few facts, never trade results,
and must reply with one or two casual lines. Like the captions, the reply is checked (no
numbers that aren't in the facts, not too long). If Claude isn't available or the reply is
rejected, one of the scripted lines below is used instead, picked at random so it varies.
"""
from __future__ import annotations

import json
import random
import shutil
import subprocess
import tempfile

from .claude_caption import NO_WINDOW, STYLE, check

SHORT = {"Business + New York": "New York"}
NEXT = {"Asia": "London", "London": "New York", "New York": "Asia tonight"}

UNTOUCHED = [
    "no pools touched in {s} so nothing to take. {n} next",
    "{s} never came to any of our pools, no trades. waiting on {n}",
    "quiet one in {s}, price didnt touch a single pool. back for {n}",
    "nothing in {s}, none of the pools got tagged. sitting on hands till {n}",
    "zero trades in {s}, price stayed away from every pool. {n} up next",
]
NOT_GOOD_ENOUGH = [
    "nothing clean in {s}, no setups worth taking so no trades. {n} next",
    "{s} was messy, nothing good enough to trade. sitting out till {n}",
    "no trades in {s}, the pools that got touched werent ones worth taking. waiting on {n}",
    "passed on {s}, no quality setups. back for {n}",
    "{s} didnt give us anything worth trading. {n} next",
]


def note_facts(summary: dict) -> dict:
    s = SHORT.get(summary["name"], summary["name"])
    return {"session": s, "next_session": NEXT.get(s, "the next session"),
            "what_happened": ("price didn't touch any of the pools" if summary.get("pools_touched", 0) == 0
                              else "pools were touched, but none were setups worth taking"),
            "trades_taken": 0}


def scripted_note(facts: dict, rng: random.Random | None = None) -> str:
    rng = rng or random.Random()
    lines = UNTOUCHED if facts["what_happened"].startswith("price didn't") else NOT_GOOD_ENOUGH
    return rng.choice(lines).format(s=facts["session"], n=facts["next_session"])


def claude_note(facts: dict, timeout: int = 120) -> tuple[str | None, str]:
    exe = shutil.which("claude")
    if not exe:
        return None, "Claude Code (`claude`) isn't installed or isn't on PATH"
    style = STYLE.read_text(encoding="utf-8") if STYLE.exists() else ""
    prompt = (
        "Write a short message for a trading Telegram group saying a session had no trades.\n\n"
        f"Style guide:\n{style}\n\n"
        f"Facts (don't add any others, no numbers, no prices, no results):\n{json.dumps(facts, indent=2)}\n\n"
        "Say there were no trades and why, in your own words, then where we go next. Vary the wording "
        "every time. One or two short lines. Reply with the message only."
    )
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
    why = check(text, facts) or (None if len(text) <= 220 else f"too long ({len(text)} chars)")
    return (None, f"rejected: {why}") if why else (text, "ok")


def write_note(summary: dict, use_claude: bool = True) -> tuple[str, str]:
    """(message, how it was written)."""
    facts = note_facts(summary)
    if use_claude:
        text, why = claude_note(facts)
        if text:
            return text, "written by Claude"
        return scripted_note(facts), f"scripted line ({why})"
    return scripted_note(facts), "scripted line"
