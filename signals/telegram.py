"""Posting to the VIP group's signals topic (TELEGRAM_SIGNALS_BOT_TOKEN, TELEGRAM_VIP_CHAT_ID,
TELEGRAM_SIGNALS_TOPIC_ID in .env)."""
from __future__ import annotations

import os
from pathlib import Path

import requests


def _cfg() -> tuple[str, str, str | None]:
    tok, chat = os.environ.get("TELEGRAM_SIGNALS_BOT_TOKEN"), os.environ.get("TELEGRAM_VIP_CHAT_ID")
    if not tok or not chat:
        raise RuntimeError("TELEGRAM_SIGNALS_BOT_TOKEN / TELEGRAM_VIP_CHAT_ID are missing from .env")
    return tok, chat, os.environ.get("TELEGRAM_SIGNALS_TOPIC_ID") or None


def send(text: str, photo: Path | None = None, reply_to: int | None = None) -> int | None:
    """Post to the signals topic; returns the message id."""
    tok, chat, topic = _cfg()
    data = {"chat_id": chat, "parse_mode": "HTML"}
    if topic:
        data["message_thread_id"] = topic
    if reply_to:
        data["reply_to_message_id"] = reply_to
        data["allow_sending_without_reply"] = True
    if photo is not None and Path(photo).exists():
        with open(photo, "rb") as fh:
            r = requests.post(f"https://api.telegram.org/bot{tok}/sendPhoto", data={**data, "caption": text},
                              files={"photo": fh}, timeout=60)
    else:
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", data={**data, "text": text}, timeout=30)
    r.raise_for_status()
    return r.json().get("result", {}).get("message_id")
