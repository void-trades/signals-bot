"""Post session recap images to Telegram (the bot in .env: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID).

The chat can be your private chat with the bot (for checking) or a channel; only the ID changes.
Each image goes as a photo with its caption (the disclaimer is printed on the image). What has been posted is
recorded in output/recap/<date>/posted.json so a rerun never posts the same image twice.
"""
from __future__ import annotations

import html
import json
import os
from datetime import datetime, timezone
from pathlib import Path

CAPTION_LIMIT = 1024                     # Telegram's limit for a photo caption


def compose_caption(text: str) -> str:
    """Caption text (HTML parse mode). The disclaimer is on the image itself, so none is added here."""
    body = html.escape(text.strip(), quote=False)
    if len(body) > CAPTION_LIMIT:
        body = body[: CAPTION_LIMIT - 1].rstrip() + "…"
    return body


def read_captions(folder: Path) -> dict[str, str]:
    """captions.txt written by tools/session_recap.py: 'file.png: caption' per line."""
    path = folder / "captions.txt"
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if ": " in line:
                name, cap = line.split(": ", 1)
                out[name.strip()] = cap.strip()
    return out


def _posted_log(folder: Path) -> dict:
    p = folder / "posted.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _mark_posted(folder: Path, name: str, sent: dict) -> None:
    log = _posted_log(folder)
    log[name] = {"chats": sent, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (folder / "posted.json").write_text(json.dumps(log, indent=2), encoding="utf-8")


def target(chat: str) -> dict:
    """A TELEGRAM_CHAT_ID entry as API fields. "<chat>:<topic>" posts into a group topic
    (e.g. -1001234567890:5); a bare chat ID posts to the chat itself."""
    if ":" in chat:
        cid, thread = chat.rsplit(":", 1)
        return {"chat_id": cid, "message_thread_id": thread}
    return {"chat_id": chat}


def credentials() -> tuple[str, list[str]]:
    """The bot token and every chat to post to. TELEGRAM_CHAT_ID may list several, comma-separated
    (e.g. you and a tester); the channel later is just another ID. A group topic is written
    "<group ID>:<topic ID>" (tools/telegram_setup.py finds both)."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    raw = os.environ.get("TELEGRAM_CHAT_ID") or os.environ.get("TELEGRAM_CHANNEL_ID", "")
    chats = [c.strip() for c in raw.split(",") if c.strip()]
    if not token or not chats:
        raise SystemExit("TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be in .env "
                         "(run tools/telegram_setup.py --save).")
    return token, chats


def send_photo(token: str, chat: str, image: Path, caption_html: str, as_file: bool = False) -> int:
    """Send one image (as a photo, or as a file to skip Telegram's compression); returns the message id.
    Errors never include the token."""
    import requests

    method, field = ("sendDocument", "document") if as_file else ("sendPhoto", "photo")
    url = f"https://api.telegram.org/bot{token}/{method}"
    with open(image, "rb") as fh:
        try:
            r = requests.post(url, data={**target(chat), "caption": caption_html, "parse_mode": "HTML"},
                              files={field: (image.name, fh, "image/png")}, timeout=60)
        except requests.RequestException as e:
            raise SystemExit(f"Couldn't reach Telegram: {type(e).__name__}") from None
    out = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if not out.get("ok"):
        raise SystemExit(f"Telegram refused {image.name}: {out.get('description', r.status_code)}")
    return int(out["result"]["message_id"])


def post_day(folder: Path, sessions: list[str] | None = None, dry_run: bool = False, force: bool = False,
             as_file: bool = False) -> list[str]:
    """Post the day's recap images in session order. Returns what was (or would be) posted."""
    captions = read_captions(folder)
    if not (folder / "captions.txt").exists():
        raise SystemExit(f"No captions.txt in {folder}: render the day first (tools/session_recap.py).")
    if not captions:
        return ["nothing to post: no session had a winning trade to show"]
    posted = _posted_log(folder)
    done = []
    token = chats = None
    for name in sorted(captions):                    # files are numbered in session order
        if sessions and not any(s in name for s in sessions):
            continue
        img = folder / name
        if not img.exists():
            continue
        if name in posted and not force:
            done.append(f"skipped {name} (already posted)")
            continue
        cap = compose_caption(captions[name])
        if dry_run:
            done.append(f"would post {name}\n    {cap.replace(chr(10), chr(10) + '    ')}")
            continue
        if token is None:
            token, chats = credentials()
        sent, failed = {}, []
        for chat in chats:                           # one person failing doesn't stop the others
            try:
                sent[chat] = send_photo(token, chat, img, cap, as_file=as_file)
            except SystemExit as e:
                failed.append(f"{chat}: {e}")
        if sent:
            _mark_posted(folder, name, sent)
        done.append(f"posted {name} to {len(sent)} of {len(chats)} chat(s)"
                    + (" | failed " + "; ".join(failed) if failed else ""))
    return done


def send_message(token: str, chat: str, text_html: str) -> int:
    """Send a text message; returns the message id. Errors never include the token."""
    import requests

    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={**target(chat), "text": text_html, "parse_mode": "HTML"}, timeout=30)
    except requests.RequestException as e:
        raise SystemExit(f"Couldn't reach Telegram: {type(e).__name__}") from None
    out = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if not out.get("ok"):
        raise SystemExit(f"Telegram refused the message: {out.get('description', r.status_code)}")
    return int(out["result"]["message_id"])


def post_note(folder: Path, key: str, text: str, dry_run: bool = False, force: bool = False) -> list[str]:
    """Send a session's text note (e.g. no trades in Asia) once, to every chat."""
    name = f"note_{key}"
    if name in _posted_log(folder) and not force:
        return [f"skipped {name} (already sent)"]
    body = compose_caption(text)
    if dry_run:
        return [f"would send {name}: {body}"]
    token, chats = credentials()
    sent, failed = {}, []
    for chat in chats:
        try:
            sent[chat] = send_message(token, chat, body)
        except SystemExit as e:
            failed.append(f"{chat}: {e}")
    if sent:
        _mark_posted(folder, name, sent)
    return [f"sent {name} to {len(sent)} of {len(chats)} chat(s): {text}"
            + (" | failed " + "; ".join(failed) if failed else "")]
