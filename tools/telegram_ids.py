"""Find the VIP group's chat id and the signals topic id.

Add the signals bot to the VIP group (as an admin that can post), then post any message in the signals topic, then:
  python tools\\telegram_ids.py
It lists the groups and topics the bot has seen messages in (from Telegram's getUpdates). Copy the two numbers into
.env as TELEGRAM_VIP_CHAT_ID and TELEGRAM_SIGNALS_TOPIC_ID.
"""
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
tok = os.environ.get("TELEGRAM_SIGNALS_BOT_TOKEN")
if not tok:
    sys.exit("TELEGRAM_SIGNALS_BOT_TOKEN is missing from .env")
r = requests.get(f"https://api.telegram.org/bot{tok}/getUpdates", timeout=30)
r.raise_for_status()
seen = {}
for u in r.json().get("result", []):
    m = u.get("message") or u.get("channel_post") or u.get("my_chat_member") or {}
    chat = m.get("chat") or {}
    if not chat:
        continue
    topic = m.get("message_thread_id")
    name = (m.get("reply_to_message") or {}).get("forum_topic_created", {}).get("name") or \
        (m.get("forum_topic_created") or {}).get("name") or ""
    seen[(chat.get("id"), topic)] = (chat.get("title") or chat.get("username") or "", name)
if not seen:
    print("No messages seen yet: post a message in the signals topic (after adding the bot), then run this again.")
for (cid, topic), (title, tname) in seen.items():
    print(f"group: {title!r}  TELEGRAM_VIP_CHAT_ID={cid}" + (f"   topic {tname!r}: TELEGRAM_SIGNALS_TOPIC_ID={topic}" if topic else "   (no topic)"))
