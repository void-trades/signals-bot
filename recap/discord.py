"""Post the recap images to a Discord channel through a webhook."""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

from .config import to_display
from .render.theme import OUTCOME_LABEL, fmt_price, fmt_r, fmt_usd, theme
from .strategy import Trade


def _hex(colour: str) -> int:
    return int(colour.lstrip("#"), 16)


def _send(webhook: str, payload: dict, image: Path) -> None:
    payload = dict(payload)
    payload["attachments"] = [{"id": 0, "filename": image.name}]
    for attempt in range(5):
        with open(image, "rb") as f:
            resp = requests.post(
                webhook + ("&" if "?" in webhook else "?") + "wait=true",
                data={"payload_json": json.dumps(payload)},
                files={"files[0]": (image.name, f, "image/png")},
                timeout=60,
            )
        if resp.status_code == 429:                       # rate limited: wait as told
            time.sleep(float(resp.json().get("retry_after", 2)) + 0.25)
            continue
        resp.raise_for_status()
        time.sleep(0.6)                                   # stay well inside webhook limits
        return
    raise RuntimeError("Discord kept rate-limiting the webhook; try again later.")


def post_recap(webhook: str, settings: dict, day_label: str, summary_png: Path,
               items: list[tuple[Trade, dict, Path]]) -> None:
    th = theme(settings.get("theme", "dark"))
    brand = settings["brand"]
    identity = {"username": brand["name"]}

    trades = [t for t, _, _ in items]
    wins = sum(1 for t in trades if t.r > 0)
    losses = sum(1 for t in trades if t.r < 0)
    net = sum(t.r for t in trades)
    desc = (f"**{len(trades)}** setups  ·  **{wins}W / {losses}L**  ·  Net **{fmt_r(net)}**"
            if trades else "No setups met the model's criteria today.")
    _send(webhook, {**identity, "embeds": [{
        "title": f"End-of-Day Recap  ·  {day_label}",
        "description": desc,
        "color": _hex(th["accent"]),
        "image": {"url": f"attachment://{summary_png.name}"},
        "footer": {"text": f"{brand['model_name']} {brand.get('model_version', '')}".strip()},
    }]}, summary_png)

    for i, (t, inst, png) in enumerate(items, 1):
        dec = int(inst.get("price_decimals", 2))
        colour = th["target"] if t.r > 0 else (th["stop"] if t.r < 0 else th["muted"])
        result = fmt_r(t.r)
        if t.pnl_usd is not None:
            result += f"  ({fmt_usd(t.pnl_usd)}/ct)"
        _send(webhook, {**identity, "embeds": [{
            "title": f"{inst['code']}  ·  {t.direction.capitalize()}  ·  {t.session_pool.label} pool  ·  {t.session} session",
            "color": _hex(colour),
            "fields": [
                {"name": "Entry", "value": f"{fmt_price(t.entry, dec)} @ {to_display(t.times['entry'], settings):%H:%M}", "inline": True},
                {"name": "Stop", "value": fmt_price(t.stop, dec), "inline": True},
                {"name": "Target", "value": fmt_price(t.target, dec), "inline": True},
                {"name": "Exit", "value": f"{fmt_price(t.exit_price, dec)} @ {to_display(t.times['exit'], settings):%H:%M}", "inline": True},
                {"name": "Outcome", "value": OUTCOME_LABEL.get(t.exit_reason, t.exit_reason), "inline": True},
                {"name": "Result", "value": result, "inline": True},
            ],
            "image": {"url": f"attachment://{png.name}"},
            "footer": {"text": f"Setup {i} of {len(items)}  ·  {brand['disclaimer']}"[:2048]},
        }]}, png)
