"""Daily summary card: KPIs plus a table of every setup the model took."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from ..strategy import Trade
from ..config import to_display
from .theme import OUTCOME_LABEL, fmt_price, fmt_r, fmt_usd, setup_fonts, theme

DPI = 150
ROW_H = 0.42          # inches per table row


def render_summary(trades: list[tuple[Trade, dict]], settings: dict, day_label: str,
                   instruments: list[str], out_path: Path) -> Path:
    setup_fonts()
    th = theme(settings.get("theme", "dark"))
    brand = settings["brand"]

    rows = len(trades)
    height = max(7.2, 4.6 + rows * ROW_H)
    fig = plt.figure(figsize=(12.8, height), dpi=DPI, facecolor=th["bg"])

    def Y(inches_from_top: float) -> float:
        return 1 - inches_from_top / height

    # Header
    fig.text(0.035, Y(0.42), f"{brand['name'].upper()}  ·  END-OF-DAY RECAP", fontsize=8.5,
             color=th["accent"], fontweight="semibold", va="center")
    fig.text(0.035, Y(0.85), day_label, fontsize=22, fontweight="bold", color=th["text"], va="center")
    fig.text(0.035, Y(1.22), f"{brand['model_name']} model  ·  {'  ·  '.join(instruments)}",
             fontsize=9.5, color=th["muted"], va="center")

    # KPI tiles
    wins = sum(1 for t, _ in trades if t.r > 0)
    losses = sum(1 for t, _ in trades if t.r < 0)
    net_r = sum(t.r for t, _ in trades)
    win_rate = f"{wins / rows:.0%}" if rows else "—"
    usd = [t.pnl_usd for t, _ in trades if t.pnl_usd is not None]
    net_col = th["target"] if net_r > 0 else (th["stop"] if net_r < 0 else th["text"])
    kpis = [
        ("SETUPS", str(rows), th["text"]),
        ("WINS / LOSSES", f"{wins} / {losses}", th["text"]),
        ("WIN RATE", win_rate, th["text"]),
        ("NET RESULT", fmt_r(net_r) if rows else "—", net_col),
        ("FUTURES P&L / CT", fmt_usd(sum(usd)) if usd else "—",
         th["target"] if usd and sum(usd) > 0 else (th["stop"] if usd and sum(usd) < 0 else th["text"])),
    ]
    tile_w, gap, x0 = 0.176, 0.0115, 0.035
    tile_top, tile_h = 1.55, 0.95
    for i, (label, value, col) in enumerate(kpis):
        x = x0 + i * (tile_w + gap)
        fig.add_artist(FancyBboxPatch((x, Y(tile_top + tile_h)), tile_w, tile_h / height,
                                      boxstyle="round,pad=0,rounding_size=0.006",
                                      transform=fig.transFigure, fc=th["panel"], ec=th["rule"], lw=0.8))
        fig.text(x + 0.012, Y(tile_top + 0.25), label, fontsize=7.5, color=th["faint"],
                 fontweight="semibold", va="center")
        fig.text(x + 0.012, Y(tile_top + 0.62), value, fontsize=17, color=col,
                 fontweight="bold", va="center")

    # Table
    top = tile_top + tile_h + 0.45
    cols = [("TIME", 0.035, "left"), ("MARKET", 0.105, "left"), ("SIDE", 0.185, "left"),
            ("SESSION", 0.245, "left"), ("ENTRY", 0.425, "right"), ("STOP", 0.51, "right"),
            ("TARGET", 0.595, "right"), ("EXIT", 0.68, "right"), ("OUTCOME", 0.715, "left"),
            ("RESULT", 0.965, "right")]
    for label, x, ha in cols:
        fig.text(x, Y(top), label, fontsize=7.5, color=th["faint"], fontweight="semibold",
                 ha=ha, va="center")
    fig.add_artist(plt.Line2D([0.035, 0.965], [Y(top + 0.2)] * 2, color=th["rule"], lw=0.8))

    if not trades:
        fig.text(0.5, Y(top + 0.85), "No setups met the model's criteria today.",
                 fontsize=12, color=th["muted"], ha="center", va="center")
    for r, (t, inst) in enumerate(trades):
        y = top + 0.45 + r * ROW_H
        dec = int(inst.get("price_decimals", 2))
        col = th["target"] if t.r > 0 else (th["stop"] if t.r < 0 else th["muted"])
        side_col = th["target"] if t.direction == "long" else th["stop"]
        values = [to_display(t.times["entry"], settings).strftime("%H:%M"), inst["code"], t.direction.capitalize(), t.session,
                  fmt_price(t.entry, dec), fmt_price(t.stop, dec), fmt_price(t.target, dec),
                  fmt_price(t.exit_price, dec), OUTCOME_LABEL.get(t.exit_reason, t.exit_reason), fmt_r(t.r)]
        for (label, x, ha), v in zip(cols, values):
            color, weight = th["text"], "normal"
            if label == "SIDE":
                color = side_col
            if label == "RESULT":
                color, weight = col, "bold"
            if label in ("MARKET",):
                weight = "semibold"
            fig.text(x, Y(y), v, fontsize=9.5, color=color, fontweight=weight, ha=ha, va="center")
        fig.add_artist(plt.Line2D([0.035, 0.965], [Y(y + ROW_H / 2)] * 2, color=th["grid"], lw=0.7))

    # Footer
    fig.add_artist(plt.Line2D([0.035, 0.965], [Y(height - 0.42)] * 2, color=th["rule"], lw=0.8))
    tz_name = to_display(trades[0][0].times["entry"], settings).tzname() if trades else ""
    fig.text(0.035, Y(height - 0.22), (f"Times in {tz_name}.  " if tz_name else "") + brand["disclaimer"], fontsize=6.8, color=th["faint"], va="center")
    fig.text(0.965, Y(height - 0.22), f"{brand['model_name']} {brand.get('model_version', '')}".strip(),
             fontsize=6.8, color=th["faint"], va="center", ha="right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor=th["bg"])
    plt.close(fig)
    return out_path
