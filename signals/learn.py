"""What Thomas's labels teach: a small model (how often signals like this were taken) and Claude's lessons."""
from __future__ import annotations

import json

import numpy as np

from .judge import LESSONS, RULES, lessons_text, run_claude

FEATURES = ["long", "against_atr", "against_protects", "against_swing_atr", "against_major", "behind_atr",
            "behind_protects", "room_atr", "asia", "london", "new_york", "minutes_in", "from_open_atr"]


def features(ctx: dict) -> list[float]:
    a_ = ctx["signal"]["atr_3m"] or 1.0
    ag, bh, s = ctx.get("nearest_pool_against") or {}, ctx.get("nearest_pool_behind") or {}, ctx.get("session") or {}
    room = s.get("room_to_target_level_points")
    x = {"long": ctx["signal"]["side"] == "long",
         "against_atr": min(10.0, ag.get("distance_atr", 10.0)), "against_protects": bool(ag.get("protects")),
         "against_swing_atr": min(20.0, ag.get("swing_atr", 0.0)), "against_major": ag.get("type") == "major swing",
         "behind_atr": min(10.0, bh.get("distance_atr", 10.0)), "behind_protects": bool(bh.get("protects")),
         "room_atr": max(-5.0, min(20.0, (room / a_) if room is not None else 20.0)),
         "asia": s.get("name") == "Asia", "london": s.get("name") == "London", "new_york": s.get("name") == "New York",
         "minutes_in": min(600, s.get("minutes_in", 0)) / 60.0,
         "from_open_atr": max(-20.0, min(20.0, s.get("points_from_open", 0.0) / a_)) * (1 if ctx["signal"]["side"] == "long" else -1)}
    return [float(x[k]) for k in FEATURES]


class Learnt:
    """Logistic regression on take (1) / skip (0). Needs 30+ labels with both answers."""

    def __init__(self, labels: list[dict]):
        rows = [r for r in labels if r.get("context")]
        self.n = len(rows)
        y = np.array([1.0 if r["take"] else 0.0 for r in rows])
        self.ok = self.n >= 30 and 0 < y.sum() < self.n
        if not self.ok:
            return
        X = np.array([features(r["context"]) for r in rows])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        w, b = np.zeros(Z.shape[1]), 0.0
        for _ in range(3000):
            p = 1 / (1 + np.exp(-(Z @ w + b)))
            g = p - y
            w -= 0.1 * (Z.T @ g / self.n + 0.05 * w)
            b -= 0.1 * g.mean()
        self.w, self.b = w, b
        self.accuracy = float(((1 / (1 + np.exp(-(Z @ w + b))) >= 0.5) == (y == 1)).mean())

    def prob(self, ctx: dict) -> float | None:
        if not self.ok:
            return None
        z = (np.array(features(ctx)) - self.mu) / self.sd
        return float(1 / (1 + np.exp(-(z @ self.w + self.b))))

    def summary(self) -> str:
        if not self.ok:
            return f"not fitted yet ({self.n} labels; needs 30 with both answers)"
        top = sorted(zip(FEATURES, self.w), key=lambda t: -abs(t[1]))[:5]
        return (f"fitted on {self.n} labels, agrees with you on {100 * self.accuracy:.0f}% of them; weighs most: "
                + ", ".join(f"{k} ({'+' if v > 0 else '-'})" for k, v in top))


def update_lessons(labels: list[dict], use_claude: bool) -> str:
    if not use_claude or not labels:
        return "lessons not updated (no Claude)" if labels else ""
    ex = []
    for r in labels[-150:]:
        c = r["context"]
        ex.append({"his_answer": "take" if r["take"] else "skip", "claude_said": "take" if r["claude_take"] else "skip",
                   "his_note": r.get("note", ""), "signal": c["signal"], "session": c.get("session"),
                   "nearest_pool_against": c.get("nearest_pool_against"), "nearest_pool_behind": c.get("nearest_pool_behind")})
    prompt = (
        "You filter Clear Edge signals on XAUUSD 3-minute for RogueTrader, judging each at its candle's close only.\n\n"
        f"The rules you started from:\n{RULES}\n\nYour current lessons:\n{lessons_text()}\n\n"
        f"His answers on recent signals, with what you said and the context you had:\n{json.dumps(ex, indent=0)}\n\n"
        "Rewrite the lessons: at most 20 short bullet points, concrete (distances in ATR or points where his answers "
        "support them), most important first, in two sections: Take, Skip. Keep lessons that still hold, fix the ones "
        "his answers contradict, especially where you disagreed with him. Reply with the markdown only.")
    text, why = run_claude(prompt, None, timeout=240)
    if text and text.lstrip().startswith(("-", "#", "*")):
        LESSONS.parent.mkdir(parents=True, exist_ok=True)
        LESSONS.write_text(text.strip() + "\n", encoding="utf-8")
        return "Claude's lessons updated"
    return f"lessons not updated ({why if not text else 'reply not in the expected form'})"
