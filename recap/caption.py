"""Draft a short caption for a session recap image (Claude can rewrite it before posting).

Example (one and done): "Big move from the Asia pool in London, don't get chopped up in anything
else before New York."
"""
from __future__ import annotations

import re

import pandas as pd

SHORT = {"Business + New York": "New York", "Business": "New York"}


def _short(name: str) -> str:
    return SHORT.get(name, name)


def pool_session(pool, df, sessions, day_start=None) -> str | None:
    """Name of the session the pool's swing started in (None if outside every session)."""
    ts = df.index[pool.origin_idx]
    for name, a, b in sessions:
        if pd.Timestamp(a) <= ts < pd.Timestamp(b):
            early = day_start is not None and ts < pd.Timestamp(day_start)
            return ("yesterday's " if early else "") + _short(name)
    return None


def setup_text(t, df, sessions, day_start=None) -> str:
    """Plain words for where a trade came from, e.g. "protection of the Business low",
    "offer pool off the whole London leg", "bid pool off an Asia swing low". Facts only."""
    q = t.pool
    buy = t.side == "buy"
    end = "low" if buy else "high"
    sess = pool_session(q, df, sessions, day_start)
    where = f"{sess} " if sess else ""
    # Is the swing's start the session's own low/high (so far)? Then it's "the London low".
    is_extreme = False
    if sess:
        ts = df.index[q.origin_idx]
        for name, a, b in sessions:
            if pd.Timestamp(a) <= ts < pd.Timestamp(b):
                seg = df[(df.index >= pd.Timestamp(a)) & (df.index <= df.index[t.tap_idx])]
                ext = seg["low"].min() if buy else seg["high"].max()
                is_extreme = abs(float(ext) - float(q.origin)) < 0.01
                break
    if q.label == "protection":
        base = f"protection of the {where}{end}" if is_extreme else f"protection of a {where}swing {end}"
    else:
        kind = "bid pool" if buy else "offer pool"
        if q.label == "major":
            base = f"{kind} off the whole {where}leg".replace("  ", " ")
        else:
            base = f"{kind} off the {where}{end}" if is_extreme else f"{kind} off a {where}swing {end}"
    base = re.sub(r"\ba (?=[AEIOU])", "an ", base)          # "an Asia swing high"
    if getattr(t, "kind", "tap") == "ou":
        # v1.5: the pool broke and price closed back on its side within 12 bars
        return (f"under and over on the {base} (it broke below, then closed back above)" if buy else
                f"over and under on the {base} (it broke above, then closed back below)")
    return base


def _usd(points: float) -> str:
    v = points * 20
    return f"{'+' if v >= 0 else '-'}${abs(v):,.0f}"


def draft_caption(rec, items, next_name: str | None, df, sessions, day_start=None, settings=None) -> str:
    """A short, human-sounding take on the session (written by this script, not by Claude).

    Points only, except the best move which also gets its $ for 1 NQ. It describes the general
    flow rather than every pool, leaves out the worst trade, and leans into the big moves. Wording
    is picked at random but seeded on the session, so re-rendering a day gives the same text.
    Every number comes from the session's own trades."""
    import random

    sess = _short(rec.name)
    nxt = _short(next_name) if next_name else None
    rnd = random.Random(f"{rec.start}-{rec.name}")
    pick = rnd.choice
    if settings is not None:
        from .config import to_display
        hhmm = lambda t: f"{to_display(df.index[t.tap_idx], settings):%H:%M}"   # noqa: E731
    else:
        hhmm = lambda t: f"{df.index[t.tap_idx]:%H:%M}"                         # noqa: E731
    trades = sorted(rec.trades, key=lambda t: t.tap_idx)
    net = round(sum(t.points for t in trades), 2)
    winners = [t for t in trades if t.lanes >= 1]
    held = [t for t, k in items if k == "held"]
    rev = [t for t, k in rec.shown if k == "reversal"]
    # v1.3: hyped, with emoji through it (Thomas, 24 Nov), same detail as before.
    UP, DOWN = ["📈", "🚀", "🐂", "🟢"], ["📉", "🩸", "🐻", "🪂"]
    HYPE, CALM = ["🔥", "💥", "💰", "🤑", "💸", "⚡", "🎯", "💯", "🙌", "🍾"], ["😮‍💨", "🫠", "🧘", "🤏", "😤"]

    def thin(text: str, keep: int = 2) -> str:
        """Just a couple of emoji per caption (Thomas, 24 Nov): keep `keep` of them, chosen at
        random (seeded), and drop the rest with the space before them."""
        import re as _re
        allowed = set(UP + DOWN + HYPE + CALM + ["🫡", "✅", "🏁", "👀", "🏓", "🔄", "⚖️"])
        pat = "|".join(_re.escape(e) for e in sorted(allowed, key=len, reverse=True))
        found = [m for m in _re.finditer(pat, text)]
        if len(found) <= keep:
            return text
        kept = set(rnd.sample(range(len(found)), keep))
        out, last = [], 0
        for k, m in enumerate(found):
            if k in kept:
                continue
            a = m.start()
            while a > last and text[a - 1] == " ":
                a -= 1
            # The emoji was doing the job of a comma between two phrases: put the comma back
            nxt = text[m.end():m.end() + 2]
            between = a > 0 and text[a - 1].isalnum() and len(nxt) == 2 and nxt[0] == " " and (nxt[1].isalnum() or nxt[1] in "+-$")
            joined = any(text[m.end():].startswith(e) for e in allowed)      # next to another emoji
            out.append(text[last:a] + ("," if between and not joined else ""))
            last = m.end()
        out.append(text[last:])
        return _re.sub(r" +([.,)])", r"\1", "".join(out)).replace("  ", " ").strip()

    def em(*pools):
        return pick([e for pool in pools for e in pool])

    def dir_em(t):
        return em(UP if t.side == "buy" else DOWN)

    if not winners and net >= 0:
        return pick([f"nothing doing in {sess} today {em(CALM)} {net:+.0f} pts. sat on hands mostly",
                     f"{sess} was dead {em(CALM)} {net:+.0f} pts and not much worth talking about"])

    def src_of(t):
        src = pool_session(t.pool, df, sessions, day_start)
        kind = "bid" if t.side == "buy" else "offer"
        if src and src.startswith("yesterday's"):
            return f"{src} {kind} pool"
        return f"the {src} {kind} pool" if src and src != sess else f"the {kind} pool"

    def vol_line(t):
        """A Dealer Exposure call-out when a big bubble sat right at the pool on the trade's side."""
        from .render.dealer import volume_at
        v = volume_at(df, t)
        if not v or v["tier"] < 3 or not v["with_the_trade"]:
            return None
        who = v["side"]
        big = "huge diamond" if v["tier"] == 5 else f"{v['bubble']} {'buy' if who == 'buyers' else 'sell'} bubble"
        return pick([f"and look at that VOLUME {em(HYPE)} {who} stepped in right at the pool, clearly the market makers' side",
                     f"that {big} at the pool says it all, {v['x_avg_volume']}x average volume with the {who}",
                     f"VOLUME confirmed it too, {who} loaded up right off the pool ({v['x_avg_volume']}x avg)"])

    def best_line(t):
        verb = ("RAN THE FULL SESSION RANGE" if getattr(t, "range_hit", False) else
                pick(["absolutely ripped", "SENT IT", "went to the moon" if t.side == "buy" else "fell off a cliff"])
                if t.lanes >= 4 else pick(["flew", "sent it"]) if t.lanes >= 2 else "did the job")
        way = "long" if t.side == "buy" else "short"
        lanes = f"{t.lanes} lane{'s' if t.lanes > 1 else ''}"
        if getattr(t, "kind", "tap") == "ou":
            ou = "under and over" if t.side == "buy" else "over and under"
            return pick([
                f"move of the session {em(HYPE)} the {hhmm(t)} {ou} {way} on {src_of(t)}, broke it, closed back "
                f"{'above' if t.side == 'buy' else 'below'} and {verb.lower() if verb.isupper() else verb} {dir_em(t)} "
                f"{lanes} for {t.points:+.0f} PTS ({_usd(t.points)} on 1 NQ)",
                f"{ou.upper()} {em(HYPE)} {src_of(t)} got run, then reclaimed at {hhmm(t)} and the {way} {verb} "
                f"{dir_em(t)} {lanes}, {t.points:+.0f} pts ({_usd(t.points)} on 1 NQ)",
            ])
        return pick([
            f"move of the session {em(HYPE)} the {hhmm(t)} {way} off {src_of(t)} {verb} {dir_em(t)} {lanes} for "
            f"{t.points:+.0f} PTS ({_usd(t.points)} on 1 NQ {em(HYPE)})",
            f"the {hhmm(t)} {way} from {src_of(t)} {verb} {dir_em(t)} {lanes}, {t.points:+.0f} pts, "
            f"{_usd(t.points)} on a single contract {em(HYPE) if t.lanes >= 2 else em(['✅', '🫡'])}",
            f"{t.points:+.0f} PTS {em(HYPE)}{dir_em(t)} the {hhmm(t)} {way} off {src_of(t)} {verb}, {lanes} "
            f"({_usd(t.points)} on 1 NQ)",
        ])

    # A red session: no hype. Unlucky / rough, and what could have been done differently, from the
    # session's own trades (Thomas, 25 Nov).
    if net < 0:
        way = lambda t: "long" if t.side == "buy" else "short"            # noqa: E731
        losers = [t for t in trades if t.points < 0]
        first_win = next((t for t in trades if t.points >= 15), None)   # a real winner, not a scratch
        last_win = next((t for t in reversed(trades) if t.points >= 15), None)
        before = [t for t in losers if first_win is not None and t.tap_idx < first_win.tap_idx]
        after = [t for t in losers if last_win is not None and t.tap_idx > last_win.tap_idx]
        lose_sides = {t.side for t in losers}
        win_sides = {t.side for t in trades if t.points >= 15}
        opener = (pick([f"rough {sess} {em(['😮‍💨', '🫠'])} {net:+.0f} pts", f"tough one in {sess}, {net:+.0f} pts {em(['😮‍💨', '🫠'])}",
                        f"{sess} didnt go our way today, {net:+.0f} pts {em(['😮‍💨', '🫠'])}"]) if net <= -50 else
                  pick([f"unlucky {sess} session, {net:+.0f} pts {em(['😮‍💨', '🫠'])}", f"{sess} just slipped red, {net:+.0f} pts {em(['😮‍💨', '🫠'])}",
                        f"bit unlucky in {sess} today {em(['😮‍💨', '🫠'])} {net:+.0f} pts"]))
        n = len(losers)
        if before and first_win is not None:
            saved = net - sum(t.points for t in before)
            result = "would've had it green" if saved > 0 else f"would've saved {-sum(t.points for t in before):.0f} pts"
            lesson = pick([f"holding off on {'that first entry' if len(before) == 1 else f'the first {len(before)} entries'} "
                           f"and waiting for the {hhmm(first_win)} {way(first_win)} {result}",
                           f"patience was the play: {len(before)} early entr{'y' if len(before) == 1 else 'ies'} got chopped "
                           f"before the {hhmm(first_win)} {way(first_win)} actually worked"])
        elif after and last_win is not None:
            lesson = pick([f"should've called it after the {hhmm(last_win)} {way(last_win)}, "
                           f"{'the entry' if len(after) == 1 else f'the {len(after)} entries'} after it gave it back",
                           f"the {hhmm(last_win)} {way(last_win)} was the trade, everything after it was forcing it"])
        elif len(lose_sides) == 1 and win_sides and lose_sides != win_sides:
            side = "longs" if "buy" in lose_sides else "shorts"
            lesson = pick([f"the {side} kept getting run, waiting for the market to show its hand first would've saved it",
                           f"kept leaning into {side} when the flow was the other way, better to wait for confirmation"])
        elif not win_sides:
            side = "longs" if lose_sides == {"buy"} else "shorts" if lose_sides == {"sell"} else None
            if n > 1:
                lesson = pick([f"none of the {side or 'entries'} got going, after the first one failed sitting out would've been the call",
                               f"{n} entries and nothing held, a day to take one loss and step away"])
            else:                                        # the review shows one trade: talk about that one
                t0 = losers[0]
                lesson = pick([f"the {hhmm(t0)} {way(t0)} was the setup, it just didnt hold. one loss and step away",
                               f"took the {hhmm(t0)} {way(t0)}, it didnt hold, nothing more to it",
                               f"the {hhmm(t0)} {way(t0)} looked right but got run, that's trading"])
        else:
            lesson = pick(["lot of chop around the pools, sitting on hands and waiting for cleaner setups would've been better",
                           f"{n} entr{'y' if n == 1 else 'ies'} that didnt hold, being pickier with the setups is the fix"])
        tail = []
        if first_win is not None:
            in_img = {id(t) for t, _ in items}
            best = max([t for t in trades if t.points >= 15 and id(t) in in_img] or
                       [t for t in trades if t.points >= 15], key=lambda t: t.points)
            tail.append(pick([f"the {hhmm(best)} {way(best)} still did its job, {best.points:+.0f} pts",
                              f"one bright spot, the {hhmm(best)} {way(best)} for {best.points:+.0f} pts"]))
        parts = [opener, lesson] + tail
        if nxt:
            parts.append(pick([f"reset for {nxt}", f"{nxt} is a new session", f"onto {nxt}, fresh start"]))
        text = thin(". ".join(parts), keep=1)
        return text[0].upper() + text[1:]

    # One trade carried the session: one and done (the chart shows one trade, and that trade made
    # at least 40% of what the session's winners made, so it isn't one of many)
    won = sum(t.points for t in winners if t.points > 0)
    if (len(held) == 1 and not [t for t, k in items if k == "reversal"]
            and (len(winners) == 1 or held[0].points >= 0.4 * won)):
        t = held[0]
        out = f"Big move from {src_of(t)} in {sess} {dir_em(t)} don't get chopped up in anything else " \
              f"{'before ' + nxt if nxt else 'into the close'}"
        tail = pick([f"{t.lanes} lane{'s' if t.lanes > 1 else ''}, {t.points:+.0f} PTS ({_usd(t.points)} on 1 NQ) "
                     f"and that was basically the session {em(HYPE)}",
                     f"{hhmm(t)} {'long' if t.side == 'buy' else 'short'} went {t.points:+.0f} pts "
                     f"({_usd(t.points)} on 1 NQ) {em(HYPE)} one and done {em(['🫡', '✅', '🏁'])}"])
        vl = vol_line(t)
        return thin(f"{out}. {tail}" + (f". {vl}" if vl else ""))

    in_image = {id(t) for t, _ in items}           # the trade named must be one the image shows
    best = max([t for t in winners if id(t) in in_image] or winners, key=lambda t: t.points)
    # Opening: how the session felt overall
    if net >= 250:
        opener = pick([f"{sess.upper()} WENT ABSOLUTELY MENTAL {em(HYPE)}{em(HYPE)} {net:+.0f} pts",
                       f"what {'an' if sess[:1] in 'AEIOU' else 'a'} {sess} session {em(HYPE)} {net:+.0f} PTS", f"{sess} was a MONSTER {em(HYPE)} {net:+.0f} pts",
                       f"{net:+.0f} PTS in {sess} {em(HYPE)}{em(HYPE)} what a session"])
    elif net >= 80:
        opener = pick([f"solid {sess} session {em(HYPE)} {net:+.0f} pts", f"{sess} PAID today {em(HYPE)} {net:+.0f} pts",
                       f"really nice {sess} session {net:+.0f} pts {em(HYPE)}", f"{net:+.0f} pts in {sess} {em(HYPE)} lovely stuff"])
    elif net > 0:
        opener = pick([f"{sess} was a bit of a grind {em(CALM)} but finished {net:+.0f} pts",
                       f"scrappy {sess} today {em(CALM)} still {net:+.0f} pts", f"green is green {em(CALM)} {sess} {net:+.0f} pts"])
    else:
        opener = pick([f"{sess} was messy {em(CALM)} {net:+.0f} pts", f"tough {sess} session, lot of chop {em(CALM)} {net:+.0f} pts"])

    # Character: who was in control, how choppy it was
    bids = sum(t.points for t in winners if t.side == "buy")
    offers = sum(t.points for t in winners if t.side == "sell")
    misses = sum(1 for t in trades if t.points < 0)
    flips = sum(1 for a, b in zip(winners, winners[1:]) if a.side != b.side)
    if rev:
        r = rev[0]
        mood = (f"the {'offer' if r.side == 'sell' else 'bid'} side gave way around {hhmm(r)} and that flipped "
                f"the whole thing {'up ' + em(UP) if r.side == 'sell' else 'down ' + em(DOWN)}")
    elif bids > 2 * max(offers, 1):
        mood = pick([f"buyers were in control pretty much all session {em(UP)}", f"bids doing all the heavy lifting {em(UP)}",
                     f"every dip into the bid pools got bought up {em(UP)}"])
    elif offers > 2 * max(bids, 1):
        mood = pick([f"sellers ran the show {em(DOWN)}", f"offers were smacking it all session {em(DOWN)}",
                     f"every pop into the offer pools got sold {em(DOWN)}"])
    elif flips >= 3:
        mood = pick(["price was ping ponging between both sides 🏓", "both sides getting respected, back and forth 🔄"])
    else:
        mood = pick(["both sides had their moment ⚖️", "a bit of both 🔄"])
    if misses >= 3 and not rev:
        mood += pick([", plenty of chop in between", " with some nasty chop in the middle",
                      ". couldnt make its mind up for a while"])

    parts = [opener, mood, best_line(best)]
    vl = vol_line(best)
    if vl:
        parts.append(vl)
    if nxt and rnd.random() < 0.5:
        parts.append(pick([f"lets see what {nxt} brings 👀", f"onto {nxt} 🫡", f"{nxt} next, lets go {em(HYPE)}"]))
    text = thin(". ".join(parts))
    return text[0].upper() + text[1:]
