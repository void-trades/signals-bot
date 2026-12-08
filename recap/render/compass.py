"""The angle tool ("compass") used to draw pools, drawn to match Thomas's Quant X Compass: a dark
ring with gold edges, "QUANT X" and "COMPASS" in gold round the top (Oxanium Bold), eight square
gold-edged buttons round the bottom, a gold angle pill on top (Oxanium Regular), a fixed blue
arrow pointing right and a red arrow to the swing's other end.

draw_compass(ax, tip, radius_px, angle, red_tip) places the tool so the BLUE ARROW'S TIP sits on
`tip` (the swing's start, e.g. the low): the ring's centre is a fixed distance to its left.
All sizes are multiples of the outer radius R, measured from the screenshot (R = 58 px there).
"""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
from matplotlib.transforms import Affine2D

from .theme import compass_font

R_INNER = 0.67            # inner edge of the ring
BLUE_LEN = 1.71           # centre to blue tip
BLUE = "#0404c4"
RED_SHAFT = "#d00000"
RED_HEAD = "#8a0000"
GOLD = "#e3b843"            # pill, ring edges, lettering (Quant X Compass)
GOLD_EDGE = "#c9a646"
PILL = GOLD
BTN_EDGE = GOLD_EDGE
BTN_FACE = (0.16, 0.16, 0.17, 0.95)
BTN_ICON = "#a9a9ad"
# Button centres (degrees anticlockwise from 3 o'clock), measured from the screenshot:
# close at 9 o'clock, round the bottom to just below 3 o'clock. The 4th is the active (green) one.
BUTTONS = [(180.0, "close"), (204.5, "line"), (227.0, "stack"), (250.0, "angle"),
           (270.0, "gear"), (297.0, "square"), (324.0, "circle"), (349.0, "lines")]
# Ring brightness (0-255) across the band, inner edge -> outer edge, from the screenshot.
_PROFILE_R = [0.66, 0.68, 0.72, 0.79, 0.86, 0.90, 0.93, 0.965, 1.0]
_PROFILE_V = [14, 40, 46, 52, 44, 36, 28, 20, 12]   # near-black band


def compass_centre_px(ax, tip, radius_px):
    """Display-pixel centre of the ring when the blue arrow's tip is on data point `tip`."""
    tx, ty = ax.transData.transform(tip)
    return tx - BLUE_LEN * radius_px, ty


def compass_bbox_data(ax, tip, radius_px):
    """(x0, x1, y0, y1) in data units covered by the tool's ring, pill and blue arrow."""
    cx, cy = compass_centre_px(ax, tip, radius_px)
    inv = ax.transData.inverted()
    (a0, b0), (a1, b1) = inv.transform([(cx - radius_px * 1.04, cy - radius_px * 1.04),
                                        (cx + radius_px * BLUE_LEN, cy + radius_px * 1.04)])
    return a0, a1, b0, b1


def draw_compass(ax, tip, radius_px: float, angle: float, red_tip=None, zorder: float = 15):
    """Draw the tool. Call after the axes limits are final (positions are fixed in pixels)."""
    cx, cy = compass_centre_px(ax, tip, radius_px)
    tr = Affine2D().scale(radius_px).translate(cx, cy)
    dpi = ax.figure.dpi
    px = lambda v: v * 72.0 / dpi                          # noqa: E731  pixels -> points
    arts = []

    def add(p, z):
        p.set_transform(tr)
        p.set_zorder(zorder + z)
        p.set_clip_on(False)
        ax.add_artist(p)
        arts.append(p)
        return p

    # Darkened disc inside the ring, then the black crosshair
    add(Circle((0, 0), R_INNER, facecolor=(0, 0, 0, 0.4), edgecolor="none"), 0.0)
    for seg in (((-R_INNER, 0), (R_INNER, 0)), ((0, -R_INNER), (0, R_INNER))):
        add(Polygon(seg, closed=False, fill=False, edgecolor="#000000", linewidth=px(2)), 0.05)

    def arrow(theta_deg, length, shaft_col, head_col, head_len, head_w, shaft_px, alpha=1.0):
        th = np.radians(theta_deg)
        c, s = np.cos(th), np.sin(th)
        rot = lambda pts: [(x * c - y * s, x * s + y * c) for x, y in pts]   # noqa: E731
        add(Polygon(rot([(length - head_len, -head_w / 2), (length, 0), (length - head_len, head_w / 2)]),
                    closed=True, facecolor=head_col, edgecolor="none", alpha=alpha), 0.1)
        add(Polygon(rot([(0, 0), (length, 0)]), closed=False, fill=False, edgecolor=shaft_col,
                    linewidth=px(shaft_px), alpha=alpha), 0.11)

    arrow(0, BLUE_LEN, BLUE, BLUE, 0.43, 0.21, 2.2, alpha=0.95)          # fixed: 0 degrees, fixed length
    if red_tip is not None:
        rx, ry = ax.transData.transform(red_tip)
        dx, dy = (rx - cx) / radius_px, (ry - cy) / radius_px
        arrow(np.degrees(np.arctan2(dy, dx)), float(np.hypot(dx, dy)), RED_SHAFT, RED_HEAD, 0.6, 0.34, 1.0)
    else:
        arrow(angle, 1.7, RED_SHAFT, RED_HEAD, 0.6, 0.34, 1.0)

    # Shaded ring (translucent, so the arrows show faintly through it)
    N = int(max(64, radius_px * 4))
    yy, xx = np.mgrid[1:-1:N * 1j, -1:1:N * 1j]
    r = np.hypot(xx, yy)
    v = np.interp(r, _PROFILE_R, _PROFILE_V) / 255.0
    v = v * (1 + 0.06 * np.clip(-xx - yy, -1, 1))           # a touch lighter towards the top left
    img = np.zeros((N, N, 4))
    img[..., 0] = img[..., 1] = img[..., 2] = np.clip(v, 0, 1)
    img[..., 3] = np.where((r >= _PROFILE_R[0]) & (r <= 1.0), 0.97, 0.0)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    im = ax.imshow(img, extent=(-1, 1, -1, 1), interpolation="bilinear", zorder=zorder + 0.2, aspect="auto")
    ax.set_xlim(xl)
    ax.set_ylim(yl)
    im.set_transform(tr)                                     # placed in pixels, like the rest
    im.set_clip_on(False)
    arts.append(im)
    for rr in (R_INNER, 1.0):                                 # thin gold edges, inside and out
        add(Circle((0, 0), rr, facecolor="none", edgecolor=GOLD_EDGE, linewidth=px(1.2)), 0.21)
    # "QUANT X" up the top left, "COMPASS" down the top right, letters standing on the ring
    font = compass_font()
    _arc_text(ax, tr, "QUANT X", 166.0, 126.0, 0.835, px(radius_px * 0.165), font, zorder + 0.45, arts)
    _arc_text(ax, tr, "COMPASS", 57.0, 9.0, 0.835, px(radius_px * 0.165), font, zorder + 0.45, arts)

    # Buttons
    S = 0.24
    for deg, kind in BUTTONS:
        th = np.radians(deg)
        bx, by = 0.84 * np.cos(th), 0.84 * np.sin(th)
        face = BTN_FACE
        add(FancyBboxPatch((bx - S / 2, by - S / 2), S, S, boxstyle="round,pad=0,rounding_size=0.035",
                           facecolor=face, edgecolor=BTN_EDGE, linewidth=px(1.3)), 0.3)
        _icon(add, kind, bx, by, S, px)

    # Angle pill on top of the ring
    txt = f"{angle:.1f}".rstrip("0").rstrip(".")
    pw, ph, py = 0.66 * max(1.0, (len(txt) + 0.6) / 4.6), 0.29, 0.845
    add(FancyBboxPatch((-pw / 2, py - ph / 2), pw, ph, boxstyle=f"round,pad=0,rounding_size={ph / 2}",
                       facecolor=PILL, edgecolor="#0a0a0a", linewidth=px(1.2)), 0.4)
    t = ax.text(0, py, txt, transform=tr, ha="center", va="center", fontsize=px(radius_px * 0.245),
                color="#0a0a0a", fontfamily=compass_font(), fontweight="regular", zorder=zorder + 0.5,
                clip_on=False)
    arts.append(t)
    return arts


def _arc_text(ax, tr, text, a0, a1, r, size, font, z, arts):
    """Letters spread evenly from angle a0 to a1 (degrees, clockwise when a0 > a1) at radius r,
    each turned to stand on the ring (its top pointing outwards), in gold Oxanium Bold."""
    # Space letters by their rough widths (Oxanium Bold), so wide ones (M) don't crowd their neighbours
    w = [{"M": 1.3, "W": 1.3, "I": 0.45, " ": 0.7}.get(ch, 1.0) for ch in text]
    centres = np.cumsum(w) - np.array(w) / 2
    span = centres[-1] - centres[0] if len(text) > 1 else 1.0
    for k, ch in enumerate(text):
        if ch == " ":
            continue
        th = a0 + (a1 - a0) * ((centres[k] - centres[0]) / span if len(text) > 1 else 0.5)
        x, y = r * np.cos(np.radians(th)), r * np.sin(np.radians(th))
        arts.append(ax.text(x, y, ch, transform=tr, ha="center", va="center", rotation=th - 90,
                            rotation_mode="anchor", fontsize=size, color=GOLD, fontfamily=font,
                            fontweight="bold", zorder=z, clip_on=False))


def _icon(add, kind, bx, by, s, px):
    """Small vector versions of the button icons."""
    h = s * 0.28
    lw = px(1.4)

    def line(pts, col=BTN_ICON, w=lw):
        add(Polygon([(bx + x * h, by + y * h) for x, y in pts], closed=False, fill=False,
                    edgecolor=col, linewidth=w, capstyle="round", joinstyle="round"), 0.35)

    if kind == "close":
        line([(-1, -1), (1, 1)], "#ff2a2a", px(2))
        line([(-1, 1), (1, -1)], "#ff2a2a", px(2))
    elif kind == "line":
        line([(-1, -1), (1, 1)])
    elif kind == "stack":
        for y in (-0.8, 0, 0.8):
            line([(-1, y), (1, y)])
    elif kind == "angle":
        line([(-1, -0.9), (1, -0.9)])
        line([(-1, -0.9), (0.6, 0.9)])
    elif kind == "gear":
        add(Circle((bx, by), h * 0.9, facecolor="none", edgecolor=BTN_ICON, linewidth=lw), 0.35)
        add(Circle((bx, by), h * 0.35, facecolor="none", edgecolor=BTN_ICON, linewidth=lw), 0.35)
    elif kind == "square":
        add(Polygon([(bx - 0.9 * h, by - 0.9 * h), (bx + 0.9 * h, by - 0.9 * h), (bx + 0.9 * h, by + 0.9 * h),
                     (bx - 0.9 * h, by + 0.9 * h)], closed=True, facecolor="none", edgecolor=BTN_ICON,
                    linewidth=lw), 0.35)
    elif kind == "circle":
        add(Circle((bx, by), h * 0.95, facecolor="none", edgecolor=BTN_ICON, linewidth=lw), 0.35)
    elif kind == "lines":
        for y in (-0.7, -0.23, 0.23, 0.7):
            line([(-1, y), (1, y)])
