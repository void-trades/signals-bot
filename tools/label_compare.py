"""Label the script's pools from tools/compare_month.py, session by session, in PowerShell.

  python tools\\label_compare.py --from 2025-11-03 --to 2025-11-28

For each session it opens one window with the script's picture (left: every pool, numbered) and
Claude's picks (right). Moving the mouse over a chart shows the time and price under the cursor in
the window's bottom corner. Here it lists the pools and asks about each one:
  c = correct (a pool you'd draw)   w = wrong (you wouldn't)   s = skip for now   q = save and stop
A wrong pool asks for a short note (Enter to leave it). Then the pools the script missed:
  m = click one on the picture: the swing's start, then its end (the tool records the candles)
  or type a description, or Enter when there are none left
Every answer is saved to pools.csv / sessions.csv straight away (missed swings also to
missed.json with exact times), so you can stop any time and Claude can read them while you work.
  --redo                         go through sessions already labelled as well
  --session 2025-11-05_london    only that session
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read(path: Path) -> tuple[list[dict], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r), list(r.fieldnames or [])


def write(path: Path, rows: list[dict], cols: list[str]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


class Chart:
    """Image pixels <-> (bar, time, price) for one saved picture (its .json from compare_month)."""

    def __init__(self, png: Path):
        self.m = json.loads(png.with_suffix(".json").read_text(encoding="utf-8"))

    def at(self, x: float, y: float):
        x0, y0, x1, y1 = self.m["ax_px"]
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            return None
        xl, yl = self.m["xlim"], self.m["ylim"]
        bx = xl[0] + (x - x0) / (x1 - x0) * (xl[1] - xl[0])
        price = yl[1] - (y - y0) / (y1 - y0) * (yl[1] - yl[0])
        i = int(round(bx))
        if not 0 <= i < len(self.m["times"]):
            return None
        return i, self.m["times"][i], self.m["iso"][i], price


class Viewer:
    """One window with the two pictures, opened and closed by the script."""

    def __init__(self):
        self.ok = True
        try:
            import matplotlib
            for backend in ("TkAgg", "QtAgg"):
                try:
                    matplotlib.use(backend, force=True)
                    break
                except Exception:
                    continue
            import matplotlib.pyplot as plt
            self.plt = plt
            plt.ion()
        except Exception:
            self.ok = False
        self.fig = self.left_ax = self.left = None
        self.clicks: list = []

    def show(self, title: str, left: Path, right: Path | None) -> None:
        self.left = None
        try:
            self.left = Chart(left)
        except Exception:
            pass
        if not self.ok:
            print(f"   pictures: {left}" + (f"  |  {right}" if right else ""))
            return
        plt = self.plt
        try:
            self.fig = plt.figure(title, figsize=(17, 10))
            pics = [(left, "Script: every pool")] + ([(right, "Claude's picks")] if right and right.exists() else [])
            for k, (img, name) in enumerate(pics):
                ax = self.fig.add_subplot(1, len(pics), k + 1)
                ax.imshow(plt.imread(str(img)))
                ax.set_title(name)
                ax.set_xticks([])
                ax.set_yticks([])
                try:
                    ch = Chart(img)
                    ax.format_coord = (lambda c: lambda x, y: (
                        f"{c.at(x, y)[1]}   {c.at(x, y)[3]:,.2f}" if c.at(x, y) else ""))(ch)
                except Exception:
                    pass
                if k == 0:
                    self.left_ax = ax
            self.fig.tight_layout()
            self.clicks = []
            self.fig.canvas.mpl_connect("button_press_event", self._on_click)
            try:
                self.fig.canvas.manager.window.state("zoomed")      # Tk on Windows: full screen
            except Exception:
                pass
            plt.show(block=False)
            plt.pause(0.3)
        except Exception as e:
            self.ok = False
            print(f"   (couldn't open a window: {type(e).__name__}) pictures: {left}  |  {right}")

    def _on_click(self, ev):
        if ev.inaxes is self.left_ax and ev.button == 1 and ev.xdata is not None:
            self.clicks.append((ev.xdata, ev.ydata))

    def alive(self) -> bool:
        return bool(self.ok and self.fig is not None and self.plt.fignum_exists(self.fig.number))

    def pump(self, seconds: float = 0.05) -> None:
        """Let the window redraw and handle the mouse for a moment."""
        try:
            self.fig.canvas.flush_events()
            self.fig.canvas.start_event_loop(seconds)
        except Exception:
            import time
            time.sleep(seconds)

    def click_swing(self):
        """Two clicks on the left picture -> ((time, iso, price), (time, iso, price)) or None.
        Esc in PowerShell (Windows) cancels."""
        if not (self.alive() and self.left is not None):
            print("        (clicking needs the picture window; type a description instead)")
            return None
        try:
            import msvcrt
        except ImportError:
            msvcrt = None
        self.clicks = []
        pts = []
        print("        click the swing's start on the left chart (Esc here to cancel)")
        while len(pts) < 2:
            if msvcrt is not None:
                while msvcrt.kbhit():
                    if msvcrt.getwch() == "\x1b":
                        print("        cancelled")
                        return None
            if not self.alive():
                return None
            self.pump()
            while self.clicks and len(pts) < 2:
                x, y = self.clicks.pop(0)
                hit = self.left.at(x, y)
                if hit is None:
                    print("        that wasn't on the chart itself: click again")
                    continue
                pts.append(hit[1:])
                print(f"        {'start' if len(pts) == 1 else 'end'}: {hit[1]}  {hit[3]:,.2f}"
                      + ("   now click its end" if len(pts) == 1 else ""))
        return pts[0], pts[1]

    def close(self) -> None:
        if self.ok and self.fig is not None:
            self.plt.close(self.fig)
            self.plt.pause(0.05)
        self.fig = None


VIEW = None                                   # the open picture window, kept responsive while typing


def gui_input(prompt: str) -> str:
    """input(), but the picture window keeps working (cursor readout, clicks) while you type.
    Windows: reads the keyboard a key at a time between window updates."""
    if VIEW is None or not VIEW.alive():
        return input(prompt)
    try:
        import msvcrt
    except ImportError:
        return input(prompt)
    print(prompt, end="", flush=True)
    buf = ""
    while True:
        while msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\r", "\n"):
                print()
                return buf
            if ch == "\b":
                if buf:
                    buf = buf[:-1]
                    print("\b \b", end="", flush=True)
            elif ch == "\x03":
                raise KeyboardInterrupt
            elif ch in ("\x00", "\xe0"):
                msvcrt.getwch()                       # arrow keys etc.: ignore
            else:
                buf += ch
                print(ch, end="", flush=True)
        VIEW.pump()


def ask(prompt: str, allowed: str) -> str:
    while True:
        a = gui_input(prompt).strip().lower()
        if a and a[0] in allowed:
            return a[0]
        print(f"   type one of: {' / '.join(allowed)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--to", dest="end", required=True)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--session", help="e.g. 2025-11-05_london")
    args = ap.parse_args()
    folder = ROOT / "output" / "compare" / f"{args.start}_{args.end}"
    if not (folder / "pools.csv").exists():
        print(f"No comparison in {folder}: run tools\\compare_month.py --from {args.start} --to {args.end} first")
        return 1
    pools, pcols = read(folder / "pools.csv")
    sessions, scols = read(folder / "sessions.csv")
    if "labelled" not in scols:
        scols.append("labelled")
    mpath = folder / "missed.json"
    missed = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else []

    def save():
        write(folder / "pools.csv", pools, pcols)
        write(folder / "sessions.csv", sessions, scols)
        mpath.write_text(json.dumps(missed, indent=1), encoding="utf-8")

    global VIEW
    view = Viewer()
    VIEW = view
    todo = [s for s in sessions if args.redo or s.get("labelled") != "yes"]
    if args.session:
        todo = [s for s in todo if Path(s["script_image"]).name.startswith(args.session)]
    done_before = sum(1 for s in sessions if s.get("labelled") == "yes")
    print(f"{len(sessions)} sessions, {done_before} labelled already, {len(todo)} to go. "
          "c = correct, w = wrong, s = skip, q = save and stop\n")
    for k, s in enumerate(todo, 1):
        rows = [p for p in pools if p["date"] == s["date"] and p["session"] == s["session"]]
        right = folder / s["claude_image"] if s.get("claude_image") else None
        print(f"=== {k}/{len(todo)}  {s['date']}  {s['session']}: {len(rows)} pools, script {float(s['script_pts']):+.0f} pts, "
              f"Claude {float(s['claude_pts'] or 0):+.0f} pts")
        view.show(f"{s['date']} {s['session']}", folder / s["script_image"], right)
        stop = False
        for p in rows:
            picked = "  [Claude picked]" if p.get("claude_picked") else ""
            res = f", {float(p['result_pts']):+.0f} pts" if p.get("result_pts") else ""
            was = f"  (was: {p['verdict']})" if p.get("verdict") else ""
            print(f"  {p['pool']:>4}  {p['side']:<5} {p['type']:<10} drawn {p['drawn']:<9} swing {p['swing']}\n"
                  f"        touched: {p['touches']}{res}{picked}{was}")
            a = ask("        correct / wrong / skip / quit? [c/w/s/q] ", "cwsq")
            if a == "q":
                stop = True
                break
            if a == "c":
                p["verdict"] = "correct"
            elif a == "w":
                p["verdict"] = "wrong"
                note = gui_input("        why (optional, Enter to skip): ").strip()
                if note:
                    p["notes"] = note
            save()                                    # every answer is on disk straight away
        if not stop:
            print("  Pools the script missed: m = click one (start, then end, on the left picture), "
                  "or type a description, Enter when done")
            descs = [x for x in (s.get("missed") or "").split(" | ") if x]
            while True:
                a = gui_input("  missed: ").strip()
                if not a:
                    break
                if a.lower() == "m":
                    sw = view.click_swing()
                    if sw is None:
                        continue
                    (t0, iso0, p0), (t1, iso1, p1) = sw
                    kind = ask("        protection or swing? [p/s] ", "ps")
                    note = gui_input("        note (optional): ").strip()
                    kind = "protection" if kind == "p" else "swing"
                    text = f"{kind} {t0} {p0:,.2f} -> {t1} {p1:,.2f}" + (f" ({note})" if note else "")
                    missed.append({"date": s["date"], "session": s["session"], "kind": kind, "start": iso0,
                                   "start_price": round(p0, 2), "end": iso1, "end_price": round(p1, 2), "note": note})
                else:
                    text = a
                descs.append(text)
                s["missed"] = " | ".join(descs)
                save()
                print(f"        saved: {text}")
            note = gui_input("  anything else about this session (Enter to skip): ").strip()
            if note:
                s["notes"] = note
            if all(p.get("verdict") for p in rows):
                s["labelled"] = "yes"
        save()
        view.close()
        if stop:
            print("Saved. Run the same command to carry on.")
            return 0
        print()
    left = sum(1 for s in sessions if s.get("labelled") != "yes")
    print(f"Saved. {left} session(s) still have skipped pools." if left else
          f"All {len(sessions)} sessions labelled. Tell Claude: the labels are in {folder}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
