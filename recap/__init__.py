"""End-of-day recap: liquidity pool rejection model, renderer and Discord poster."""

import sys as _sys

# Captions have emoji. On Windows, output that goes to a pipe or file (the scheduled jobs, which
# run tools/session_recap.py as a subprocess) defaults to the cp1252 code page and can't print
# them, which crashed the render. Always write UTF-8, replacing anything unprintable.
for _s in (_sys.stdout, _sys.stderr):
    try:
        if _s is not None and (getattr(_s, "encoding", "") or "").lower().replace("-", "") != "utf8":
            _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
