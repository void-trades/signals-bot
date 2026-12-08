"""Score pools with a versioned rating recipe (config/pool_recipes/*.yaml).

The recipe turns the measurements known when a pool is drawn (recap/pool_learning.py,
features_at_draw) into a 0-100 confidence and a draw yes/no. See vault/Lessons.md for where
the numbers come from and tools/forward_test.py for how recipes are tested and improved.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from recap.config import ROOT

RECIPE_DIR = ROOT / "config" / "pool_recipes"
_OPS = {"ge": np.greater_equal, "gt": np.greater, "le": np.less_equal, "lt": np.less}


def load_recipes(folder: Path = RECIPE_DIR) -> list[dict]:
    """All recipes, oldest first. Exactly one should have status: champion."""
    out = []
    for p in sorted(folder.glob("r*.yaml"), key=lambda p: int(p.stem[1:]) if p.stem[1:].isdigit() else 0):
        r = yaml.safe_load(p.read_text(encoding="utf-8"))
        r["frozen"] = date.fromisoformat(str(r["frozen"]))
        r["path"] = p
        out.append(r)
    return out


def champion(recipes: list[dict]) -> dict:
    champs = [r for r in recipes if r.get("status") == "champion"]
    if len(champs) != 1:
        raise ValueError(f"expected exactly one champion recipe, found {len(champs)}")
    return champs[0]


def with_derived(features: pd.DataFrame) -> pd.DataFrame:
    d = features.copy()
    if "dist_atr" not in d:
        d["dist_atr"] = d["distance_to_pool_points"] / d["atr_3m"].where(d["atr_3m"] > 0)
    return d


def _match(d: pd.DataFrame, rule: dict) -> np.ndarray:
    col = d[rule["feature"]]
    m = np.ones(len(d), dtype=bool)
    for op, fn in _OPS.items():
        if op in rule:
            m &= fn(pd.to_numeric(col, errors="coerce").to_numpy(dtype=float), float(rule[op]))
    if "eq" in rule:
        v = rule["eq"]
        m &= (col.astype(str).str.strip() == str(v)).to_numpy() if isinstance(v, str) \
            else (pd.to_numeric(col, errors="coerce") == v).to_numpy()
    return m


def term_bins(recipe: dict, features: pd.DataFrame) -> pd.DataFrame:
    """For each term, the index of the rule that applies to each pool (-1 = none)."""
    d = with_derived(features)
    out = {}
    for t in recipe["terms"]:
        idx = np.full(len(d), -1)
        for i, rule in enumerate(t["rules"]):
            idx = np.where((idx == -1) & _match(d, rule), i, idx)
        out[t["name"]] = idx
    return pd.DataFrame(out, index=features.index)


def score(recipe: dict, features: pd.DataFrame) -> pd.DataFrame:
    """Columns score, draw, reason for each row of `features`."""
    bins = term_bins(recipe, features)
    total = np.full(len(features), float(recipe["base"]))
    reasons = [[] for _ in range(len(features))]
    for t in recipe["terms"]:
        idx = bins[t["name"]].to_numpy()
        pts = np.array([t["rules"][i]["points"] if i >= 0 else 0 for i in idx], dtype=float)
        total += pts
        for k, (i, p) in enumerate(zip(idx, pts)):
            if i >= 0 and p:
                reasons[k].append(f"{t['name']} {p:+g}")
    total = np.clip(np.round(total), 0, 100).astype(int)
    return pd.DataFrame({"score": total, "draw": total >= recipe["draw_at"],
                         "reason": [f"{recipe['name']} {s}: " + (", ".join(r) or "no adjustments")
                                    for s, r in zip(total, reasons)]}, index=features.index)
