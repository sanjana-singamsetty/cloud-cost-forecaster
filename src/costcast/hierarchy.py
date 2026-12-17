"""Series at every level, the summing matrix S, and one-off detection."""
from __future__ import annotations

import numpy as np
import pandas as pd


def detect_one_offs(df: pd.DataFrame, z: float = 6.0) -> pd.Series:
    """Rule: a day whose cost exceeds the 28-day rolling median by z robust SDs (past-only window)."""
    flags = pd.Series(False, index=df.index)
    for _, g in df.groupby(["team", "service"]):
        c = g["cost"]
        med = c.shift(1).rolling(28, min_periods=7).median()
        mad = (c.shift(1) - med).abs().rolling(28, min_periods=7).median() * 1.4826
        flags.loc[g.index] = ((c - med) / mad.clip(lower=1e-6) > z).fillna(False)
    return flags


def build(df: pd.DataFrame, cost_col: str = "cost_clean"):
    """Returns (Y: DataFrame dates x series, S: summing matrix, names, levels)."""
    leaves = df.pivot_table(index="date", columns=["team", "service"], values=cost_col, aggfunc="sum").sort_index(axis=1)
    leaf_names = [f"{t}/{s}" for t, s in leaves.columns]
    teams = sorted({t for t, _ in leaves.columns})
    names = ["total"] + teams + leaf_names
    levels = ["company"] + ["team"] * len(teams) + ["service"] * len(leaf_names)
    S = np.zeros((len(names), len(leaf_names)))
    S[0, :] = 1
    for i, tm in enumerate(teams):
        for j, (t, _) in enumerate(leaves.columns):
            S[1 + i, j] = float(t == tm)
    S[1 + len(teams):, :] = np.eye(len(leaf_names))
    Y = pd.DataFrame(leaves.to_numpy() @ S.T, index=leaves.index, columns=names)
    return Y, S, names, levels
