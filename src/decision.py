"""Decision rule: one threshold on the probability of the best candidate for all verticals."""
from __future__ import annotations

import hashlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NONE, VERTICALS  # noqa: E402
from stack import apply_thresholds, f1_grid  # noqa: E402


def hfold(cid: str, n: int = 5) -> int:
    return int(hashlib.sha1(cid.encode()).hexdigest(), 16) % n


def merge_spans(*dicts):
    out: dict[str, list] = {}
    for d in dicts:
        for k, v in d.items():
            out.setdefault(k, []).extend(v)
    return out


class Calibrator:
    """Isotonic maps per vertical: p = P(text == target), q = P(dialogue has a price)."""

    def __init__(self, best: pd.DataFrame, gold: pd.Series, vertical: pd.Series):
        from sklearn.isotonic import IsotonicRegression
        self.p, self.q = {}, {}
        x, t, g, v = best.p.values, best.text.values, gold.values, vertical.values
        for vert in VERTICALS:
            m = v == vert
            if m.sum() < 50 or (g[m] != NONE).sum() < 10:
                m = np.ones(len(v), dtype=bool)
            self.p[vert] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(x[m], ((t[m] == g[m]) & (t[m] != NONE)).astype(float))
            self.q[vert] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(x[m], (g[m] != NONE).astype(float))

    def apply(self, best: pd.DataFrame, vertical: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        pc, qc = np.zeros(len(best)), np.zeros(len(best))
        x, v = best.p.values, vertical.values
        for vert in VERTICALS:
            m = v == vert
            if m.any():
                pc[m] = self.p[vert].predict(x[m])
                qc[m] = self.q[vert].predict(x[m])
        pc[best.text.values == NONE] = 0.0
        return pc, qc


def pick_threshold(best: pd.DataFrame, gold: pd.Series, vertical: pd.Series) -> float:
    """Returns the threshold with the best macro-F1 on the grid, smoothed over 5 points."""
    grid = np.arange(0.2, 0.701, 0.01)
    va_, ta_, pa_, ga_ = vertical.values, best.text.values, best.p.values, gold.values
    f = sum(f1_grid(ta_[va_ == v], pa_[va_ == v], ga_[va_ == v], grid) for v in VERTICALS) / len(VERTICALS)
    ker = np.ones(5) / 5
    return float(grid[int(np.argmax(np.convolve(np.pad(f, 2, mode="edge"), ker, mode="valid")))])


def decide(tb: pd.DataFrame, tg: pd.Series, tv: pd.Series, xb: pd.DataFrame, xv: pd.Series) -> tuple[list[str], float]:
    """Threshold from (tb, tg, tv). Returns (answers for (xb, xv), threshold)."""
    thr = pick_threshold(tb, tg, tv)
    return apply_thresholds(xb, xv, thr), thr


def nested_decisions(best: pd.DataFrame, gold: pd.Series, vertical: pd.Series, fold: np.ndarray) -> list[str]:
    """Returns answers for every row of best, the threshold of a fold is picked on the other folds."""
    out = np.array([NONE] * len(best), dtype=object)
    for f in sorted(set(fold)):
        a, b = fold != f, fold == f
        ans, _ = decide(best[a].reset_index(drop=True), gold[a].reset_index(drop=True), vertical[a].reset_index(drop=True),
                        best[b].reset_index(drop=True), vertical[b].reset_index(drop=True))
        out[b] = ans
    return list(out)
