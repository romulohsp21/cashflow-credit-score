"""Turn a fitted logit into a points scorecard (design.md section 7).

score = offset + factor * ln(odds of good), with 600 points at odds 50:1 and
20 points to double the odds (PDO = 20).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_SCORE, TARGET_ODDS, PDO = 600, 50, 20
FACTOR = PDO / np.log(2)
OFFSET = TARGET_SCORE - FACTOR * np.log(TARGET_ODDS)


def score_from_logodds_bad(logit_bad):
    """Model log-odds of BAD -> score. ln(odds good) = -logit(PD)."""
    return OFFSET + FACTOR * (-np.asarray(logit_bad))


def pd_from_score(score):
    odds_good = np.exp((np.asarray(score) - OFFSET) / FACTOR)
    return 1 / (1 + odds_good)


def build_scorecard(params: pd.Series, df: pd.DataFrame, variables, n_bands=5):
    """Banded scorecard. Returns (table, base_points, edges).

    For variable j with coefficient b_j, a band gets
    round(-FACTOR * b_j * (median_of_band - mean_j)) points. Base points absorb
    the intercept and the means, so an applicant at the mean of every
    variable scores exactly the base points (before rounding).
    """
    rows, edges = [], {}
    b0 = params["const"]
    means = df[variables].mean()
    base = OFFSET - FACTOR * (b0 + sum(params[v] * means[v] for v in variables))
    for v in variables:
        x = df[v]
        if x.nunique() <= 6:
            cuts = np.sort(x.unique())
            bands = [(c, c) for c in cuts]
            if v == "neg_months":  # 0 / 1 / 2+
                bands = [(0, 0), (1, 1), (2, x.max())]
        else:
            q = np.unique(x.quantile(np.linspace(0, 1, n_bands + 1)).to_numpy())
            q[0], q[-1] = -np.inf, np.inf
            bands = list(zip(q[:-1], q[1:]))
        edges[v] = bands
        for i, (lo, hi) in enumerate(bands):
            if lo == hi or (v == "neg_months"):
                mask = (x >= lo) & (x <= hi)
            else:
                mask = (x > lo) & (x <= hi) if i > 0 else (x <= hi)
            med = x[mask].median()
            pts = -FACTOR * params[v] * (med - means[v])
            rows.append({"variable": v, "band": i, "low": lo, "high": hi, "n": int(mask.sum()),
                         "band_median": med, "points": int(np.round(pts))})
    return pd.DataFrame(rows), int(np.round(base)), edges


def apply_scorecard(table: pd.DataFrame, base_points: int, df: pd.DataFrame) -> np.ndarray:
    total = np.full(len(df), float(base_points))
    for v, t in table.groupby("variable"):
        x = df[v].to_numpy()
        pts = np.zeros(len(df))
        for i, r in enumerate(t.itertuples()):
            if r.low == r.high or v == "neg_months":
                m = (x >= r.low) & (x <= r.high)
            else:
                m = (x > r.low) & (x <= r.high) if i > 0 else (x <= r.high)
            pts[m] = r.points
        total += pts
    return total
