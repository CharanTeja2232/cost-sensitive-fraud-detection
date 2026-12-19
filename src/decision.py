"""Simulated cost of a fraud decision policy, and empirical threshold selection.

Hypothetical cost model (not real losses):
  missed fraud (false negative)   costs the transaction amount
  false alarm (false positive)    costs a fixed `fp_cost`
  correct decisions               cost nothing

A transaction is flagged when score >= threshold, so tied scores are always decided together.
Thresholds come from observed costs only. No formula assumes that scores are probabilities.
Money is summed in integer thousandths, so totals are exact and equal costs compare as equal.
"""
from __future__ import annotations

import numpy as np

from src.evaluate import at_threshold

UNIT = 1000  # amounts have at most 3 decimals
APPROVE_ALL, FLAG_ALL = float("inf"), float("-inf")


def to_units(x) -> np.ndarray:
    """Convert money to exact integer thousandths, rejecting invalid amounts."""
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("amounts and costs must be finite and non-negative")
    u = np.rint(x * UNIT)
    if not np.allclose(u / UNIT, x, rtol=0, atol=1e-6):
        raise ValueError("amounts must have at most 3 decimals")
    return u.astype(np.int64)


def cost_curve(y, score, amount, fp_cost: float) -> dict[str, np.ndarray]:
    """Cost at every possible policy: flag nothing, then flag down to each distinct score.

    Thresholds run from +inf (approve all) to the lowest score (flag all). One sort, O(n log n).
    """
    y, score, amt = np.asarray(y).astype(bool), np.asarray(score, dtype=float), to_units(amount)
    if not np.isfinite(score).all():
        raise ValueError("scores must be finite")
    order = np.argsort(-score, kind="stable")
    s, yo = score[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last row of each group of tied scores
    caught = np.r_[0, np.cumsum(np.where(yo, amt[order], 0))[ends]]
    fp = np.r_[0, np.cumsum(~yo)[ends]]
    missed = amt[y].sum() - caught
    return {"threshold": np.r_[APPROVE_ALL, s[ends]], "flagged": np.r_[0, ends + 1], "false_positives": fp,
            "missed_units": missed, "cost_units": missed + fp * int(to_units(fp_cost))}


def optimal_threshold(y, score, amount, fp_cost: float) -> float:
    """Threshold with the lowest observed cost. Equal costs: the highest one (fewest flags)."""
    c = cost_curve(y, score, amount, fp_cost)
    return float(c["threshold"][np.argmin(c["cost_units"])])  # argmin returns the first, i.e. highest


def reduction(cost: float, baseline: float) -> float | None:
    """Fractional cost reduction against a baseline. None if the baseline costs nothing."""
    return None if baseline == 0 else 1 - cost / baseline


def evaluate_policy(y, score, amount, threshold: float, fp_cost: float) -> dict:
    """Confusion counts, precision, recall and simulated cost of one threshold."""
    y, amt = np.asarray(y).astype(bool), to_units(amount)
    score = np.asarray(score, dtype=float)
    m = at_threshold(y, score, threshold)
    missed = int(amt[y & (score < threshold)].sum())
    fp_units = m["fp"] * int(to_units(fp_cost))
    total = int(amt[y].sum())
    return {**m, "fraud_amount_missed": missed / UNIT, "share_of_fraud_amount_caught": None if total == 0 else 1 - missed / total,
            "false_positive_cost": fp_units / UNIT, "total_cost": (missed + fp_units) / UNIT, "fp_cost": fp_cost}
