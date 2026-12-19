"""Ranking metrics, threshold metrics and precision-target thresholds.

A transaction is flagged when score >= threshold. Tied scores are therefore always flagged
together: only distinct score values are possible thresholds.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _cumulative(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distinct thresholds (high to low) with the frauds and transactions flagged at each."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    if not np.isfinite(score).all():
        raise ValueError("scores must be finite")
    order = np.argsort(-score, kind="stable")
    s = score[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last row of each group of tied scores
    return s[last], np.cumsum(y[order])[last], last + 1


def at_threshold(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """Confusion matrix, precision, recall and F1. Precision is None if nothing is flagged."""
    y, flag = np.asarray(y).astype(bool), np.asarray(score) >= threshold
    tp, fp = int((y & flag).sum()), int((~y & flag).sum())
    fn, tn = int((y & ~flag).sum()), int((~y & ~flag).sum())
    return {"threshold": float(threshold), "flagged": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def threshold_for_precision(y: np.ndarray, score: np.ndarray, target: float) -> dict:
    """Threshold with the highest recall among those whose precision is at least `target`.

    - Every distinct score is considered, not just the first that reaches the target, because
      precision does not fall smoothly as the threshold drops.
    - If several thresholds give the same recall, the highest one is used (fewest false alarms).
    - If no threshold reaches the target, `attained` is False, no threshold is returned, and the
      best precision available is reported. The target is never relaxed.
    """
    t, tp, n = _cumulative(y, score)
    precision = tp / n
    ok = np.flatnonzero((precision >= target) & (tp > 0))
    if len(ok) == 0:
        return {"target": target, "attained": False, "best_precision": float(precision.max())}
    best = ok[np.argmax(tp[ok])]  # argmax returns the first, i.e. highest, threshold among equals
    return {"target": target, "attained": True, **at_threshold(y, score, t[best])}


def evaluate(y: np.ndarray, score: np.ndarray, targets: dict[str, float]) -> dict:
    """All Phase 3 metrics on one set of labels and scores."""
    return {"n": len(y), "fraud": int(np.sum(y)),
            "average_precision": float(average_precision_score(y, score)),
            "roc_auc": float(roc_auc_score(y, score)),
            "at_0.5": at_threshold(y, score, 0.5),
            **{f"precision_target_{int(round(v * 100))}": threshold_for_precision(y, score, v) for v in targets.values()}}


def paired_day_bootstrap(y: np.ndarray, day: np.ndarray, scores: dict[str, np.ndarray],
                         pairs: list[tuple[str, str]], n_boot: int, seed: int) -> dict:
    """95% intervals for AP and for AP differences, resampling whole days.

    Every model is evaluated on the same resampled days, so differences are paired.
    """
    rng = np.random.default_rng(seed)
    rows = [np.flatnonzero(day == d) for d in np.unique(day)]
    ap = {k: np.empty(n_boot) for k in scores}
    for b in range(n_boot):
        i = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
        for k, s in scores.items():
            ap[k][b] = average_precision_score(y[i], s[i])

    def ci(v):
        return [float(x) for x in np.percentile(v, [2.5, 97.5])]
    point = {k: average_precision_score(y, s) for k, s in scores.items()}
    return {"n_days": len(rows), "n_boot": n_boot, "ap_ci95": {k: ci(v) for k, v in ap.items()},
            "differences": {f"{a} - {b}": {"diff": float(point[a] - point[b]), "ci95": ci(ap[a] - ap[b])} for a, b in pairs}}
