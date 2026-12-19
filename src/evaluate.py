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


def _weighted_ap(y: np.ndarray, score: np.ndarray):
    """Return f(row_weights) -> AP, with the sorting done once. Equals sklearn's weighted AP."""
    order = np.argsort(-score, kind="stable")
    ys, ends = y[order].astype(float), np.r_[np.flatnonzero(np.diff(score[order])), len(score) - 1]

    def ap(w: np.ndarray) -> float:
        ws = w[order]
        tp, n = np.cumsum(ws * ys)[ends], np.cumsum(ws)[ends]
        precision = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
        return float((np.diff(tp, prepend=0.0) * precision).sum() / tp[-1])
    return ap


def paired_day_bootstrap(y: np.ndarray, day: np.ndarray, scores: dict[str, np.ndarray],
                         pairs: list[tuple[str, str]], n_boot: int, seed: int) -> dict:
    """95% intervals for AP and for AP differences, resampling whole days.

    A resample is expressed as a weight per day (how often it was drawn). Every model is evaluated
    on the same resampled days, so differences are paired.
    """
    di = np.unique(day, return_inverse=True)[1]
    k = di.max() + 1
    draws = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=n_boot).astype(float)
    ap = {}
    for name, s in scores.items():
        f = _weighted_ap(np.asarray(y), np.asarray(s, dtype=float))
        ap[name] = np.array([f(w[di]) for w in draws])

    def ci(v):
        return [float(x) for x in np.percentile(v, [2.5, 97.5])]
    point = {name: average_precision_score(y, s) for name, s in scores.items()}
    return {"n_days": int(k), "n_boot": n_boot, "ap_ci95": {name: ci(v) for name, v in ap.items()},
            "differences": {f"{a} - {b}": {"diff": float(point[a] - point[b]), "ci95": ci(ap[a] - ap[b])} for a, b in pairs}}
