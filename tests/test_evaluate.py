"""Metrics against hand-worked examples and scikit-learn; threshold rules for ties and unattainable targets."""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_curve

from src.evaluate import _weighted_ap, at_threshold, evaluate, paired_day_bootstrap, threshold_for_precision

Y = np.array([1, 0, 1, 1, 0, 0, 1, 0])
S = np.array([.9, .8, .7, .6, .5, .4, .3, .2])


def test_hand_worked_confusion_matrix():
    r = at_threshold(Y, S, 0.6)  # flags .9 .8 .7 .6 -> 3 frauds, 1 legitimate
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (3, 1, 1, 3)
    assert r["precision"] == 0.75 and r["recall"] == 0.75 and r["f1"] == 0.75


def test_hand_worked_average_precision():
    # AP = mean over frauds of precision at their rank: (1/1 + 2/3 + 3/4 + 4/7) / 4
    assert evaluate(Y, S, {})["average_precision"] == pytest.approx((1 + 2 / 3 + 3 / 4 + 4 / 7) / 4)


def test_constant_score_ap_equals_prevalence():
    y = np.r_[np.ones(30), np.zeros(970)].astype(int)
    r = evaluate(y, np.full(1000, 0.035), {"p": 0.5})
    assert r["average_precision"] == pytest.approx(0.03) and r["roc_auc"] == 0.5
    assert r["precision_target_50"] == {"target": 0.5, "attained": False, "best_precision": pytest.approx(0.03)}


def test_matches_sklearn_on_random_scores():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 3000), rng.random(3000).round(2)  # many ties
    r = at_threshold(y, s, 0.4)
    tn, fp, fn, tp = confusion_matrix(y, s >= 0.4).ravel()
    assert (r["tn"], r["fp"], r["fn"], r["tp"]) == (tn, fp, fn, tp)
    assert r["f1"] == pytest.approx(f1_score(y, s >= 0.4))
    p, rec, _ = precision_recall_curve(y, s)
    got = threshold_for_precision(y, s, 0.51)
    assert got["recall"] == pytest.approx(rec[:-1][p[:-1] >= 0.51].max())


def test_precision_target_takes_highest_recall_even_after_a_dip():
    # Precision by rank: 1, .5, .67, .75, .6, .5, .57, .5. At 0.75 the answer is rank 4, not rank 1.
    r = threshold_for_precision(Y, S, 0.75)
    assert r["threshold"] == 0.6 and r["recall"] == 0.75


def test_tied_scores_are_never_split():
    y = np.array([1, 1, 0, 0, 0, 0])
    s = np.array([.9, .5, .5, .5, .5, .1])  # rank 2 alone would have precision 1.0, but .5 is tied
    r = threshold_for_precision(y, s, 0.8)
    assert r["threshold"] == 0.9 and r["flagged"] == 1 and r["recall"] == 0.5
    assert threshold_for_precision(y, s[[0, 2, 1, 3, 4, 5]], 0.8)["threshold"] == 0.9  # row order is irrelevant


def test_equal_recall_prefers_the_higher_threshold():
    y, s = np.array([1, 0, 0]), np.array([.9, .8, .7])
    assert threshold_for_precision(y, s, 0.3)["threshold"] == 0.9


def test_unattainable_target_is_reported_not_relaxed():
    y, s = np.array([0, 1, 0, 1]), np.array([.9, .8, .7, .6])
    r = threshold_for_precision(y, s, 0.8)
    assert r == {"target": 0.8, "attained": False, "best_precision": 0.5}


def test_nothing_flagged_and_invalid_scores():
    assert at_threshold(Y, S, 2.0)["precision"] is None and at_threshold(Y, S, 2.0)["recall"] == 0
    with pytest.raises(ValueError, match="finite"):
        threshold_for_precision(Y, np.where(S > .8, np.nan, S), 0.5)


def test_paired_bootstrap_detects_a_consistent_gap():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < .1).astype(int)
    good, bad = y + rng.normal(0, .5, 4000), y + rng.normal(0, 2, 4000)
    r = paired_day_bootstrap(y, np.arange(4000) // 200, {"good": good, "bad": bad, "same": good * 2},
                             [("good", "bad"), ("same", "good")], 100, 0)
    d = r["differences"]
    assert d["good - bad"]["ci95"][0] > 0 and d["same - good"] == {"diff": 0.0, "ci95": [0.0, 0.0]}
    assert d["good - bad"]["diff"] == pytest.approx(average_precision_score(y, good) - average_precision_score(y, bad))


def test_fast_weighted_ap_matches_sklearn_including_ties_and_zero_weights():
    rng = np.random.default_rng(2)
    y, s, w = rng.integers(0, 2, 2000), rng.random(2000).round(2), rng.integers(0, 4, 2000).astype(float)
    f = _weighted_ap(y, s)
    assert f(np.ones(2000)) == pytest.approx(average_precision_score(y, s))
    assert f(w) == pytest.approx(average_precision_score(y, s, sample_weight=w))
