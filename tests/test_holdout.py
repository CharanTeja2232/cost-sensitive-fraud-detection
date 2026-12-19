"""Held-out evaluation helpers, plus checks that reported test results match the saved predictions."""
import json

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_holdout import KEYS, bands, cost_bootstrap, daily_cost, policies, segments
from scripts.score_split import ACCESS, PRED
from src.config import ROOT, load_config
from src.decision import APPROVE_ALL, FLAG_ALL, evaluate_policy

rng = np.random.default_rng(0)
Y, S = (rng.random(4000) < .1).astype(int), rng.random(4000).round(3)
S = np.where(Y == 1, np.minimum(S + .3, 1), S)
A, DAY = rng.gamma(2, 40, 4000).round(3), np.arange(4000) // 200


def test_daily_costs_add_up_to_the_policy_cost():
    di = np.unique(DAY, return_inverse=True)[1]
    for t in (APPROVE_ALL, .7, .3, FLAG_ALL):
        assert daily_cost(Y, S, A, t, 10, di).sum() / 1000 == pytest.approx(evaluate_policy(Y, S, A, t, 10)["total_cost"])


def test_cost_bootstrap_brackets_the_estimate_and_is_paired():
    T = {"a": {"cost_optimal_fp10": .5}, "b": {"cost_optimal_fp10": .5}}
    import scripts.evaluate_holdout as e
    keys, pairs = e.KEYS, e.PAIRS
    try:
        e.KEYS, e.PAIRS = ["a", "b"], [("a", "b")]
        r = cost_bootstrap(Y, A, DAY, {"a": S, "b": S.copy()}, T, [10], 0)["10"]
    finally:
        e.KEYS, e.PAIRS = keys, pairs
    point = 1 - evaluate_policy(Y, S, A, .5, 10)["total_cost"] / A[Y == 1].sum()
    assert r["vs_approve_all"]["a"][0] < point < r["vs_approve_all"]["a"][1]
    assert r["model_vs_model"]["a vs b"] == [0, 0]               # identical models never differ on shared days


def test_error_segments_add_up_to_the_confusion_matrix():
    r, flag = evaluate_policy(Y, S, A, .6, 10), S >= .6
    for g in (bands(A), pd.Series(DAY)):
        seg = segments(Y, flag, A, g).values()
        assert sum(x["missed"] for x in seg) == r["fn"] and sum(x["false_alarms"] for x in seg) == r["fp"]
        assert sum(x["n"] for x in seg) == 4000 and sum(x["missed_amount"] for x in seg) == pytest.approx(r["fraud_amount_missed"])
    assert bands(np.array([24.99, 25, 999.99, 1000])).tolist() == ["under 25", "25-50", "250-1,000", "1,000 and over"]


def test_policies_use_the_given_thresholds_without_adjustment():
    t = {"approve_all": APPROVE_ALL, "flag_all": FLAG_ALL, "default_0.5": .5, "precision_80": .9, "precision_50": .7, "cost_optimal_fp10": .2}
    p = policies(Y, S, A, t, [10])["10"]
    assert {n: r["threshold"] for n, r in p.items()} == {**{n: x for n, x in t.items()}, "approve_all": None, "flag_all": None}


RES = ROOT / "reports" / "test_results.json"
needs_test = pytest.mark.skipif(not (RES.exists() and (PRED / "test.parquet").exists()), reason="test set not evaluated")


@needs_test
def test_test_set_was_scored_once_with_frozen_thresholds():
    log, res = json.loads(ACCESS.read_text()), json.loads(RES.read_text())
    frozen = json.loads((ROOT / "reports" / "frozen_decision.json").read_text())["content"]["thresholds"]
    assert log["times_scored"] == 1 and log["rows"] == res["n"]
    for k in KEYS:
        for rows in res["models"][k]["policies"].values():
            assert all(r["threshold"] == frozen[k][n] for n, r in rows.items())


@needs_test
def test_reported_test_metrics_match_saved_predictions():
    from scripts.evaluate_holdout import run
    new, old = run("test"), json.loads(RES.read_text())
    assert json.loads(json.dumps(new)) == old
