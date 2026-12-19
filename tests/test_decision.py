"""Cost model and threshold selection: hand-worked values, ties, boundaries, brute force, frozen policy."""
import numpy as np
import pytest

from src.decision import APPROVE_ALL, FLAG_ALL, cost_curve, evaluate_policy, optimal_threshold, reduction, to_units

# score   .9   .8   .7   .6   .5
# fraud    1    0    1    0    1
# amount 100   50   30   20    5
Y = np.array([1, 0, 1, 0, 1])
S = np.array([.9, .8, .7, .6, .5])
A = np.array([100.0, 50, 30, 20, 5])


@pytest.mark.parametrize("threshold,missed,fp,total", [
    (APPROVE_ALL, 135, 0, 135),    # all fraud missed: 100 + 30 + 5
    (0.9, 35, 0, 35),              # misses 30 + 5
    (0.8, 35, 1, 45),              # adds one false alarm
    (0.7, 5, 1, 15),               # misses 5, one false alarm: the best policy
    (0.6, 5, 2, 25),
    (0.5, 0, 2, 20),               # catches everything, two false alarms
    (FLAG_ALL, 0, 2, 20)])
def test_hand_worked_costs(threshold, missed, fp, total):
    r = evaluate_policy(Y, S, A, threshold, 10)
    assert (r["fraud_amount_missed"], r["fp"], r["false_positive_cost"], r["total_cost"]) == (missed, fp, 10 * fp, total)


def test_hand_worked_optimum_moves_with_false_alarm_cost():
    assert optimal_threshold(Y, S, A, 10) == 0.7
    assert optimal_threshold(Y, S, A, 1) == 0.5          # cheap alarms: 2 x 1 beats missing 5
    assert optimal_threshold(Y, S, A, 40) == 0.9         # expensive alarms: 35 beats 5 + 40


def test_only_missed_fraud_and_false_alarms_cost_anything():
    perfect = evaluate_policy(Y, Y.astype(float), A, 0.5, 10)
    assert perfect["total_cost"] == 0 and perfect["fp"] == perfect["fn"] == 0
    bigger = np.where(Y == 0, A * 100, A)                # legitimate amounts never enter the cost
    assert evaluate_policy(Y, S, bigger, 0.7, 10)["total_cost"] == 15


def test_approve_all_and_flag_all_boundaries():
    a, f = evaluate_policy(Y, S, A, APPROVE_ALL, 10), evaluate_policy(Y, S, A, FLAG_ALL, 10)
    assert (a["flagged"], a["tp"], a["fp"], a["precision"], a["recall"]) == (0, 0, 0, None, 0)
    assert (f["flagged"], f["fn"], f["tn"], f["recall"]) == (5, 0, 0, 1)
    c = cost_curve(Y, S, A, 10)
    assert c["cost_units"][0] == 135_000 and c["cost_units"][-1] == 20_000
    assert c["flagged"][0] == 0 and c["flagged"][-1] == 5


def test_tied_scores_are_decided_together_whatever_the_row_order():
    y, s, a = np.array([1, 0, 0, 1]), np.array([.9, .5, .5, .5]), np.array([10.0, 1, 1, 15])
    c = cost_curve(y, s, a, 10)
    assert c["threshold"].tolist() == [APPROVE_ALL, .9, .5]        # no policy splits the .5 group
    assert c["cost_units"].tolist() == [25_000, 15_000, 20_000]
    for p in ([0, 1, 2, 3], [3, 2, 1, 0], [2, 3, 0, 1]):
        assert optimal_threshold(y[p], s[p], a[p], 10) == .9


def test_equal_costs_choose_the_highest_threshold():
    y, s, a = np.array([1, 0]), np.array([.4, .8]), np.array([10.0, 99])
    assert cost_curve(y, s, a, 10)["cost_units"].tolist() == [10_000, 20_000, 10_000]
    assert optimal_threshold(y, s, a, 10) == APPROVE_ALL           # ties with flag-all, so flag nothing
    # 0.1 + 0.2 != 0.3 in floating point; exact units must still see a tie
    y, s, a = np.array([1, 1, 0]), np.array([.9, .8, .95]), np.array([.1, .2, 1.0])
    assert optimal_threshold(y, s, a, 0.3) == APPROVE_ALL


def test_matches_brute_force_on_random_data_with_ties():
    rng = np.random.default_rng(0)
    for fp_cost in (0, 5, 10, 25):
        y, s = rng.integers(0, 2, 300), rng.random(300).round(2)
        a = (rng.gamma(2, 20, 300)).round(3)
        cands = [APPROVE_ALL, *sorted(set(s), reverse=True)]
        costs = [evaluate_policy(y, s, a, t, fp_cost)["total_cost"] for t in cands]
        c = cost_curve(y, s, a, fp_cost)
        assert c["threshold"].tolist() == cands
        assert c["cost_units"] / 1000 == pytest.approx(costs, abs=1e-9)
        assert optimal_threshold(y, s, a, fp_cost) == cands[int(np.argmin(costs))]


def test_monotone_rescaling_of_scores_does_not_change_decisions():
    t, u = optimal_threshold(Y, S, A, 10), optimal_threshold(Y, S ** 5 / 100, A, 10)   # no calibration assumed
    assert ((S >= t) == (S ** 5 / 100 >= u)).all()


def test_zero_cost_baseline_has_no_percentage():
    assert reduction(5, 0) is None and reduction(0, 0) is None
    assert reduction(15, 135) == pytest.approx(1 - 15 / 135) and reduction(270, 135) == -1
    none = np.zeros(5, dtype=int)                                  # no fraud: approving all costs nothing
    r = evaluate_policy(none, S, A, APPROVE_ALL, 10)
    assert r["total_cost"] == 0 and r["recall"] is None and r["share_of_fraud_amount_caught"] is None
    assert optimal_threshold(none, S, A, 10) == APPROVE_ALL
    assert evaluate_policy(np.ones(5, dtype=int), S, A, FLAG_ALL, 10)["total_cost"] == 0   # all fraud


@pytest.mark.parametrize("bad", [[-1.0], [np.nan], [np.inf], [1.00005]])
def test_invalid_amounts_are_rejected(bad):
    with pytest.raises(ValueError):
        to_units(bad)


# --- Real validation scores and the frozen policy (skipped when artifacts are absent) ---

def _real():
    import json
    from src.config import ROOT
    from src.train import RUNS
    f = ROOT / "reports" / "frozen_decision.json"
    return f, f.exists() and (RUNS / "lgbm_s3_leaves255.npy").exists() and json.loads(f.read_text())


needs_freeze = pytest.mark.skipif(not _real()[1], reason="frozen decision or model artifacts not available")


def test_threshold_code_only_reads_validation():
    import re
    from src.config import ROOT
    text = (ROOT / "scripts" / "optimize_costs.py").read_text()
    assert set(re.findall(r"load_split\(\s*cfg,\s*[\"'](\w+)[\"']", text)) == {"valid"}
    for f in ("src/decision.py", "scripts/freeze_decision.py"):
        assert "load_split" not in (ROOT / f).read_text()


@needs_freeze
def test_frozen_decision_is_intact_and_reproducible_from_validation_scores():
    from scripts.freeze_decision import canonical, current
    from scripts.optimize_costs import frozen_scores, thresholds
    from src.config import load_config
    from src.data import load_split
    cfg, frozen = load_config(), _real()[1]
    assert frozen["content_sha256"] == canonical(frozen["content"]) and frozen["content"] == current(cfg)
    v = load_split(cfg, "valid", columns=["isFraud", "TransactionAmt"])
    for k, s in frozen_scores().items():                     # also verifies model and score checksums
        again = thresholds(v.isFraud.to_numpy(), s, v.TransactionAmt.to_numpy(), cfg)
        assert {n: (None if np.isinf(t) else t) for n, t in again.items()} == {n: frozen["content"]["thresholds"][k][n] for n in again}


@needs_freeze
def test_no_other_threshold_beats_the_frozen_optimum_on_validation():
    from scripts.optimize_costs import frozen_scores
    from src.config import load_config
    from src.data import load_split
    v = load_split(load_config(), "valid", columns=["isFraud", "TransactionAmt"])
    y, a = v.isFraud.to_numpy(), v.TransactionAmt.to_numpy()
    for k, s in frozen_scores().items():
        for c in (5, 10, 25):
            best = evaluate_policy(y, s, a, _real()[1]["content"]["thresholds"][k][f"cost_optimal_fp{c}"], c)["total_cost"]
            others = np.random.default_rng(0).choice(s, 100, replace=False)
            assert all(evaluate_policy(y, s, a, t, c)["total_cost"] >= best for t in others)
