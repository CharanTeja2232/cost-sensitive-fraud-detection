"""Statistics helpers checked against brute force and hand-calculated values."""
import numpy as np
import pandas as pd
import pytest

from src.stats import (chi_square, counts_by_day, cramers_v, day_bootstrap, delta_from_counts,
                       expected_counts, mantel_haenszel_or, odds_ratio, pool_rare, rank_effect,
                       stratified_delta, wilson)


def test_cliffs_delta_matches_brute_force_with_ties():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 8, 60), rng.integers(1, 10, 90)
    brute = np.sign(a[:, None] - b[None, :]).mean()
    r = rank_effect(a, b)
    assert r["cliffs_delta"] == pytest.approx(brute)
    assert r["prob_superiority"] == pytest.approx((brute + 1) / 2)


def test_rank_test_can_detect_a_difference_with_equal_medians():
    # Equal medians, different shapes: why Mann-Whitney is not read as a median test.
    a = np.r_[np.zeros(400), np.full(201, 5), np.full(400, 6)].astype(float)
    b = np.r_[np.full(500, 4), np.full(1, 5), np.full(500, 100)].astype(float)
    assert np.median(a) == np.median(b) == 5
    assert rank_effect(a, b)["p_value"] < 0.001


def test_expected_counts_and_cramers_v_hand_values():
    t = np.array([[10, 20], [30, 40]])
    assert expected_counts(t) == pytest.approx(np.array([[12, 18], [28, 42]]))
    assert cramers_v(np.array([[500, 0], [0, 500]])) == pytest.approx(1, abs=2e-3)
    assert cramers_v(np.array([[250, 250], [250, 250]])) == 0


def test_pooling_fixes_small_expected_cells_and_keeps_missing_separate():
    cat = pd.Series(["a"] * 500 + ["b"] * 400 + ["c"] * 30 + ["d"] * 20 + [None] * 150)
    y = pd.Series(([1] + [0] * 9) * 110)                       # 10% positive -> need n >= 50
    pooled, info = pool_rare(cat, y)
    assert set(pooled) == {"a", "b", "(missing)", "other (pooled)"}
    assert info["rows_pooled"] == 50 and info["min_expected_before"] == pytest.approx(2.0)
    r = chi_square(cat, y)
    assert r["min_expected"] >= 5 and r["share_expected_below_5"] == 0 and r["n"] == 1100


def test_mantel_haenszel_removes_confounding():
    # Within each stratum the odds ratio is exactly 1, but the collapsed table suggests otherwise.
    s1, s2 = np.array([[40, 160], [10, 40]]), np.array([[1, 49], [8, 392]])
    both = s1 + s2
    assert both[0, 0] * both[1, 1] / (both[0, 1] * both[1, 0]) > 3
    assert mantel_haenszel_or([s1, s2]) == pytest.approx(1.0)


def test_wilson_known_value():
    lo, hi = wilson(np.array([10]), np.array([100]))
    assert (lo[0], hi[0]) == (pytest.approx(0.0552, abs=1e-3), pytest.approx(0.1744, abs=1e-3))


def test_delta_from_daily_counts_matches_rank_effect():
    rng = np.random.default_rng(1)
    x, y, day = rng.integers(0, 30, 2000), rng.integers(0, 2, 2000), rng.integers(0, 12, 2000)
    tabs = counts_by_day(day, x, y)
    assert tabs.sum() == 2000 and tabs.shape == (12, 30, 2)
    assert delta_from_counts(tabs.sum(0)) == pytest.approx(rank_effect(x[y == 1], x[y == 0])["cliffs_delta"])


def test_day_bootstrap_is_wider_than_binomial_when_days_differ():
    # Alternating 2% and 10% days: the rows within a day are strongly dependent.
    day = np.repeat(np.arange(40), 1000)
    y = (np.tile(np.arange(1000), 40) < np.where(day % 2, 100, 20)).astype(int)
    tabs = counts_by_day(day, np.zeros_like(day), y)
    lo, hi = day_bootstrap(tabs, lambda t: t[:, 1].sum() / t.sum(), 400, 0)
    wl, wh = wilson(np.array([y.sum()]), np.array([len(y)]))
    assert lo < y.mean() < hi and (hi - lo) > 3 * (wh[0] - wl[0])


def test_odds_ratio_hand_value():
    r = odds_ratio(np.array([[20, 80], [10, 90]]))
    assert r["or"] == pytest.approx(2.25) and r["ci95"][0] < 2.25 < r["ci95"][1]


def test_stratified_delta_recovers_effect_hidden_by_composition():
    # In each stratum fraud amounts are higher, but fraud concentrates in the low-amount stratum.
    strat = np.array(["a", "a", "b", "b"])                       # a: amounts 1, 2; b: amounts 10, 20
    tab = np.array([[60, 120], [40, 180], [600, 30], [400, 70]])  # columns: legitimate, fraud
    a, b = delta_from_counts(tab[:2]), delta_from_counts(tab[2:])
    assert a == pytest.approx(0.6 * 0.6 - 0.4 * 0.4) and b == pytest.approx(0.6 * 0.7 - 0.4 * 0.3)
    assert delta_from_counts(tab) < 0 < stratified_delta(tab, strat)
