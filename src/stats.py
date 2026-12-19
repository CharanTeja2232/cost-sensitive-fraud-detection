"""Small statistics helpers used by the training-period EDA."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def rank_effect(a: np.ndarray, b: np.ndarray) -> dict:
    """Two-sided Mann-Whitney U with effect sizes.

    prob_superiority = P(A > B) + 0.5 * P(A = B) = U / (n_a * n_b).
    cliffs_delta     = P(A > B) - P(A < B)       = 2 * prob_superiority - 1.
    This compares ranks. It is a test of medians only if both distributions have the same shape.
    """
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
    ps = u / (len(a) * len(b))
    return {"n_a": len(a), "n_b": len(b), "U": float(u), "p_value": float(p),
            "prob_superiority": float(ps), "cliffs_delta": float(2 * ps - 1)}


def expected_counts(table: np.ndarray) -> np.ndarray:
    return np.outer(table.sum(1), table.sum(0)) / table.sum()


def pool_rare(cat: pd.Series, y: pd.Series, min_expected: float = 5.0) -> tuple[pd.Series, dict]:
    """Pool the smallest categories into 'other (pooled)' until every expected cell >= min_expected.

    Missing values form their own '(missing)' category. It is only merged into the pool if it is
    the next-smallest category and the pool is still too small (reported in `pooled_levels`).
    """
    c = cat.astype("object").where(cat.notna(), "(missing)").astype(str)
    n = c.value_counts()
    rate = min(y.mean(), 1 - y.mean())
    need = min_expected / rate  # category size at which the smaller expected cell reaches the minimum
    rare = list(n[n < need].index)
    if rare:  # if the pool itself is still too small, absorb the next-smallest category
        for lvl in n[n >= need].index[::-1]:
            if n[rare].sum() >= need:
                break
            rare.append(lvl)
        c = c.where(~c.isin(rare), "other (pooled)")
    info = {"levels_before": len(n), "levels_after": int(c.nunique()), "pooled_levels": rare if len(rare) <= 10 else f"{len(rare)} levels",
            "rows_pooled": int(n[rare].sum()) if rare else 0,
            "min_expected_before": float(n.min() * rate)}
    return c, info


def cramers_v(table: np.ndarray) -> float:
    """Bias-corrected Cramer's V (Bergsma 2013)."""
    n = table.sum()
    exp = expected_counts(table)
    phi2 = ((table - exp) ** 2 / exp).sum() / n
    r, k = table.shape
    phi2c = max(0.0, phi2 - (r - 1) * (k - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2c / min(rc - 1, kc - 1)))


def chi_square(cat: pd.Series, y: pd.Series) -> dict:
    """Pearson chi-square of a categorical column vs a binary label, with Cochran's checks."""
    c, info = pool_rare(cat, y)
    tab = pd.crosstab(c, y).to_numpy()
    if tab.shape[0] < 2:
        raise ValueError("fewer than two categories after pooling")
    chi2, p, dof, exp = stats.chi2_contingency(tab, correction=False)
    return {**info, "n": int(tab.sum()), "chi2": float(chi2), "dof": int(dof), "p_value": float(p),
            "min_expected": float(exp.min()), "share_expected_below_5": float((exp < 5).mean()),
            "cramers_v": cramers_v(tab)}


def wilson(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for a proportion."""
    p = k / n
    mid = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return mid - half, mid + half


def mantel_haenszel_or(tables: list[np.ndarray]) -> float:
    """Common odds ratio across 2x2 strata [[a, b], [c, d]] = [[exposed+, exposed-], [unexposed+, unexposed-]]."""
    num = sum(t[0, 0] * t[1, 1] / t.sum() for t in tables)
    den = sum(t[0, 1] * t[1, 0] / t.sum() for t in tables)
    return float(num / den)


def odds_ratio(t: np.ndarray, z: float = 1.96) -> dict:
    """Odds ratio of [[exposed+, exposed-], [unexposed+, unexposed-]] with a Woolf 95% CI."""
    t = t.astype(float)
    lor, se = np.log(t[0, 0] * t[1, 1] / (t[0, 1] * t[1, 0])), np.sqrt((1 / t).sum())
    return {"or": float(np.exp(lor)), "ci95": [float(np.exp(lor - z * se)), float(np.exp(lor + z * se))]}


def counts_by_day(day: np.ndarray, level: np.ndarray, y: np.ndarray, n_levels: int | None = None) -> np.ndarray:
    """Count array of shape (days, levels, 2), with y in {0, 1} on the last axis.

    Levels are the sorted unique values, or integer codes 0..n_levels-1 if n_levels is given.
    """
    di = np.unique(day, return_inverse=True)[1]
    li = np.unique(level, return_inverse=True)[1] if n_levels is None else level
    shape = (di.max() + 1, n_levels or li.max() + 1, 2)
    return np.bincount(np.ravel_multi_index((di, li, y), shape), minlength=np.prod(shape)).reshape(shape)


def delta_from_counts(tab: np.ndarray) -> float:
    """Cliff's delta P(x|y=1 > x|y=0) - P(<) from (sorted values x 2) counts."""
    neg, pos = tab[:, 0].astype(float), tab[:, 1].astype(float)
    below = np.cumsum(neg) - neg
    above = neg.sum() - below - neg
    return float((pos * (below - above)).sum() / (pos.sum() * neg.sum()))


def stratified_delta(tab: np.ndarray, stratum: np.ndarray) -> float:
    """Cliff's delta averaged over strata, weighted by the number of fraud/legitimate pairs.

    `tab` is (levels x 2) counts with levels sorted by value within each stratum;
    `stratum` gives each level's stratum.
    """
    num = den = 0.0
    for s in np.unique(stratum):
        t = tab[stratum == s]
        pairs = float(t[:, 0].sum()) * float(t[:, 1].sum())
        if pairs:
            num, den = num + pairs * delta_from_counts(t), den + pairs
    return num / den


def day_bootstrap(by_day: np.ndarray, stat, n_boot: int, seed: int) -> list[float]:
    """Percentile 95% CI from resampling whole days, keeping within-day dependence intact."""
    rng = np.random.default_rng(seed)
    n = len(by_day)
    w = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)
    return [float(v) for v in np.percentile([stat(np.tensordot(r, by_day, axes=1)) for r in w], [2.5, 97.5])]
