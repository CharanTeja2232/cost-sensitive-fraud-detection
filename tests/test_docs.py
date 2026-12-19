"""Headline numbers in the README and one-page summary must match the saved results, and required disclosures must stay."""
import json
import re

import pytest

from src.config import ROOT

README, SUMMARY = (ROOT / "README.md").read_text(), (ROOT / "reports" / "experiment_summary.md").read_text()
DOCS = {"README": README, "summary": SUMMARY}


def load(name):
    return json.loads((ROOT / "reports" / name).read_text())


T, V, A, E = load("test_results.json"), load("metrics.json"), load("audit_results.json"), load("eda_results.json")
RUN = {"selected_run": "lgbm_s3_leaves255", "restricted_run": "lgbm_restricted_matched", "baseline_run": "logreg_unweighted"}


def pct(x):
    return f"{100 * x:.1f}%"


def headline() -> set[str]:
    """Numbers that both documents must show."""
    out = {f"{T['n']:,}", f"{T['prevalence']:.3f}"}
    for k, run in RUN.items():
        m = T["models"][k]
        out |= {f"{m['average_precision']:.3f}", f"{m['roc_auc']:.3f}", f"{V['validation']['models'][run]['validation']['average_precision']:.3f}",
                pct(m["policies"]["10"]["cost_optimal_fp10"]["reduction_vs_approve_all"])}
    p = T["models"]["selected_run"]["policies"]
    o = p["10"]["cost_optimal_fp10"]
    out |= {pct(o["precision"]), pct(o["recall"]), pct(o["flagged"] / T["n"]), pct(p["10"]["precision_80"]["precision"]), pct(p["10"]["precision_50"]["precision"]),
            pct(p["5"]["cost_optimal_fp5"]["reduction_vs_approve_all"]), pct(p["25"]["cost_optimal_fp25"]["reduction_vs_approve_all"])}
    return out


@pytest.mark.parametrize("doc", DOCS)
def test_headline_numbers_match_saved_results(doc):
    assert not {x for x in headline() if x not in DOCS[doc]}


def test_readme_policy_table_statistics_and_intervals_match():
    m = T["models"]["selected_run"]
    for r in (m["policies"]["10"][n] for n in ("default_0.5", "precision_80", "precision_50", "cost_optimal_fp10")):
        assert f"{pct(r['precision'])} | {pct(r['recall'])} | {r['tp']:,} | {r['fp']:,} | {r['total_cost']:,.0f}" in README
    for k in RUN:
        lo, hi = T["bootstrap"]["average_precision"]["ap_ci95"][k]
        assert f"{lo:.3f}–{hi:.3f}" in README
        lo, hi = T["bootstrap"]["cost_reduction"]["10"]["vs_approve_all"][k]
        assert f"{100 * lo:.1f}–{100 * hi:.1f}%" in README
    a, i = E["amount"], E["identity"]
    for x in (f"{a['product_stratified_delta']['cliffs_delta']:.2f}", f"{a['mann_whitney']['p_value']:.2f}", f"{i['crude']['or']:.2f}", f"{i['product_adjusted']['or']:.2f}",
              f"{E['categorical']['card4']['cramers_v']:.3f}", f"{E['categorical']['ProductCD']['cramers_v']:.3f}", f"{E['time']['ci_width_ratio']:.1f} times"):
        assert x in README, x


@pytest.mark.parametrize("doc", DOCS)
def test_required_disclosures_are_present(doc):
    text = DOCS[doc].lower()
    for phrase in ("simulated", "proven free of leakage", "cause is not established", "precision targets were missed", "post-hoc", "not met"):
        assert phrase in text, phrase
    assert not re.search(r"production[- ]ready|deployed in production|saved \$|actual savings|leakage[- ]free", text)


def test_audit_keeps_the_original_failed_criterion():
    failed = [n for c in A["checks"].values() for n, r in c.items() if not r["pass"]]
    assert len(failed) == 1 and failed[0].startswith("At most 0.1% of test rows")
    assert max(abs(x) for x in A["post_hoc_sensitivity"]["ap_change"].values()) < 0.0004


def test_links_and_figures_in_documents_exist():
    for f in [ROOT / "README.md", *(ROOT / "reports").glob("*.md")]:
        for link in re.findall(r"\]\((?!https?://|#)([^)]+)\)", f.read_text()):
            assert (f.parent / link).exists(), f"{f.name}: {link}"
