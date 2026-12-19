"""Experiment definitions, test-set isolation, and saved models. Real-artifact checks skip if runs are absent."""
import json
import re

import joblib
import numpy as np
import pytest

from src.config import ROOT, load_config
from src.data import load_manifest, load_split
from src.train import RUNS, fit_lightgbm, fit_logreg, resolve

CFG = load_config()
SEL = CFG["selection"]
needs_runs = pytest.mark.skipif(not (RUNS / f"{SEL['selected_run']}.joblib").exists(), reason="trained runs not available")


def test_ablation_and_weighting_runs_share_hyperparameters():
    r = {n: resolve(CFG, n) for g in CFG["experiments"].values() for n in g}
    for a, b in (("lgbm_unweighted", "lgbm_raw"), ("lgbm_unweighted", "lgbm_restricted"), ("lgbm_unweighted", "lgbm_weighted"),
                 ("lgbm_unweighted", "lgbm_no_frequency"), (SEL["selected_run"], SEL["restricted_run"]), ("logreg_unweighted", "logreg_raw"), ("logreg_unweighted", "logreg_weighted")):
        assert r[a]["params"] == r[b]["params"]
    assert {k: r["lgbm_raw"][k] for k in ("weighted", "model")} == {k: r["lgbm_unweighted"][k] for k in ("weighted", "model")}
    assert len(CFG["experiments"]["search"]) <= 6


@pytest.mark.parametrize("file", ["src/train.py", "scripts/compare_models.py", "src/evaluate.py", "src/features.py"])
def test_phase3_code_never_loads_the_test_split(file):
    used = re.findall(r"load_split\(\s*cfg,\s*[\"'](\w+)[\"']", (ROOT / file).read_text())
    assert set(used) <= {"train", "valid"}


def test_weighting_reaches_both_models():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 3))
    y = (X[:, 0] + rng.normal(0, 1, 3000) > 2).astype(int)
    for name, fit in (("logreg", fit_logreg), ("lgbm", fit_lightgbm)):
        means = {}
        for w in ("unweighted", "weighted"):
            s = resolve(CFG, f"{name}_{w}")
            if name == "lgbm":
                s["params"] = {**s["params"], "n_estimators": 60, "early_stopping_rounds": 60}
            clf, _ = fit(s, CFG, X, y, X, y, [])
            means[w] = clf.predict_proba(X)[:, 1].mean()
        assert means["unweighted"] == pytest.approx(y.mean(), abs=0.03) and means["weighted"] > 1.5 * means["unweighted"]


def test_non_convergence_is_reported():
    rng = np.random.default_rng(0)
    X, s = rng.normal(size=(500, 20)), resolve(CFG, "logreg_unweighted")
    y = (X[:, 0] > 0).astype(int)
    assert fit_logreg({**s, "params": {**s["params"], "max_iter": 2}}, CFG, X, y)[1]["converged"] is False
    assert fit_logreg(s, CFG, X, y)[1]["converged"] is True


@needs_runs
def test_all_runs_scored_the_same_validation_transactions():
    runs = [json.loads(p.read_text()) for p in RUNS.glob("*.json")]
    assert len(runs) >= 8
    assert {r["validation_ids_sha256"] for r in runs} == {load_manifest()["splits"]["valid"]["id_sha256"]}
    assert len({r["validation_labels_sha256"] for r in runs}) == 1


@needs_runs
@pytest.mark.parametrize("run", [SEL["selected_run"], SEL["baseline_run"], SEL["restricted_run"]])
def test_saved_model_reproduces_its_validation_scores(run):
    b, saved = joblib.load(RUNS / f"{run}.joblib"), np.load(RUNS / f"{run}.npy")
    rows = load_split(CFG, "valid").iloc[:500].drop(columns="isFraud")
    again = b["model"].predict_proba(b["preprocessor"].transform(rows))[:, 1]
    assert again == pytest.approx(saved[:500], abs=1e-6)
    assert b["preprocessor"][0].fit_time_range_[1] < load_manifest()["valid_start"]


FROZEN = ROOT / "reports" / "frozen_models.json"


@needs_runs
@pytest.mark.skipif(not FROZEN.exists(), reason="models not frozen yet")
def test_frozen_models_and_settings_are_unchanged():
    from scripts.freeze_models import current
    old, now = json.loads(FROZEN.read_text()), current(CFG)
    assert {k: old[k] for k in now} == now
    a, b = old["models"]["selected_run"], old["models"]["restricted_run"]
    assert a["params"] == b["params"] and a["weighted"] == b["weighted"]
