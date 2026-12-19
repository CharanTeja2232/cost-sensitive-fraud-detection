"""Chronological split tests: synthetic fixtures, plus checks on the locked manifest."""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import ROOT, load_config, path
from src.data import assign_split, id_hash, load_manifest, load_split, split_boundaries


def test_boundaries_hand_example():
    dt = pd.Series(range(100))
    assert split_boundaries(dt, 0.70, 0.15) == (70, 85)


def test_ties_never_straddle_a_boundary_and_order_holds():
    # 20 rows; the 70% position (row 14) falls inside a block of equal timestamps.
    dt = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11, 11, 11, 11, 11, 12, 13, 14, 15])
    vs, ts = split_boundaries(dt, 0.70, 0.15)
    s = assign_split(dt, vs, ts)
    assert vs == 12 and (s[dt == 11] == "train").all()
    assert dt.groupby(s).agg(["min", "max"]).loc["train", "max"] < dt[s == "valid"].min()
    assert dt[s == "valid"].max() < dt[s == "test"].min()


def test_split_independent_of_row_order():
    rng = np.random.default_rng(0)
    dt = pd.Series(rng.integers(0, 500, 2000))
    assert split_boundaries(dt, .7, .15) == split_boundaries(dt.sample(frac=1, random_state=1), .7, .15)


def test_id_hash_ignores_order_but_detects_changes():
    a = pd.Series([3, 1, 2])
    assert id_hash(a) == id_hash(pd.Series([1, 2, 3])) != id_hash(pd.Series([1, 2, 4]))


@pytest.mark.skipif(not path(load_config(), "joined").exists(), reason="real data not available")
def test_locked_splits_are_disjoint_chronological_and_complete():
    cfg, m = load_config(), load_manifest()
    parts = {k: load_split(cfg, k, columns=[]) for k in ("train", "valid", "test")}
    ids = [set(p["TransactionID"]) for p in parts.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert sum(map(len, ids)) == m["total_rows"]
    t = {k: p["TransactionDT"] for k, p in parts.items()}
    assert t["train"].max() < t["valid"].min() and t["valid"].max() < t["test"].min()


def test_eda_results_cover_the_training_period_only():
    r, m = json.loads((ROOT / "reports" / "eda_results.json").read_text()), load_manifest()
    train = m["splits"]["train"]
    assert r["data_quality"]["rows"] == r["time"]["n"] == train["rows"]
    assert r["time_range"] == [train["time_min"], train["time_max"]]
    assert r["time_range"][1] < m["valid_start"]


def test_split_manifest_contains_no_label_information():
    text = (ROOT / "reports" / "split_manifest.json").read_text()
    assert "fraud" not in text.lower() and "prevalence" not in text.lower()
