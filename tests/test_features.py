"""Feature building and preprocessing: correctness, missing/unseen handling, and leakage guards."""
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from src.config import ROOT, load_config, path
from src.data import load_manifest, load_split
from src.features import MISSING, NO_RECORD, RARE, MissingBlockFlags, SkewedLog, make_preprocessor, signed_log

CFG = {
    "data": {"id_col": "TransactionID", "target_col": "isFraud", "time_col": "TransactionDT",
             "amount_col": "TransactionAmt",
             "categorical_cols": ["ProductCD", "card1", "R_emaildomain", "DeviceType", "id_12"]},
    "features": {"min_category_count": 5, "frequency_cols": ["card1", "R_emaildomain"],
                 "feature_sets": {"raw": {"engineered": False}, "engineered": {"engineered": True}}},
}
COMBOS = [(m, f) for m in ("lightgbm", "logreg") for f in ("raw", "engineered")]


def make_data(n, seed, start, products=("W", "C", "H")):
    rng = np.random.default_rng(seed)
    rec = rng.random(n) < 0.5
    df = pd.DataFrame({
        "TransactionID": np.arange(n) + start, "isFraud": rng.integers(0, 2, n),
        "TransactionDT": np.sort(rng.integers(start * 1000, start * 1000 + 900_000, n)),
        "TransactionAmt": rng.gamma(2, 40, n).round(2) + 1, "ProductCD": rng.choice(products, n),
        "card1": rng.integers(1000, 1012, n), "R_emaildomain": rng.choice(["a.com", "b.com", None], n),
        "C1": rng.poisson(1, n).astype(float), "V1": np.where(rng.random(n) < .3, np.nan, rng.random(n)),
        "V107": 1.0,
        "id_01": np.where(rec, rng.integers(-9, 0, n), np.nan),
        "id_02": np.where(rec & (rng.random(n) < .8), rng.random(n), np.nan),
        "id_12": np.where(rec, "Found", None), "DeviceType": np.where(rec & (rng.random(n) < .8), "mobile", None),
        "has_identity": rec.astype(np.int8)})
    df["V2"] = df["V1"] * 2  # goes missing together with V1
    return df


@pytest.fixture(scope="module")
def train():
    return make_data(600, 0, 100)


@pytest.fixture(scope="module")
def later():
    """A later period whose values would visibly shift every statistic if they leaked into fit."""
    df = make_data(300, 1, 5000, products=("W", "NEW"))
    df["TransactionAmt"] *= 1000
    df["C1"] += 500
    df["card1"] = 999_999
    df["R_emaildomain"] = "unseen.com"
    return df


def dense(x):
    return x.toarray() if sparse.issparse(x) else x.to_numpy()


# --- Feature values -----------------------------------------------------------

def test_product_medians_come_from_training_with_global_fallback(train, later):
    b = make_preprocessor("lightgbm", CFG, "engineered").fit(train)[0]
    for p in ("W", "C", "H"):
        assert b.product_median_[p] == np.median(train.TransactionAmt[train.ProductCD == p])
    assert b.global_median_ == np.median(train.TransactionAmt) and "NEW" not in b.product_median_
    row = later[later.ProductCD == "NEW"].head(2).copy()
    row.iloc[1, row.columns.get_loc("ProductCD")] = None  # missing product uses the same fallback
    got = b.transform(row)["amt_vs_product_log_ratio"]
    assert got.to_numpy() == pytest.approx(np.log(row.TransactionAmt / b.global_median_).to_numpy(), rel=1e-5)


def test_no_identity_record_differs_from_blank_field(train):
    rows = train[train.has_identity == 1].head(1)
    rows = pd.concat([rows] * 2, ignore_index=True)
    ident = ["id_01", "id_02", "id_12", "DeviceType"]
    rows.loc[0, ["id_02", "DeviceType"]] = None             # record exists, two fields blank
    rows.loc[1, ident] = None                               # no record at all
    rows.loc[1, "has_identity"] = 0
    rows.loc[0, "id_01"], rows.loc[0, "id_12"] = -5.0, "Found"
    out = make_preprocessor("lightgbm", CFG, "engineered").fit(train).transform(rows)
    assert out["DeviceType"].tolist() == [MISSING, NO_RECORD]
    assert out["has_identity"].tolist() == [1, 0]
    assert out["id_fields_missing"].iloc[0] == 2 and np.isnan(out["id_fields_missing"].iloc[1])
    flags = MissingBlockFlags(min_count=5).fit(
        make_preprocessor("lightgbm", CFG, "engineered").fit_transform(train).select_dtypes("float32"))
    names = list(flags.get_feature_names_out())
    f = flags.transform(out.select_dtypes("float32")).toarray()
    assert "missing:id_02" in names and "missing:id_01" not in names
    assert f[:, names.index("missing:id_02")].tolist() == [1, 0]
    assert "missing:V1(+1)" in names                        # V1 and V2 share one flag


def test_linear_encoding_has_no_duplicate_no_record_columns(train):
    p = make_preprocessor("logreg", CFG, "engineered").fit(train)
    names = p[1].get_feature_names_out()
    assert not [n for n in names if n.startswith("cat_id__") and n.endswith(f"_{NO_RECORD}")]
    no_record = p.transform(train[train.has_identity == 0]).toarray()
    assert (no_record[:, [n.startswith("cat_id__") for n in names]] == 0).all()


def test_relative_hour_and_frequency_values(train):
    p = make_preprocessor("lightgbm", CFG, "engineered").fit(train)
    row = train.head(3).copy()
    row["TransactionDT"] = [86400, 86400 + 5 * 3600 + 59, 3 * 86400 - 1]
    row["card1"] = [1003, 777, 1003]                        # 777 never appears in training
    out = p.transform(row)
    assert out["relative_hour"].tolist() == [0, 5, 23]
    n = np.log1p((train.card1 == 1003).sum())
    assert out["card1_log_count"].to_numpy() == pytest.approx([n, 0, n], rel=1e-6)


# --- Unseen and missing inputs at prediction time --------------------------------

@pytest.mark.parametrize("model,fs", COMBOS)
def test_unseen_and_missing_inputs_give_finite_predictions(train, later, model, fs):
    p = make_preprocessor(model, CFG, fs)
    Z = p.fit_transform(train)
    worst = later.head(2).copy()
    worst.loc[worst.index[1], ["ProductCD", "R_emaildomain", "C1", "V1", "V2"]] = None  # everything missing
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                     # sklearn notes that unseen codes become zeros
        z = p.transform(worst)
    if model == "lightgbm":
        assert z["card1"].tolist() == [RARE, RARE] and z["R_emaildomain"].tolist() == [RARE, MISSING]
        clf = lgb.LGBMClassifier(n_estimators=5, verbose=-1, n_jobs=1)
        pred = clf.fit(Z, train.isFraud, categorical_feature=p[0].categorical_).predict_proba(z)
    else:
        assert sparse.isspmatrix_csr(z) and z.dtype == np.float32 and np.isfinite(z.data).all()
        pred = LogisticRegression(max_iter=200).fit(Z, train.isFraud).predict_proba(z)
    assert np.isfinite(pred).all() and z.shape[1] == Z.shape[1]


def test_missing_input_column_raises(train):
    p = make_preprocessor("lightgbm", CFG, "engineered").fit(train)
    with pytest.raises(ValueError, match="missing input columns"):
        p.transform(train.drop(columns="C1"))


# --- Leakage guards --------------------------------------------------------------

@pytest.mark.parametrize("model,fs", COMBOS)
def test_transforming_later_data_never_changes_fitted_state(train, later, model, fs):
    p = make_preprocessor(model, CFG, fs).fit(train)
    state, out = joblib.hash(p), dense(p.transform(train))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p.transform(later)
    assert joblib.hash(p) == state
    np.testing.assert_array_equal(dense(p.transform(train)), out)
    # Power check: the same comparison does detect later rows if they are allowed into fit.
    assert joblib.hash(make_preprocessor(model, CFG, fs).fit(pd.concat([train, later]))) != state


@pytest.mark.parametrize("model,fs", COMBOS)
def test_each_row_is_transformed_independently(train, later, model, fs):
    p = make_preprocessor(model, CFG, fs).fit(train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        whole = dense(p.transform(later.head(20)))
        single = np.vstack([dense(p.transform(later.iloc[[i]])) for i in range(20)])
    np.testing.assert_array_equal(whole, single)


@pytest.mark.parametrize("model,fs", COMBOS)
def test_label_is_never_used(train, model, fs):
    a = make_preprocessor(model, CFG, fs).fit(train)
    b = make_preprocessor(model, CFG, fs).fit(train.assign(isFraud=1 - train.isFraud))
    c = make_preprocessor(model, CFG, fs).fit(train.drop(columns="isFraud"))
    assert joblib.hash(a) == joblib.hash(b) == joblib.hash(c)
    np.testing.assert_array_equal(dense(a.transform(train)), dense(c.transform(train.drop(columns="isFraud"))))


def test_linear_statistics_match_training_only_calculation(train):
    p = make_preprocessor("logreg", CFG, "raw").fit(train)
    num = p[1].named_transformers_["num"]
    i = p[0].raw_numeric_.index("V1")
    assert "V1" not in num["log"].log_columns_ and "TransactionAmt" not in num["log"].log_columns_  # mild skew
    assert num["impute"].statistics_[i] == pytest.approx(train.V1.median(), rel=1e-5)
    assert num["scale"].scale_[i] == pytest.approx(train.V1.fillna(train.V1.median()).std(ddof=0), rel=1e-4)


def test_log_is_applied_only_where_it_reduces_skew():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"heavy": np.exp(rng.normal(3, 1.5, 5000)), "symmetric": rng.normal(10, 1, 5000),
                      "negative_tail": -np.exp(rng.normal(2, 1.5, 5000)),
                      "left_skewed": 8 - np.minimum(rng.exponential(.7, 5000), 7.5)})  # log would worsen this one
    x.iloc[0] = [0.0, np.nan, 0.0, 8.0]
    t = SkewedLog().fit(x)
    assert t.log_columns_ == ["heavy", "negative_tail"]
    out = t.transform(x)
    assert out["heavy"].iloc[0] == 0 and out["negative_tail"].iloc[0] == 0 and np.isnan(out["symmetric"].iloc[0])
    pd.testing.assert_series_equal(out["left_skewed"], x["left_skewed"])
    assert (out["negative_tail"].rank() == x["negative_tail"].rank()).all()  # order is preserved
    assert signed_log(np.array([-np.e + 1, 0.0, np.e - 1])) == pytest.approx([-1, 0, 1])


def test_restricted_set_drops_only_the_named_families(train):
    cfg = {**CFG, "features": {**CFG["features"], "feature_sets": {"restricted": {"engineered": True, "exclude_families": ["C", "D", "V"]}}}}
    full = make_preprocessor("lightgbm", CFG, "engineered").fit(train)[0].get_feature_names_out()
    small = make_preprocessor("lightgbm", cfg, "restricted").fit(train)[0].get_feature_names_out()
    assert set(full) - set(small) == {"C1", "V1", "V2"} and "DeviceType" in small


def test_raw_and_engineered_sets_differ_only_as_intended(train):
    raw = make_preprocessor("lightgbm", CFG, "raw").fit(train)
    eng = make_preprocessor("lightgbm", CFG, "engineered").fit(train)
    r, e = raw.transform(train), eng.transform(train)
    for out in (r, e):
        assert not {"isFraud", "TransactionID", "TransactionDT", "V107"} & set(out)
    assert list(e.columns) == list(r.columns) + eng[0].engineered_
    for c in r:
        same = r[c].equals(e[c])
        assert same or c in ("DeviceType", "id_12")         # engineered set separates "no record" here
    assert NO_RECORD not in r[["DeviceType", "id_12"]].to_numpy()


@pytest.mark.parametrize("model,fs", COMBOS)
def test_saved_preprocessor_reproduces_output(train, later, model, fs, tmp_path):
    p = make_preprocessor(model, CFG, fs).fit(train)
    joblib.dump(p, tmp_path / "p.joblib")
    q = joblib.load(tmp_path / "p.joblib")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.testing.assert_array_equal(dense(p.transform(later)), dense(q.transform(later)))


ART = ROOT / "artifacts" / "preprocess_lightgbm_engineered.joblib"


@pytest.mark.skipif(not (ART.exists() and path(load_config(), "joined").exists()), reason="real artifacts not available")
def test_saved_real_preprocessor_was_fitted_on_the_training_period_only():
    b, m = joblib.load(ART)[0], load_manifest()
    tr = m["splits"]["train"]
    assert b.n_fit_rows_ == tr["rows"] and b.fit_time_range_ == (tr["time_min"], tr["time_max"])
    assert b.fit_time_range_[1] < m["valid_start"]
    raw = load_split(load_config(), "train", columns=["TransactionAmt", "ProductCD", "card1"])
    assert b.product_median_ == raw.groupby("ProductCD").TransactionAmt.median().to_dict()
    assert b.freq_["card1"].sum() == tr["rows"]


def test_no_frequency_set_removes_only_the_count_features(train):
    cfg = {**CFG, "features": {**CFG["features"], "feature_sets": {"nf": {"engineered": True, "frequency_cols": []}}}}
    full = make_preprocessor("lightgbm", CFG, "engineered").fit_transform(train)
    small = make_preprocessor("lightgbm", cfg, "nf").fit_transform(train)
    assert set(full) - set(small) == {"card1_log_count", "R_emaildomain_log_count"}
    pd.testing.assert_frame_equal(full[small.columns], small)
