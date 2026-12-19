"""Leakage-safe feature building and model-specific preprocessing.

Everything learned here (category vocabularies, product medians, frequency counts, medians for
imputation, scales, missing-value blocks) is learned in `fit`, which must only see training rows.
`transform` is row-wise: a row's output never depends on the other rows passed with it.
The label is never read.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Integer codes shared by every categorical column; real categories start at 3.
NO_RECORD, MISSING, RARE = 0, 1, 2
FREQ_SUFFIX = "_log_count"
ENGINEERED_NUMERIC = ["amt_vs_product_log_ratio", "has_identity", "id_fields_missing"]  # + frequency columns
HOUR = "relative_hour"


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Turn joined transactions into model inputs: float32 numerics and int32 category codes.

    Category codes: 0 = no identity record (identity columns, engineered set only), 1 = missing,
    2 = rare in training or never seen in training, 3+ = known category.
    `exclude_families` removes whole numbered families, e.g. ["C", "D", "V"] drops C1..C14 etc.
    """

    def __init__(self, data_cfg: dict, feature_cfg: dict, engineered: bool = True,
                 exclude_families: list[str] | None = None):
        self.data_cfg = data_cfg
        self.feature_cfg = feature_cfg
        self.engineered = engineered
        self.exclude_families = exclude_families

    def fit(self, X: pd.DataFrame, y=None):
        d, f = self.data_cfg, self.feature_cfg
        excluded = {d["id_col"], d["target_col"], d["time_col"], "has_identity"}
        self.categorical_ = [c for c in d["categorical_cols"] if c in X]
        self.identity_cols_ = [c for c in X if is_identity_col(c)]
        family = re.compile(rf"({'|'.join(self.exclude_families or ['(?!)'])})\d+")
        numeric = [c for c in X.select_dtypes("number")
                   if c not in excluded and c not in self.categorical_ and not family.fullmatch(c)]
        self.dropped_constant_ = [c for c in numeric if X[c].nunique() <= 1]
        self.raw_numeric_ = [c for c in numeric if c not in self.dropped_constant_]

        self.vocab_ = {}
        for c in self.categorical_:
            n = X[c].value_counts()
            self.vocab_[c] = pd.Index(n[n >= f["min_category_count"]].index)

        if self.engineered:
            amount = X[d["amount_col"]]
            self.product_median_ = amount.groupby(X["ProductCD"]).median().to_dict()
            self.global_median_ = float(amount.median())  # fallback for unseen or missing products
            self.freq_ = {c: X[c].value_counts() for c in f["frequency_cols"]}

        self.n_fit_rows_ = len(X)
        self.fit_time_range_ = (int(X[d["time_col"]].min()), int(X[d["time_col"]].max()))
        return self

    @property
    def engineered_(self) -> list[str]:
        if not self.engineered:
            return []
        return [*ENGINEERED_NUMERIC, *(c + FREQ_SUFFIX for c in self.feature_cfg["frequency_cols"]), HOUR]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.raw_numeric_ + self.categorical_ + self.engineered_)

    def _codes(self, X: pd.DataFrame, c: str) -> np.ndarray:
        pos = self.vocab_[c].get_indexer(X[c])
        codes = np.where(pos >= 0, pos + 3, RARE)
        codes[X[c].isna().to_numpy()] = MISSING
        if self.engineered and c in self.identity_cols_:
            codes[X["has_identity"].to_numpy() == 0] = NO_RECORD
        return codes.astype(np.int32)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        d = self.data_cfg
        need = [*self.raw_numeric_, *self.categorical_, *([d["time_col"], "has_identity"] if self.engineered else [])]
        absent = [c for c in need if c not in X]
        if absent:
            raise ValueError(f"missing input columns: {absent[:5]}{'...' if len(absent) > 5 else ''}")

        out = {c: X[c].to_numpy(dtype=np.float32, na_value=np.nan) for c in self.raw_numeric_}
        out |= {c: self._codes(X, c) for c in self.categorical_}
        if self.engineered:
            record = X["has_identity"].to_numpy() == 1
            amount = X[d["amount_col"]].to_numpy(dtype=float)
            typical = X["ProductCD"].map(self.product_median_).fillna(self.global_median_).to_numpy(dtype=float)
            out["amt_vs_product_log_ratio"] = np.log(np.where(amount > 0, amount, np.nan) / typical)
            out["has_identity"] = record.astype(float)
            blanks = X[self.identity_cols_].isna().sum(axis=1).to_numpy(dtype=float)
            out["id_fields_missing"] = np.where(record, blanks, np.nan)  # not applicable without a record
            for c, counts in self.freq_.items():
                n = pd.Series(counts.reindex(X[c]).to_numpy(dtype=float)).fillna(0.0).to_numpy()  # unseen -> 0
                out[c + FREQ_SUFFIX] = np.where(X[c].isna(), np.nan, np.log1p(n))
            for c in self.engineered_[:-1]:
                out[c] = out[c].astype(np.float32)
            out[HOUR] = ((X[d["time_col"]].to_numpy() // 3600) % 24).astype(np.int32)
        return pd.DataFrame(out, index=X.index)


class MissingBlockFlags(BaseEstimator, TransformerMixin):
    """One sparse 0/1 flag per group of numeric columns that go missing together in training.

    If `has_identity` is present, identity fields are flagged only when a record exists, so
    "no record" (carried by has_identity) and "field blank" stay separate.
    """

    def __init__(self, identity_prefix: str = "id_", min_count: int = 100):
        self.identity_prefix = identity_prefix
        self.min_count = min_count

    def _missing(self, X: pd.DataFrame, c: str) -> np.ndarray:
        m = X[c].isna().to_numpy()
        if c.startswith(self.identity_prefix) and "has_identity" in X:
            m = m & (X["has_identity"].to_numpy() == 1)
        return m

    def fit(self, X: pd.DataFrame, y=None):
        blocks: dict[bytes, list[str]] = {}
        for c in X.columns:
            if c == "has_identity" or c in ENGINEERED_NUMERIC or c.endswith(FREQ_SUFFIX):
                continue
            m = self._missing(X, c)
            if self.min_count <= m.sum() < len(m):
                blocks.setdefault(np.packbits(m).tobytes(), []).append(c)
        self.blocks_ = list(blocks.values())
        return self

    def transform(self, X: pd.DataFrame) -> sparse.csr_matrix:
        cols = [sparse.csc_matrix(self._missing(X, b[0]).astype(np.float32)[:, None]) for b in self.blocks_]
        return sparse.hstack(cols, format="csr", dtype=np.float32) if cols else sparse.csr_matrix((len(X), 0), dtype=np.float32)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array([f"missing:{b[0]}{f'(+{len(b) - 1})' if len(b) > 1 else ''}" for b in self.blocks_], dtype=object)


def signed_log(x):
    """sign(x) * log(1 + |x|): tames heavy tails, keeps zeros at zero and allows negatives."""
    return np.sign(x) * np.log1p(np.abs(x))


class SkewedLog(BaseEstimator, TransformerMixin):
    """Apply the signed log only to columns where it helps, decided on training data.

    A column is logged if its absolute training skewness exceeds `threshold` AND the log lowers
    it. Others (small counts, ranks, already symmetric fields) pass through unchanged.
    """

    def __init__(self, threshold: float = 2.0):
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y=None):
        raw = X.astype(float).skew().abs()
        logged = signed_log(X.astype(float)).skew().abs()
        self.columns_ = list(X.columns)
        self.log_columns_ = list(X.columns[(raw > self.threshold) & (logged < raw)])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X[self.log_columns_] = signed_log(X[self.log_columns_])
        return X

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.columns_, dtype=object)


def _is_engineered(c: str) -> bool:
    return c in ENGINEERED_NUMERIC or c.endswith(FREQ_SUFFIX)


def raw_numeric_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.select_dtypes("float32").columns if not _is_engineered(c)]


def engineered_numeric_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if _is_engineered(c)]


def float_cols(X: pd.DataFrame) -> list[str]:
    return list(X.select_dtypes("float32").columns)


def is_identity_col(c: str) -> bool:
    return c.startswith("id_") or c in ("DeviceType", "DeviceInfo")


def identity_code_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.select_dtypes("int32").columns if is_identity_col(c)]


def other_code_cols(X: pd.DataFrame) -> list[str]:
    """Remaining category codes, plus relative hour (one-hot, so no order or shape is assumed)."""
    return [c for c in X.select_dtypes("int32").columns if not is_identity_col(c)]


def linear_encoder(min_count: int, n_identity_drop: int) -> ColumnTransformer:
    """Sparse encoding for Logistic Regression. No centring, so zeros stay zero.

    n_identity_drop: number of identity columns whose NO_RECORD level is left out of the one-hot
    output (0 for the raw set). It would otherwise repeat has_identity once per column.
    """
    def onehot(drop=None):
        return OneHotEncoder(drop=drop, handle_unknown="ignore", sparse_output=True, dtype=np.float32)

    def scaled(*first):
        return Pipeline([*first, ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                         ("scale", StandardScaler(with_mean=False))])
    return ColumnTransformer([
        ("num", scaled(("log", SkewedLog())), raw_numeric_cols),
        ("eng", scaled(), engineered_numeric_cols),
        ("miss", MissingBlockFlags(min_count=min_count), float_cols),
        ("cat", onehot(), other_code_cols),
        ("cat_id", onehot([NO_RECORD] * n_identity_drop or None), identity_code_cols),
    ], sparse_threshold=1.0)  # 1.0 = always return a sparse matrix


def make_preprocessor(model: str, cfg: dict, feature_set: str) -> Pipeline:
    """Preprocessing for 'lightgbm' (native NaN and integer categories) or 'logreg' (sparse matrix)."""
    f = cfg["features"]
    options = dict(f["feature_sets"][feature_set])
    f = {**f, "frequency_cols": options.pop("frequency_cols", f["frequency_cols"])}  # a set may override these
    steps = [("features", FeatureBuilder(cfg["data"], f, **options))]
    if model == "logreg":
        n_drop = sum(map(is_identity_col, cfg["data"]["categorical_cols"])) if steps[0][1].engineered else 0
        steps.append(("encode", linear_encoder(f["min_category_count"], n_drop)))
    elif model != "lightgbm":
        raise ValueError(f"unknown model: {model}")
    return Pipeline(steps)
