"""Raw data loading and transaction/identity join with explicit cardinality checks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ID = "TransactionID"
# Kept in float64 / int64: used for costs, ordering and joins.
EXACT_COLS = {"TransactionID", "TransactionDT", "TransactionAmt", "isFraud"}


def read_csv(path: str | Path) -> pd.DataFrame:
    """Read a raw CSV and downcast float64 features to float32 to save memory."""
    df = pd.read_csv(path, engine="pyarrow")
    floats = [c for c in df.select_dtypes("float64").columns if c not in EXACT_COLS]
    return df.astype({c: np.float32 for c in floats}).copy()  # copy() de-fragments


def join_transactions_identity(trans: pd.DataFrame, ident: pd.DataFrame) -> pd.DataFrame:
    """Left-join identity onto transactions (one-to-one), keeping transactions without identity.

    Raises ValueError if either key is duplicated, if identity rows have no matching
    transaction, or if the join changes the transaction row count.
    Adds `has_identity` (1 if an identity record exists, else 0).
    """
    for name, df in (("transaction", trans), ("identity", ident)):
        if df[ID].isna().any():
            raise ValueError(f"{name} table has missing {ID}")
        dup = int(df[ID].duplicated().sum())
        if dup:
            raise ValueError(f"{name} table has {dup} duplicated {ID} values")

    orphans = int((~ident[ID].isin(trans[ID])).sum())
    if orphans:
        raise ValueError(f"{orphans} identity rows have no matching transaction")

    overlap = (set(trans.columns) & set(ident.columns)) - {ID}
    if overlap:
        raise ValueError(f"unexpected shared columns: {sorted(overlap)}")

    out = trans.merge(ident, on=ID, how="left", validate="one_to_one", indicator=True)
    if len(out) != len(trans):
        raise ValueError(f"join changed row count: {len(trans)} -> {len(out)}")
    out["has_identity"] = (out.pop("_merge") == "both").astype(np.int8)
    return out


def load_joined(cfg: dict, use_cache: bool = True) -> pd.DataFrame:
    """Load the joined labeled dataset, building a parquet cache on first use."""
    from src.config import path

    cache = path(cfg, "joined")
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    df = join_transactions_identity(read_csv(path(cfg, "transaction")),
                                    read_csv(path(cfg, "identity")))
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


# --- Chronological split -----------------------------------------------------

def split_boundaries(dt: pd.Series, train_frac: float, valid_frac: float) -> tuple[int, int]:
    """Return (valid_start, test_start) times for a chronological split.

    Each target row position is moved forward to the next change in `dt`, so rows
    sharing a timestamp always land in the same split. Uses timestamps only, never labels.
    """
    t = np.sort(dt.to_numpy())

    def boundary(frac: float) -> int:
        pos = round(len(t) * frac)
        end = int(np.searchsorted(t, t[pos - 1], side="right"))  # first row after the tie block
        if end >= len(t):
            raise ValueError("split boundary falls past the last timestamp")
        return int(t[end])

    valid_start, test_start = boundary(train_frac), boundary(train_frac + valid_frac)
    if not valid_start < test_start:
        raise ValueError("validation period is empty")
    return valid_start, test_start


def assign_split(dt: pd.Series, valid_start: int, test_start: int) -> pd.Series:
    """Label rows train / valid / test: train < valid_start <= valid < test_start <= test."""
    return pd.Series(np.select([dt < valid_start, dt < test_start], ["train", "valid"], "test"),
                     index=dt.index, name="split")


def id_hash(ids: pd.Series) -> str:
    """Order-independent SHA-256 of a set of transaction IDs, to detect split changes."""
    return hashlib.sha256(np.sort(ids.to_numpy(dtype=np.int64)).tobytes()).hexdigest()


def load_manifest() -> dict:
    from src.config import ROOT
    return json.loads((ROOT / "reports" / "split_manifest.json").read_text())


def load_split(cfg: dict, name: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Load one split using the locked manifest, sorted by time then ID.

    Filtering happens inside the parquet read, so other periods are never returned.
    The row count and ID hash are checked against the manifest.
    """
    from src.config import path

    d, m = cfg["data"], load_manifest()
    t, (vs, ts) = d["time_col"], (m["valid_start"], m["test_start"])
    flt = {"train": [(t, "<", vs)],
           "valid": [(t, ">=", vs), (t, "<", ts)],
           "test": [(t, ">=", ts)]}[name]
    if columns is not None:
        columns = list(dict.fromkeys([d["id_col"], t, *columns]))
    df = pd.read_parquet(path(cfg, "joined"), filters=flt, columns=columns)
    exp = m["splits"][name]
    if len(df) != exp["rows"] or id_hash(df[d["id_col"]]) != exp["id_sha256"]:
        raise ValueError(f"{name} split does not match the locked manifest")
    return df.sort_values([t, d["id_col"]], ignore_index=True)
