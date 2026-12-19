"""Raw data loading and transaction/identity join with explicit cardinality checks."""
from __future__ import annotations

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
