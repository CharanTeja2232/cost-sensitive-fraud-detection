"""Join integrity tests on small synthetic fixtures (no real data needed)."""
import numpy as np
import pandas as pd
import pytest

from src.data import join_transactions_identity


@pytest.fixture
def trans():
    return pd.DataFrame({"TransactionID": [1, 2, 3, 4],
                         "TransactionDT": [10, 20, 20, 30],
                         "TransactionAmt": [5.0, 7.5, 1.0, 99.0],
                         "isFraud": [0, 1, 0, 0]})


@pytest.fixture
def ident():
    return pd.DataFrame({"TransactionID": [2, 4], "id_01": [-5.0, 0.0],
                         "DeviceType": ["mobile", "desktop"]})


def test_left_join_preserves_transactions_without_identity(trans, ident):
    out = join_transactions_identity(trans, ident)
    assert len(out) == len(trans)
    assert out["TransactionID"].tolist() == [1, 2, 3, 4]
    assert out["has_identity"].tolist() == [0, 1, 0, 1]
    assert out.loc[out.TransactionID == 1, "id_01"].isna().all()
    assert out.loc[out.TransactionID == 4, "DeviceType"].item() == "desktop"
    assert out["isFraud"].tolist() == trans["isFraud"].tolist()


def test_duplicate_transaction_id_rejected(trans, ident):
    with pytest.raises(ValueError, match="duplicated"):
        join_transactions_identity(pd.concat([trans, trans.iloc[[0]]]), ident)


def test_duplicate_identity_id_rejected(trans, ident):
    with pytest.raises(ValueError, match="duplicated"):
        join_transactions_identity(trans, pd.concat([ident, ident.iloc[[0]]]))


def test_orphan_identity_rejected(trans, ident):
    orphan = pd.concat([ident, pd.DataFrame({"TransactionID": [99], "id_01": [1.0],
                                             "DeviceType": ["x"]})])
    with pytest.raises(ValueError, match="no matching transaction"):
        join_transactions_identity(trans, orphan)


def test_missing_key_rejected(trans, ident):
    bad = trans.astype({"TransactionID": float})
    bad.loc[0, "TransactionID"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        join_transactions_identity(bad, ident)
