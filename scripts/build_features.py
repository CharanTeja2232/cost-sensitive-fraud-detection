"""Phase 2: fit preprocessing on training data, apply it to validation, and measure the cost.

Each model x feature-set combination runs in its own process (two at a time) so that peak
memory is measured separately. Test features are not built and no model is scored.
Writes reports/preprocessing_summary.json and artifacts/preprocess_*.joblib.
Usage: python -m scripts.build_features
"""
from __future__ import annotations

import json
import resource
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from src.config import ROOT, load_config, path, set_runtime
from src.data import load_manifest, load_split
from src.features import make_preprocessor


def mib(x) -> float:
    b = x.data.nbytes + x.indices.nbytes + x.indptr.nbytes if sparse.issparse(x) else x.memory_usage(index=False).sum()
    return round(b / 2**20, 1)


def peak_gib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2)  # bytes on macOS


def run(combo: tuple[str, str]) -> dict:
    model, fs = combo
    cfg = load_config()
    set_runtime(cfg)
    label = cfg["data"]["target_col"]
    train = load_split(cfg, "train").drop(columns=label)
    loaded_peak = peak_gib()
    p = make_preprocessor(model, cfg, fs)
    t = time.perf_counter()
    Z = p.fit_transform(train)
    fit_s = time.perf_counter() - t
    out_mib, shape, nnz = mib(Z), Z.shape, Z.nnz if sparse.issparse(Z) else None
    finite = bool(np.isfinite(Z.data).all()) if nnz else None
    del train, Z

    state = joblib.hash(p)
    valid = load_split(cfg, "valid").drop(columns=label)
    t = time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        V = p.transform(valid)
    valid_s = time.perf_counter() - t
    res = {"model": model, "feature_set": fs, "train_shape": list(shape), "valid_shape": list(V.shape),
           "raw_numeric": len(p[0].raw_numeric_), "categorical": len(p[0].categorical_),
           "engineered": p[0].engineered_, "dropped_constant": p[0].dropped_constant_,
           "fit_transform_train_s": round(fit_s, 1), "transform_valid_s": round(valid_s, 2),
           "train_matrix_mib": out_mib, "peak_process_gib": peak_gib(), "peak_before_preprocessing_gib": loaded_peak,
           "state_unchanged_by_validation": joblib.hash(p) == state,
           "unseen_code_warnings": sum("unknown categories" in str(x.message) for x in w)}
    if nnz:
        blocks = {n: s.stop - s.start for n, s in p[1].output_indices_.items() if n != "remainder"}
        res |= {"output_blocks": blocks, "nonzero_share": round(nnz / np.prod(shape), 4), "all_finite": finite,
                "dense_equivalent_mib": round(np.prod(shape) * 4 / 2**20, 1)}
    else:
        codes = V[p[0].categorical_]
        res["valid_share_rare_or_unseen"] = {
            c: round(float((codes[c] == 2).mean()), 4) for c in ("card1", "card2", "addr1", "DeviceInfo", "id_31", "ProductCD")}
        res["valid_share_unseen_card1"] = round(float((~valid.card1.isin(p[0].freq_["card1"].index)).mean()), 4) if fs == "engineered" else None
    joblib.dump(p, ROOT / "artifacts" / f"preprocess_{model}_{fs}.joblib", compress=3)
    return res


def check_labels(cfg: dict) -> dict:
    """Labels in each split must equal the raw CSV. Test prevalence is deliberately not reported."""
    d, m = cfg["data"], load_manifest()
    raw = pd.read_csv(path(cfg, "transaction"), usecols=[d["id_col"], d["target_col"]], engine="pyarrow").set_index(d["id_col"])[d["target_col"]]
    out = {}
    for s in ("train", "valid", "test"):
        x = load_split(cfg, s, columns=[d["target_col"]])
        out[s] = {"rows": len(x), "matches_raw_csv": bool((x[d["target_col"]].to_numpy() == raw.loc[x[d["id_col"]]].to_numpy()).all()),
                  "both_classes_present": x[d["target_col"]].nunique() == 2}
        if s != "test":
            out[s]["fraud"], out[s]["prevalence"] = int(x[d["target_col"]].sum()), round(float(x[d["target_col"]].mean()), 5)
    assert sum(v["rows"] for v in out.values()) == m["total_rows"] == len(raw)
    return out


def main() -> None:
    t = time.perf_counter()
    combos = [("logreg", "raw"), ("lightgbm", "raw"), ("logreg", "engineered"), ("lightgbm", "engineered")]
    with ProcessPoolExecutor(max_workers=2, max_tasks_per_child=1) as ex:
        runs = list(ex.map(run, combos))
    res = {"note": "Fitted on training rows only. No model was scored and no test features were built.",
           "splits": check_labels(load_config()), "runs": runs, "total_s": round(time.perf_counter() - t, 1)}
    (ROOT / "reports" / "preprocessing_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
