"""Phase 0: verify dataset availability, provenance, schema, join and resource feasibility.

Writes reports/data_manifest.json. Reports only the overall label count/prevalence;
no per-period or per-feature label statistics are computed here.

Usage: python -m scripts.verify_data
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import ROOT, load_config, path, set_runtime
from src.data import join_transactions_identity, read_csv


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_info(p) -> dict:
    st = p.stat()
    rel = p.relative_to(ROOT) if p.is_relative_to(ROOT) else p
    return {"path": str(rel), "bytes": st.st_size,
            "modified_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(),
            "sha256": sha256(p)}


def resources() -> dict:
    import subprocess
    mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
    vers = {}
    for m in ("pandas", "numpy", "sklearn", "lightgbm", "scipy", "pyarrow"):
        vers[m] = __import__(m).__version__
    return {"platform": platform.platform(), "machine": platform.machine(),
            "cpu_count": os.cpu_count(), "ram_gb": round(mem / 2**30, 1),
            "disk_free_gb": round(shutil.disk_usage(ROOT).free / 2**30, 1),
            "python": sys.version.split()[0], "packages": vers}


def main() -> None:
    cfg = load_config()
    set_runtime(cfg)
    d = cfg["data"]
    tp, ip = path(cfg, "transaction"), path(cfg, "identity")
    missing = [str(p) for p in (tp, ip) if not p.exists()]
    if missing:
        sys.exit(f"Missing raw files: {missing}. See README 'Data access'.")

    t0 = time.perf_counter()
    trans = read_csv(tp)
    ident = read_csv(ip)
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    df = join_transactions_identity(trans, ident)
    join_s = time.perf_counter() - t0

    tgt, tcol, acol, idc = d["target_col"], d["time_col"], d["amount_col"], d["id_col"]
    y = df[tgt]
    amt = df[acol]
    dt = df[tcol]
    feature_cols = [c for c in df.columns if c not in {idc, tgt}]
    cat_cols = [c for c in d["categorical_cols"] if c in df.columns]
    obj_cols = df.select_dtypes(exclude="number").columns.tolist()

    m = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provenance": {"source": d["source"], "source_url": d["source_url"],
                       "license_note": d["license_note"],
                       "files": [file_info(tp), file_info(ip)]},
        "resources": resources(),
        "timing_s": {"load_csv": round(load_s, 1), "join": round(join_s, 2)},
        "transaction_table": {"rows": len(trans), "cols": trans.shape[1]},
        "identity_table": {"rows": len(ident), "cols": ident.shape[1]},
        "join": {"type": "left, one-to-one on TransactionID",
                 "rows": len(df), "cols": df.shape[1],
                 "transactions_with_identity": int(df["has_identity"].sum()),
                 "identity_coverage": round(float(df["has_identity"].mean()), 4),
                 "row_count_preserved": len(df) == len(trans),
                 "duplicate_ids": int(df[idc].duplicated().sum())},
        "key_columns": {
            "id": idc, "target": tgt, "time": tcol, "amount": acol,
            "target_values": sorted(int(v) for v in y.dropna().unique()),
            "target_missing": int(y.isna().sum()),
            "fraud_count_all_labeled": int(y.sum()),
            "fraud_prevalence_all_labeled": round(float(y.mean()), 5),
            "time_min": int(dt.min()), "time_max": int(dt.max()),
            "time_span_days": round(float((dt.max() - dt.min()) / 86400), 1),
            "time_missing": int(dt.isna().sum()),
            "time_sorted_in_file": bool(dt.is_monotonic_increasing),
            "rows_sharing_a_timestamp": int(dt.duplicated(keep=False).sum()),
            "amount_missing": int(amt.isna().sum()),
            "amount_nonpositive": int((amt <= 0).sum()),
            "amount_min": float(amt.min()), "amount_max": float(amt.max()),
        },
        "schema": {
            "n_feature_columns": len(feature_cols),
            "n_numeric": int(df[feature_cols].select_dtypes("number").shape[1]),
            "n_non_numeric": len(obj_cols),
            "non_numeric_cols": obj_cols,
            "n_declared_categorical": len(cat_cols),
            "declared_categorical_cols_missing_from_data":
                [c for c in d["categorical_cols"] if c not in df.columns],
        },
        "memory": {"joined_dataframe_gb": round(df.memory_usage(deep=True).sum() / 2**30, 2)},
    }
    out = ROOT / "reports" / "data_manifest.json"
    out.write_text(json.dumps(m, indent=2))

    # Cache the joined table for later phases.
    cache = path(cfg, "joined")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    m_cache = round(cache.stat().st_size / 2**20, 1)
    print(json.dumps({k: m[k] for k in ("transaction_table", "identity_table", "join",
                                        "key_columns", "memory", "timing_s")}, indent=2))
    print(f"schema: {m['schema']['n_feature_columns']} feature cols, "
          f"{m['schema']['n_non_numeric']} non-numeric; parquet cache {m_cache} MiB")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
