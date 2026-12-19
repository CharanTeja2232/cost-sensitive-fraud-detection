"""Lock the chronological split. Reads only TransactionID and TransactionDT, never labels.

Refuses to overwrite an existing manifest that differs from the computed split.
Usage: python -m scripts.make_split
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import pandas as pd

from src.config import ROOT, load_config, path
from src.data import assign_split, id_hash, split_boundaries


def main() -> None:
    cfg = load_config()
    d, s = cfg["data"], cfg["split"]
    idc, tc = d["id_col"], d["time_col"]
    df = pd.read_parquet(path(cfg, "joined"), columns=[idc, tc])
    vs, ts = split_boundaries(df[tc], s["train_frac"], s["valid_frac"])
    split = assign_split(df[tc], vs, ts)

    splits = {}
    for name in ("train", "valid", "test"):
        g = df[split == name]
        splits[name] = {"rows": len(g), "fraction": round(len(g) / len(df), 5),
                        "time_min": int(g[tc].min()), "time_max": int(g[tc].max()),
                        "span_days": round((g[tc].max() - g[tc].min()) / 86400, 2),
                        "id_sha256": id_hash(g[idc])}
    core = {"method": "chronological by TransactionDT; timestamp ties kept together",
            "total_rows": len(df), "valid_start": vs, "test_start": ts, "splits": splits}

    out = ROOT / "reports" / "split_manifest.json"
    if out.exists():
        old = json.loads(out.read_text())
        if {k: old[k] for k in core} != core:
            sys.exit("Refusing to overwrite: computed split differs from the locked manifest.")
        print("Manifest already locked and matches the computed split.")
        return
    out.write_text(json.dumps(
        {"locked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "note": "Created before any target-related EDA. Label statistics are deliberately absent.",
         **core}, indent=2))
    print(json.dumps(core, indent=2))


if __name__ == "__main__":
    main()
