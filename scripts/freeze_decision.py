"""Freeze operating thresholds, cost assumptions and evaluation code before the held-out test.

Does not read the test split. Writes reports/frozen_decision.json and refuses to change an existing freeze.
Usage: python -m scripts.freeze_decision
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone

from src.config import ROOT, load_config

OUT = ROOT / "reports" / "frozen_decision.json"
CODE = ("src/data.py", "src/features.py", "src/evaluate.py", "src/decision.py")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical(d: dict) -> str:
    return sha(json.dumps(d, sort_keys=True).encode())


def current(cfg: dict) -> dict:
    """Everything that defines a decision. Thresholds are stored at full float precision."""
    dec = json.loads((ROOT / "reports" / "metrics.json").read_text())["decision"]
    frozen = ROOT / "reports" / "frozen_models.json"
    models = json.loads(frozen.read_text())["models"]
    primary = f"cost_optimal_fp{cfg['cost']['fp_cost_primary']:g}"
    return {"primary_policy": {"model": "selected_run", "policy": primary, "threshold": dec["models"]["selected_run"]["thresholds"][primary]},
            "rule": "flag when score >= threshold; approve_all flags nothing; flag_all flags everything (both stored as null)",
            "cost_model": dec["cost_model"], "cost_unit_note": "Hypothetical. Amounts are documented as USD by the data provider.",
            "thresholds": {k: {"run": models[k]["run"], "model_file_sha256": models[k]["model_file_sha256"], **dec["models"][k]["thresholds"]} for k in models},
            "chosen_on": {"split": "validation", "ids_sha256": json.loads(frozen.read_text())["split"]["validation_ids_sha256"]},
            "frozen_models_file_sha256": sha(frozen.read_bytes()),
            "cost_and_evaluation_config_sha256": canonical({k: cfg[k] for k in ("cost", "evaluation", "split", "selection")}),
            "code_sha256": {c: sha((ROOT / c).read_bytes()) for c in CODE}}


def main() -> None:
    now = current(load_config())
    if OUT.exists():
        old = json.loads(OUT.read_text())
        if old["content"] != now or old["content_sha256"] != canonical(old["content"]):
            sys.exit("Refusing to overwrite: thresholds, settings or code differ from the existing freeze.")
        print("Decision freeze already exists and still matches.")
        return
    OUT.write_text(json.dumps({"frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "note": "Chosen on validation only, before any model was scored on the test set.",
                               "content_sha256": canonical(now), "content": now}, indent=1))
    print(json.dumps(now["primary_policy"], indent=1), canonical(now)[:16])


if __name__ == "__main__":
    main()
