"""Phase 1 data quality checks, EDA and statistical tests. TRAINING PERIOD ONLY.

Writes reports/eda_results.json and reports/figures/*.png.
Usage: python -m scripts.eda
"""
from __future__ import annotations

import json
import re
import time

import numpy as np
import pandas as pd
from scipy import stats

from src.config import ROOT, load_config, set_runtime
from src.data import load_split
from src.stats import (chi_square, counts_by_day, cramers_v, day_bootstrap, delta_from_counts,
                       mantel_haenszel_or, odds_ratio, pool_rare, rank_effect, stratified_delta, wilson)

N_BOOT = 1000
ENTITY = ["card1", "card2", "card3", "card4", "card5", "card6", "addr1"]  # rough card proxy


def rates(df: pd.DataFrame, key) -> pd.DataFrame:
    """Rows, fraud count, fraud rate and Wilson 95% CI per group."""
    g = df.groupby(key, observed=True)["isFraud"].agg(n="size", fraud="sum")
    g["rate"] = g.fraud / g.n
    g["lo"], g["hi"] = wilson(g.fraud.to_numpy(), g.n.to_numpy())
    return g


def rec(g: pd.DataFrame) -> dict:
    return {str(k): {"n": int(r.n), "fraud": int(r.fraud), "rate": round(r.rate, 5),
                     "ci95": [round(r.lo, 5), round(r.hi, 5)]} for k, r in g.iterrows()}


def two_by_two(exposed: pd.Series, y: pd.Series) -> np.ndarray:
    e, y = exposed.to_numpy(bool), y.to_numpy(bool)
    return np.array([[(e & y).sum(), (e & ~y).sum()], [(~e & y).sum(), (~e & ~y).sum()]])


def family(c: str) -> str:
    m = re.fullmatch(r"(V|C|D|M|id_|card|addr|dist)\d+", c)
    return m.group(1) if m else c


def mh_with_ci(flag: pd.Series, df: pd.DataFrame) -> dict:
    """Product-stratified Mantel-Haenszel OR of `flag` vs fraud, with a day-bootstrap CI."""
    prod = df.ProductCD.astype("category").cat.codes.to_numpy()
    k = int(prod.max()) + 1
    tabs = counts_by_day(df.TransactionDT.to_numpy() // 86400, prod * 2 + (~flag.to_numpy(bool)).astype(int),
                         df.isFraud.to_numpy(), n_levels=2 * k)

    def stat(t):  # level order per product: flag true, flag false; columns: legit, fraud
        strata = [t[2 * i:2 * i + 2, ::-1] for i in range(k)]
        return mantel_haenszel_or([s for s in strata if (s.sum(1) > 0).all()])
    return {"or": stat(tabs.sum(0)), "day_bootstrap_ci95": day_bootstrap(tabs, stat, N_BOOT, 42)}


def data_quality(df: pd.DataFrame, id_cols: list[str]) -> dict:
    feats = [c for c in df if c not in ("TransactionID", "isFraud", "has_identity")]
    miss = df[feats].isna().mean()
    bands = pd.cut(miss, [-1, 0, .2, .5, .8, 1], labels=["none", "0-20%", "20-50%", "50-80%", ">80%"])
    blocks: dict = {}
    for c in feats:
        if miss[c] > 0:
            blocks.setdefault(df[c].isna().to_numpy().tobytes(), []).append(c)
    blocks = sorted((v for v in blocks.values() if len(v) >= 10), key=len, reverse=True)
    nuniq = df[feats].nunique()
    no_key = df.drop(columns=["TransactionID"])
    no_time = no_key.drop(columns=["TransactionDT"])
    record = df["has_identity"] == 1
    prod = df["ProductCD"]
    field_rows = {}
    for c in id_cols:
        absent = df[c].isna()
        field_rows[c] = {"missing_overall": round(absent.mean(), 4),
                         "no_identity_record": round((~record).mean(), 4),
                         "record_but_field_missing": round((record & absent).mean(), 4),
                         "missing_given_record": round(absent[record].mean(), 4)}
    return {
        "rows": len(df), "columns": df.shape[1],
        "dtypes": df.dtypes.astype(str).value_counts().to_dict(),
        "columns_with_missing": int((miss > 0).sum()),
        "columns_by_missing_band": bands.value_counts().sort_index().to_dict(),
        "median_missing_by_family": miss.groupby(family).agg(["size", "median"]).query("size >= 2").round(4).to_dict("index"),
        "blocks_missing_together": [{"n_cols": len(b), "first": b[0], "last": b[-1], "missing": round(miss[b[0]], 4)} for b in blocks],
        "constant_columns": nuniq[nuniq <= 1].index.tolist(),
        "infinite_values": int(np.isinf(df.select_dtypes("number")).sum().sum()),
        "negative_D_values": {c: int((df[c] < 0).sum()) for c in feats if family(c) == "D" and (df[c] < 0).any()},
        "duplicate_transaction_ids": int(df.TransactionID.duplicated().sum()),
        "duplicate_rows_ignoring_id": int(no_key.duplicated().sum()),
        "duplicate_rows_ignoring_id_and_time": int(no_time.duplicated().sum()),
        "duplicate_inputs_with_conflicting_label":
            int(no_time.drop(columns="isFraud").duplicated().sum() - no_time.duplicated().sum()),
        "id_increases_with_time": bool(df.sort_values("TransactionID").TransactionDT.is_monotonic_increasing),
        "identity_records_with_every_field_missing": int(df.loc[record, id_cols].isna().all(axis=1).sum()),
        "identity_share_by_product": df.groupby("ProductCD").has_identity.mean().round(4).to_dict(),
        "identity_fields": field_rows,
        "identity_field_missing_by_product": {
            c: df.loc[record].groupby(prod)[c].apply(lambda s: round(s.isna().mean(), 4)).to_dict()
            for c in ("id_30", "id_14", "DeviceInfo")},
    }


def identity_analysis(df: pd.DataFrame) -> dict:
    """Is having an identity record associated with fraud, before and after accounting for product?"""
    y, has = df.isFraud, df.has_identity == 1
    strata = {p: two_by_two(has[df.ProductCD == p], y[df.ProductCD == p]) for p in sorted(df.ProductCD.unique())}
    usable = {p: t for p, t in strata.items() if (t.sum(1) > 0).all()}
    crude = two_by_two(has, y)
    out = {"fraud_rate": rec(rates(df, "has_identity")), "crude": odds_ratio(crude),
           "by_product": rec(rates(df, ["ProductCD", "has_identity"])),
           "products_without_contrast": sorted(set(strata) - set(usable)),
           "or_by_product": {p: odds_ratio(t) for p, t in usable.items()},
           "product_adjusted": mh_with_ci(has, df)}
    c = df[df.ProductCD == "C"]
    days = c.TransactionDT.to_numpy() // 86400
    tabs = counts_by_day(days, (c.has_identity == 0).to_numpy(), c.isFraud.to_numpy())  # level 0 = has record
    out["product_C_or_day_bootstrap_ci95"] = day_bootstrap(
        tabs, lambda t: (t[0, 1] * t[1, 0]) / (t[0, 0] * t[1, 1]), N_BOOT, 42)
    # No-record share in product C changes over time, so also compare within week.
    wk = (days - 1) // 7
    by_week = [two_by_two(c.has_identity[wk == w] == 1, c.isFraud[wk == w]) for w in np.unique(wk)]
    out["product_C_week_adjusted_or"] = mantel_haenszel_or([t for t in by_week if (t.sum(1) > 0).all()])
    out["product_C_no_record_share_by_week"] = (c.has_identity == 0).groupby(wk).mean().to_dict()
    # Among transactions WITH a record: does a missing individual field carry information?
    r = df[has]
    fields = {}
    for f in ("id_30", "id_14", "DeviceInfo", "id_02"):
        absent = r[f].isna()
        fields[f] = {"rate_field_missing": round(r.isFraud[absent].mean(), 5),
                     "rate_field_present": round(r.isFraud[~absent].mean(), 5),
                     "n_missing": int(absent.sum()), "crude_or": odds_ratio(two_by_two(absent, r.isFraud)),
                     "product_adjusted": mh_with_ci(absent, r)}
    out["field_missing_given_record"] = fields
    return out


def amount_analysis(df: pd.DataFrame, day: np.ndarray, entity: pd.Series) -> dict:
    y = df.isFraud.to_numpy()
    a = df.TransactionAmt.to_numpy()

    def desc(x):
        q = np.percentile(x, [5, 25, 50, 75, 95, 99])
        return {"n": len(x), "mean": x.mean(), "sd": x.std(ddof=1), "skew": float(stats.skew(x)),
                **dict(zip(["p5", "p25", "p50", "p75", "p95", "p99"], q)), "max": x.max(),
                "log10_sd": np.log10(x).std(ddof=1)}

    out = {"fraud": desc(a[y == 1]), "legit": desc(a[y == 0]),
           "mann_whitney": rank_effect(a[y == 1], a[y == 0]),
           "cliffs_delta_day_bootstrap_ci95":
               day_bootstrap(counts_by_day(day, a, y), delta_from_counts, N_BOOT, 42)}
    one = df.assign(e=entity).sample(frac=1, random_state=42).drop_duplicates("e")
    out["one_random_row_per_card_proxy"] = rank_effect(one.TransactionAmt[one.isFraud == 1].to_numpy(),
                                                       one.TransactionAmt[one.isFraud == 0].to_numpy())
    out["within_product"] = {p: rank_effect(g.TransactionAmt[g.isFraud == 1].to_numpy(),
                                            g.TransactionAmt[g.isFraud == 0].to_numpy())
                             for p, g in df.groupby("ProductCD")}
    code, levels = pd.factorize(pd.MultiIndex.from_arrays([df.ProductCD, df.TransactionAmt]), sort=True)
    stratum = levels.get_level_values(0).to_numpy(str)
    tabs = counts_by_day(day, code, y, n_levels=len(levels))
    out["product_stratified_delta"] = {
        "cliffs_delta": stratified_delta(tabs.sum(0), stratum),
        "day_bootstrap_ci95": day_bootstrap(tabs, lambda t: stratified_delta(t, stratum), N_BOOT, 42)}
    ks = stats.ks_2samp(a[y == 1], a[y == 0])
    out["ks"] = {"D": float(ks.statistic), "at_amount": float(ks.statistic_location), "p_value": float(ks.pvalue)}
    out["median_by_product"] = df.groupby(["ProductCD", "isFraud"]).TransactionAmt.median().unstack().to_dict("index")
    out["product_mix_by_class"] = pd.crosstab(df.ProductCD, df.isFraud, normalize="columns").to_dict("index")
    dec = pd.qcut(df.TransactionAmt, 10)
    out["rate_by_decile"] = rec(rates(df, dec))
    return out


def categorical_analysis(df: pd.DataFrame, day: np.ndarray) -> dict:
    y = df.isFraud
    cols = {"ProductCD": df.ProductCD, "card4": df.card4, "card6": df.card6, "DeviceType": df.DeviceType,
            "M4": df.M4, "P_emaildomain": df.P_emaildomain, "R_emaildomain": df.R_emaildomain,
            "has_identity": df.has_identity, "amount_decile": pd.qcut(df.TransactionAmt, 10).astype(str), "hour_of_day": (df.TransactionDT // 3600) % 24}
    out = {}
    for name, c in cols.items():
        r = chi_square(c, y)
        pooled, _ = pool_rare(c, y)
        tabs = counts_by_day(day, pooled.to_numpy(str), y.to_numpy())
        r["cramers_v_day_bootstrap_ci95"] = day_bootstrap(tabs, cramers_v, N_BOOT, 42)
        r["rates"] = rec(rates(df, pooled).sort_values("n", ascending=False).head(12))
        out[name] = r
    ps = sorted(out, key=lambda k: out[k]["p_value"])  # Holm correction across these tests
    run = 0.0
    for i, k in enumerate(ps):
        run = max(run, min(1.0, out[k]["p_value"] * (len(ps) - i)))
        out[k]["p_holm"] = run
    return out


def time_analysis(df: pd.DataFrame, day: np.ndarray) -> dict:
    d = rates(df, day)
    w = rates(df, (day - 1) // 7)
    h = rates(df, (df.TransactionDT // 3600) % 24)
    tabs = counts_by_day(day, np.zeros(len(df), int), df.isFraud.to_numpy())
    lo, hi = wilson(np.array([df.isFraud.sum()]), np.array([len(df)]))
    boot = day_bootstrap(tabs, lambda t: t[0, 1] / t.sum(), N_BOOT, 42)
    return {"prevalence": df.isFraud.mean(), "fraud": int(df.isFraud.sum()), "n": len(df),
            "naive_ci95": [lo[0], hi[0]], "day_bootstrap_ci95": boot,
            "ci_width_ratio": (boot[1] - boot[0]) / (hi[0] - lo[0]),
            "daily_rate": {"days": len(d), "min": d.rate.min(), "median": d.rate.median(), "max": d.rate.max(),
                           "lag1_autocorr": d.rate.autocorr(1), "lag7_autocorr": d.rate.autocorr(7)},
            "by_week": rec(w), "by_hour": rec(h)}


def dependence_analysis(df: pd.DataFrame, entity: pd.Series) -> dict:
    s = df.assign(e=entity)  # df is already time-sorted
    size = s.groupby("e").size()
    prev = s.groupby("e").isFraud.shift(1)
    return {"proxy": " + ".join(ENTITY), "n_proxies": len(size),
            "share_rows_from_repeated_proxies": float(size[size > 1].sum() / len(s)),
            "median_rows_per_proxy": float(size.median()), "max_rows_per_proxy": int(size.max()),
            "fraud_rate_if_previous_was_fraud": s.isFraud[prev == 1].mean(), "n_previous_fraud": int((prev == 1).sum()),
            "fraud_rate_if_previous_was_legit": s.isFraud[prev == 0].mean()}


def numeric_scan(df: pd.DataFrame, cats: list[str]) -> pd.DataFrame:
    """Single-feature ROC-AUC on observed values, and rank correlation with time. Leakage/drift screen."""
    y = df.isFraud.to_numpy()
    rows = []
    for c in df.select_dtypes("number"):
        if c in cats or c in ("TransactionID", "isFraud", "has_identity"):
            continue
        ok = df[c].notna().to_numpy()
        x, yy = df[c].to_numpy()[ok], y[ok]
        r = stats.rankdata(x)
        n1 = yy.sum()
        auc = (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1)) if 0 < n1 < len(yy) else np.nan
        varies = np.ptp(x) > 0
        rho = np.corrcoef(r, np.arange(len(r)))[0, 1] if varies else np.nan  # rows are time-sorted
        q = np.percentile(x, [1, 50, 99])
        rows.append((c, ok.mean(), auc, abs(auc - .5) + .5, rho, *q, x.max(), stats.skew(x.astype(float)) if varies else np.nan))
    return pd.DataFrame(rows, columns=["feature", "observed", "auc", "auc_folded", "rho_time", "p1", "p50",
                                       "p99", "max", "skew"]).set_index("feature")


def clean(o):
    """Round floats and convert numpy types for JSON."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer, int)) and not isinstance(o, bool):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(f"{o:.6g}") if np.isfinite(o) else None
    return o


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    set_runtime(cfg)
    df = load_split(cfg, "train")
    day = df.TransactionDT.to_numpy() // 86400
    entity = df.groupby(ENTITY, dropna=False, observed=True).ngroup()
    id_cols = [c for c in df if c.startswith("id_")] + ["DeviceType", "DeviceInfo"]

    num = numeric_scan(df, cfg["data"]["categorical_cols"])
    res = {"scope": "training period only", "time_range": [int(df.TransactionDT.min()), int(df.TransactionDT.max())],
           "n_bootstrap": N_BOOT,
           "data_quality": data_quality(df, id_cols), "time": time_analysis(df, day),
           "amount": amount_analysis(df, day, entity), "identity": identity_analysis(df),
           "categorical": categorical_analysis(df, day), "dependence": dependence_analysis(df, entity),
           "numeric": {"n_features": len(num),
                       "top_auc": num.sort_values("auc_folded", ascending=False).head(15).to_dict("index"),
                       "best_by_family": num.assign(family=[family(c) for c in num.index]).sort_values("auc_folded", ascending=False)
                           .groupby("family").head(2).sort_values("family").to_dict("index"),
                       "strongest_time_trend": num.loc[num.rho_time.abs().sort_values(ascending=False).index].head(12).to_dict("index"),
                       "median_abs_skew": num["skew"].abs().median()}}
    res = clean(res)
    (ROOT / "reports" / "eda_results.json").write_text(json.dumps(res, indent=1))

    from scripts.eda_figures import make_figures
    make_figures(df, res, ROOT / "reports" / "figures")
    print(f"done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
