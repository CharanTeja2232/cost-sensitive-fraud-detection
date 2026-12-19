"""Phase 1 figures. Called by scripts.eda with training-period data and computed results."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter, PercentFormatter

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
LEGIT, FRAUD, GREY = "#257de0", "#f47230", "#c9c9c9"
SCOPE = "Training period only (days 1–120, n = 413,378)"
KFMT = FuncFormatter(lambda v, _: f"{v / 1000:g}K" if v >= 1000 else f"{v:g}")

sns.set_theme(style="white", rc={
    "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": MUTED, "text.color": INK, "axes.labelsize": 9.5, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 9})


def save(fig, title: str, path: Path, note: str = "") -> None:
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.005, SCOPE + (". " + note if note else "."), fontsize=8, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def dots(ax, g: pd.DataFrame, base: float | None, color=FRAUD, label=None, dy=0.0) -> None:
    yy = np.arange(len(g))[::-1] + dy
    ax.hlines(yy, g.lo, g.hi, color=color, lw=2)
    ax.plot(g.rate, yy, "o", ms=8, color=color, mec="white", mew=1.5, label=label)
    if base is not None:
        ax.axvline(base, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)


def frame(d: dict) -> pd.DataFrame:
    return pd.DataFrame({k: {"n": v["n"], "rate": v["rate"], "lo": v["ci95"][0], "hi": v["ci95"][1]}
                         for k, v in d.items()}).T


def make_figures(df: pd.DataFrame, r: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    base = r["time"]["prevalence"]

    # 1. Missing identity record vs missing individual field
    f = pd.DataFrame(r["data_quality"]["identity_fields"]).T.sort_values("missing_given_record")
    b = r["data_quality"]["columns_by_missing_band"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 7.6), width_ratios=[1, 1.9])
    a1.bar(list(b), list(b.values()), color=LEGIT, width=0.55)
    for i, v in enumerate(b.values()):
        a1.text(i, v + 2, v, ha="center", fontsize=9.5)
    a1.set(ylim=(0, 175), title="Input columns by share of missing values", ylabel="Number of columns", xlabel="Share missing")
    a1.grid(axis="x", visible=False)
    yy, left = np.arange(len(f)), np.zeros(len(f))
    present = 1 - f.missing_overall
    for vals, color, lab in ((f.no_identity_record, GREY, "No identity record"),
                             (f.record_but_field_missing, FRAUD, "Record exists, field missing"),
                             (present, LEGIT, "Field present")):
        a2.barh(yy, vals, left=left, color=color, height=0.72, edgecolor="white", lw=1, label=lab)
        left = left + vals.to_numpy()
    a2.set_yticks(yy, f.index, fontsize=7.5)
    a2.set(title="Identity fields: two different kinds of missing", xlabel="Share of transactions", xlim=(0, 1))
    a2.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a2.grid(visible=False)
    a2.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.075))
    save(fig, "Most identity missingness means no record at all, not a blank field", out / "01_missingness.png")

    # 2. Amount
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    bins = np.linspace(np.log10(0.25), np.log10(32000), 61)
    for lab, v, c in (("Legitimate", 0, LEGIT), ("Fraud", 1, FRAUD)):
        x = np.log10(df.TransactionAmt[df.isFraud == v])
        h, e = np.histogram(x, bins)
        a1.stairs(h / len(x), e, color=c, lw=2, label=lab)
        a1.stairs(h / len(x), e, color=c, fill=True, alpha=0.10)
    a1.set_xticks([0, 1, 2, 3, 4], ["1", "10", "100", "1K", "10K"])
    a1.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a1.set(title="Amount distribution by class", xlabel="Transaction amount (USD, log scale)", ylabel="Share of class per bin")
    a1.legend()
    g = frame(r["amount"]["rate_by_decile"])
    hi = [float(k.split(",")[1].strip(" ]")) for k in g.index]
    lo = [0.25] + hi[:-1]
    x = np.arange(len(g))
    a2.vlines(x, g.lo, g.hi, color=FRAUD, lw=2)
    a2.plot(x, g.rate, "o", ms=8, color=FRAUD, mec="white", mew=1.5)
    a2.axhline(base, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
    a2.text(len(g) - 0.5, base, f"overall {base:.1%}", va="bottom", ha="right", fontsize=9, color=MUTED)
    a2.set_xticks(x, [f"{l:,.0f}–{h:,.0f}" if h < 1e4 else f">{l:,.0f}" for l, h in zip(lo, hi)], rotation=40, ha="right")
    a2.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a2.set(title="Fraud rate by amount decile", xlabel="Amount decile (USD)", ylabel="Fraud rate", ylim=(0, None))
    a2.grid(axis="x", visible=False)
    save(fig, "Fraud rates are highest for the smallest and largest amounts", out / "02_amount.png", "Bars: Wilson 95% intervals (assume independent rows, so too narrow)")

    # 3. Categorical fraud rates
    cols = ["ProductCD", "card6", "DeviceType", "M4", "card4", "R_emaildomain"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), sharex=True)
    for ax, c in zip(axes.flat, cols):
        g = frame(r["categorical"][c]["rates"]).sort_values("rate", ascending=False)
        if len(g) > 8:
            g = g.nlargest(8, "n").sort_values("rate", ascending=False)
        dots(ax, g, base)
        ax.set_yticks(np.arange(len(g))[::-1], [f"{k}  ({v / 1000:,.1f}K)" for k, v in g.n.items()])
        ax.set_ylim(-0.6, len(g) - 0.4)
        v = r["categorical"][c]["cramers_v"]
        ax.set_title(f"{c}   (V = {v:.3f})")
    for ax in axes[1]:
        ax.set_xlabel("Fraud rate")
    save(fig, "Fraud rate by category", out / "03_categories.png",
         "V = Cramér's V. Dashed = overall rate. (Row count). R_emaildomain: 8 largest levels. Bars: Wilson 95% intervals (assume independent rows, so too narrow)")

    # 4. Time
    day = pd.Series(df.TransactionDT.to_numpy() // 86400)
    d = df.isFraud.groupby(day.to_numpy()).agg(["size", "mean"])
    h = frame(r["time"]["by_hour"])
    fig, ax = plt.subplots(2, 2, figsize=(12, 6.8), sharex="col", width_ratios=[1.7, 1])
    ax[0, 0].plot(d.index, d["size"], color=LEGIT, lw=2)
    ax[1, 0].plot(d.index, d["mean"], "o", ms=4, color=FRAUD, alpha=0.45, label="Daily")
    ax[1, 0].plot(d.index, d["mean"].rolling(7, center=True).mean(), color=FRAUD, lw=2, label="7-day average")
    ax[1, 0].legend(loc="upper left", ncol=2)
    hx = h.index.astype(int)
    ax[0, 1].bar(hx, h.n, color=LEGIT, width=0.7)
    ax[1, 1].vlines(hx, h.lo, h.hi, color=FRAUD, lw=2)
    ax[1, 1].plot(hx, h.rate, "o", ms=7, color=FRAUD, mec="white", mew=1.2)
    for a in ax[1]:
        a.axhline(base, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
        a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        a.set_ylim(0, None)
    for a in ax[0]:
        a.yaxis.set_major_formatter(KFMT)
        a.set_ylim(0, None)
    ax[0, 0].set(title="Transactions per day", ylabel="Transactions")
    ax[1, 0].set(title="Fraud rate per day", ylabel="Fraud rate", xlabel="Day (from the undisclosed reference time)")
    ax[0, 1].set(title="Transactions by relative hour")
    ax[1, 1].set(title="Fraud rate by relative hour", xlabel="TransactionDT hour mod 24 (true clock hour unknown)")
    save(fig, "Fraud rate drifts over weeks and peaks when volume is lowest", out / "04_time.png", "Dashed line = overall rate")

    # 5. Identity record, within product
    s = r["identity"]["by_product"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    prods = ["C", "S", "H", "R", "W"]
    for flag, color, lab, dy in (("1", FRAUD, "Identity record", 0.13), ("0", LEGIT, "No identity record", -0.13)):
        for i, p in enumerate(prods[::-1]):
            v = s.get(f"('{p}', {flag})")
            if not v:
                ax.text(0.002, i + dy, "no transactions with an identity record", va="center", fontsize=9, color=MUTED)
                continue
            ax.hlines(i + dy, *v["ci95"], color=color, lw=2)
            ax.plot(v["rate"], i + dy, "o", ms=9, color=color, mec="white", mew=1.5, label=lab if p == "C" else None)
            ax.text(max(v["ci95"][1], v["rate"]) + 0.003, i + dy, f"n = {v['n']:,}", va="center", fontsize=8.5, color=MUTED)
    ax.set_yticks(range(5), [f"Product {p}" for p in prods[::-1]])
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set(xlabel="Fraud rate", xlim=(0, 0.21), ylim=(-0.5, 4.5), xticks=[0, .05, .10, .15, .20])
    ax.legend(loc="lower right")
    save(fig, "Only product C allows a real with-versus-without identity comparison", out / "05_identity_by_product.png",
         "Bars: Wilson 95% intervals (assume independent rows, so too narrow)")

    # 6. Numeric features: strongest single features from each family
    best = r["numeric"]["best_by_family"]
    fam = lambda p: [c for c in best if c.startswith(p) and c[len(p):].isdigit()]
    num = (fam("V") + fam("D") + fam("C"))[:6]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharey=True)
    for ax, c in zip(axes.flat, num):
        for lab, v, col in (("Legitimate", 0, LEGIT), ("Fraud", 1, FRAUD)):
            x = np.sort(df.loc[df.isFraud == v, c].dropna().to_numpy())
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=col, lw=2, label=lab, drawstyle="steps-post")
        hi = np.nanpercentile(df.loc[df.isFraud == 1, c], 99.5)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(0, hi)
        ax.set_xticks([t for t in (0, 1, 3, 10, 30, 100, 300, 1000, 3000) if t <= hi])
        ax.minorticks_off()
        ax.xaxis.set_major_formatter(KFMT)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(f"{c}   ({df[c].notna().mean():.0%} observed, AUC {best[c]['auc']:.2f})")
    for ax in axes[:, 0]:
        ax.set_ylabel("Share at or below value")
    axes[0, 0].legend(loc="lower right")
    save(fig, "The strongest single numeric features only partly separate fraud from legitimate", out / "06_numeric_ecdf.png",
         "Observed values only. X-axis is log-like above 1, from 0 to the 99.5th percentile of fraud. AUC below 0.5 means lower values are riskier")
