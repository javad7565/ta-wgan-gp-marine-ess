"""Results tables for the study (the paper, Phase 3 substitution study).

Run records (``<root>/grid/<site>/H8/<code V>/seed<k>.json``) keep the code variant IDs of
``variants.py``; the paper numbers the variants consecutively. ``CODE_TO_PAPER`` is the one place
that maps them (V3/V4 dropped 2026-11-29, code V6 dropped 2026-12-20).

Aggregation used by every table here:
  * per (variant, site): mean over seeds;
  * per variant: median over sites of those means; rank 1 = lowest median error;
  * tests: ``stats.pooled_log_ratio`` over the (site, seed) pairs both models have, Holm-corrected
    over all tests of one table.
Learned metrics (discriminative / predictive score) are computed after training by
``experiments/learned_metrics.py`` and read from the sidecar ``seed<k>.learned.json``.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from .stats import holm, pooled_log_ratio, friedman_nemenyi

CODE_TO_PAPER = {"V0": "V0", "V1": "V1", "V2": "V2", "V5": "V3", "V7": "V4", "V8": "V5", "V9": "V6",
                 "V10": "V7", "V11": "V8", "V12": "V9", "V13": "V10"}
PAPER_TO_CODE = {v: k for k, v in CODE_TO_PAPER.items()}
PAPER_ORDER = [f"V{i}" for i in range(11)]

PAPER_LABEL = {
    "V0": r"V0 \fwgan", "V1": r"V1 \ours", "V2": "V2 TCN $D$", "V3": "V3 spectral $D$",
    "V4": r"V4 $\mathcal{L}_{\mathrm{ACF}}$", "V5": r"V5 $\mathcal{L}_{\mathrm{PSD}}$",
    "V6": r"V6 $\mathcal{L}_{\mathrm{ramp}}$", "V7": "V7 all three losses", "V8": r"V8 wider $\Df$",
    "V9": r"V9 $\Ds$ only", "V10": "V10 V1 + attention",
}

# Metric key in the record -> (LaTeX column head, short name). All are errors: lower is better.
SUBST_COLUMNS = {
    "acf_err_48h": (r"ACF err.", "acf"),
    "psd_2-6h": (r"$E_{2\text{--}6\,\mathrm{h}}$", "psd"),
    "ramp_w1_1h": (r"Ramp $\Wone$ 1\,h", "ramp"),
    "lull_w1_h": (r"Lull $\Wone$", "lull"),
    "variogram_score": (r"VS vs V0 (\%)", "vs"),
    "disc_score": (r"Disc. score", "disc"),
}

# Proper scores averaged over single observed windows barely separate the variants (Phase 3, 2026-12-20: V1-V10 within
# 0.13 % of V0, V9 +5 %), so the table shows them as % change from V0 at the same site (median over sites); the tests
# (log-ratios) are relative already.
RELATIVE_TO_V0 = {"variogram_score", "energy_score"}

# Statistics each variant is trained to match (shaded in the table). Adversarial sequence
# discriminators (V1, V2, V9, V10) and the capacity control target none of the columns.
TARGETS = {
    "V3": {"psd_2-6h"},
    "V4": {"acf_err_48h"},
    "V5": {"psd_2-6h"},
    "V6": {"ramp_w1_1h"},
    "V7": {"acf_err_48h", "psd_2-6h", "ramp_w1_1h"},
}


def load_records(root, setting="H8"):
    """Tidy frame, one row per finished run: site, code, variant (paper ID), seed, weight, resumed,
    gpu, and every scalar metric. Placeholders (``claimed_by``, no metrics) are skipped."""
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "grid", "*", setting, "*", "seed*.json"))):
        if f.endswith(".learned.json"):
            continue
        with open(f) as fh:
            rec = json.load(fh)
        if "metrics" not in rec:
            continue
        code = rec["model"]
        if code not in CODE_TO_PAPER:
            continue
        row = {"site": rec["meta"]["site"], "code": code, "variant": CODE_TO_PAPER[code],
               "seed": rec["seed"], "weight": rec.get("weight"),
               "resumed": rec.get("resumed_after_epochs") is not None,
               "gpu": rec.get("env", {}).get("device_name"), "path": f}
        row.update({k: v for k, v in rec["metrics"].items() if isinstance(v, (int, float))})
        side = f[:-len(".json")] + ".learned.json"
        if os.path.exists(side):
            with open(side) as fh:
                row.update({k: v for k, v in json.load(fh).items() if isinstance(v, (int, float))})
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["variant"] = pd.Categorical(df["variant"], PAPER_ORDER, ordered=True)
    return df


def completeness(df, sites, seeds, variants=PAPER_ORDER):
    """Missing (variant, site, seed) runs, as a list of strings in paper IDs."""
    have = set(zip(df["variant"].astype(str), df["site"], df["seed"])) if len(df) else set()
    return [f"{v} {s} s{k}" for v in variants for s in sites for k in seeds if (v, s, k) not in have]


def site_means(df, metrics):
    """Per (variant, site) mean over seeds, for the metrics present in ``df``."""
    cols = [m for m in metrics if m in df.columns]
    return df.groupby(["variant", "site"], observed=True)[cols].mean()


def summary_table(df, metrics=tuple(SUBST_COLUMNS), relative=RELATIVE_TO_V0):
    """Median over sites of the per-site seed means, and the rank of each variant per metric.
    Metrics in ``relative`` are first turned into % change from V0 at the same site (NaN where V0
    has no run). Returns (medians, ranks) frames indexed by paper variant, in paper order."""
    sm = site_means(df, metrics)
    for m in [m for m in relative if m in sm.columns]:
        v0 = sm[m].xs("V0", level="variant") if "V0" in sm.index.get_level_values("variant") else None
        base = sm.index.get_level_values("site").map(v0) if v0 is not None else np.nan
        sm[m] = (sm[m].to_numpy() / np.asarray(base, float) - 1.0) * 100.0
    med = sm.groupby(level="variant", observed=True).median()
    med = med.reindex([v for v in PAPER_ORDER if v in med.index])
    ranks = med.rank(axis=0, method="min")
    return med, ranks


def _pairs(df, metric, model, ref):
    a = df[df["variant"] == model].set_index(["site", "seed"])[metric] if metric in df else pd.Series(dtype=float)
    b = df[df["variant"] == ref].set_index(["site", "seed"])[metric] if metric in df else pd.Series(dtype=float)
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    return j["a"].to_numpy(), j["b"].to_numpy(), j.index.get_level_values("site").to_numpy()


def test_table(df, metrics=tuple(SUBST_COLUMNS), refs=("V0", "V1")):
    """Every variant against each reference on each metric (pooled log-ratio test). Holm is applied within
    each reference (one family per reference: vs V0, vs V1), as stated in the paper's statistical protocol.
    A variant is not tested against itself, and V0 is not tested against V1."""
    rows = []
    present = [v for v in PAPER_ORDER if v in set(df["variant"].astype(str))]
    for ref in refs:
        for v in present:
            if v == ref or (ref == "V1" and v == "V0"):
                continue
            for m in metrics:
                if m not in df.columns:
                    continue
                a, b, g = _pairs(df, m, v, ref)
                r = pooled_log_ratio(a, b, groups=g)
                rows.append({"variant": v, "ref": ref, "metric": m, "targeted": m in TARGETS.get(v, ()), **r})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = np.nan
        for ref in t["ref"].unique():
            ok = t["p"].notna() & (t["ref"] == ref)
            t.loc[ok, "p_holm"] = holm(t.loc[ok, "p"].to_numpy())
    return t


def friedman_ranks(df, metric, variants=None):
    """Friedman test and Nemenyi CD over sites (blocks) for one metric, on the per-site seed means.
    Only sites where every listed variant has at least one run are used."""
    sm = site_means(df, [metric])[metric].unstack("variant")
    if variants is not None:
        sm = sm[[v for v in variants if v in sm.columns]]
    sm = sm.dropna()
    if sm.shape[0] < 2 or sm.shape[1] < 2:
        return None
    r = friedman_nemenyi(sm.to_numpy())
    return {"variants": list(sm.columns.astype(str)), "mean_ranks": r["mean_ranks"].tolist(),
            "p_friedman": r["p_friedman"], "cd": r["cd"], "n_sites": sm.shape[0]}


def _fmt(x):
    if not np.isfinite(x):
        return "--"
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    return f"{x:.3f}" if -2 <= e <= 1 else (f"{x:.1f}" if e >= 2 else f"{x:.2e}")


def subst_latex(med, ranks, columns=SUBST_COLUMNS, targets=TARGETS, relative=RELATIVE_TO_V0):
    """Body of Table tab:subst (header + rows), for \\input in main.tex. Targeted cells are shaded
    (needs \\usepackage[table]{xcolor}); missing metrics show '--'."""
    cols = list(columns)
    lines = [r"\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", r"\toprule",
             "Variant & " + " & ".join(columns[c][0] + r" $\downarrow$" for c in cols) + r"\\", r"\midrule"]
    for v in med.index.astype(str):
        cells = []
        for c in cols:
            if c not in med.columns or not np.isfinite(med.loc[v, c]):
                cells.append("--")
                continue
            x = med.loc[v, c]
            val = (f"{x:+.2f}".replace("-", "$-$") if x != 0 else "0") if c in relative else _fmt(x)
            cell = f"{val} ({int(ranks.loc[v, c])})"
            if c in targets.get(v, ()):
                cell = cell + r"$^{\dagger}$"  # marker, not shading (no cell shading)
            cells.append(cell)
        lines.append(PAPER_LABEL.get(v, v) + " & " + " & ".join(cells) + r"\\")
        if v in ("V1", "V3", "V7"):
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def tests_markdown(t, columns=SUBST_COLUMNS):
    """Markdown summary of ``test_table``: ratio, Holm p, dominance and wins per cell."""
    out = []
    for ref in t["ref"].unique():
        sub = t[t["ref"] == ref]
        heads = [columns[m][1] for m in columns if m in set(sub["metric"])]
        out += [f"\n**vs {ref}** (cell: median ratio, Holm p, site wins; * = targeted, ratio < 1 = lower error than {ref})\n",
                "| variant | " + " | ".join(heads) + " |", "|---" * (len(heads) + 1) + "|"]
        for v in [x for x in PAPER_ORDER if x in set(sub["variant"])]:
            cells = []
            for m in columns:
                r = sub[(sub["variant"] == v) & (sub["metric"] == m)]
                if not len(r):
                    continue
                r = r.iloc[0]
                star = "*" if r["targeted"] else ""
                p = "--" if not np.isfinite(r["p_holm"]) else f"{r['p_holm']:.3g}"
                cells.append(f"{star}{r['ratio']:.2f}, p={p}, {r.get('wins', 0)}/{r.get('sites', 0)} (n={r['n']})")
            out.append(f"| {v} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"
