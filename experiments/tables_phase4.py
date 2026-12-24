"""Phase 4 main comparison (Results III): WGAN-SD against the baselines under H8 at eight sites.

    python experiments/tables_phase4.py --phase3-root <phase3 out> --phase4-root <phase4 out> \
        [--tables results/tables] [--figs results/figs] [--seeds 3]

Models: V1 (WGAN-SD) and V0 (F-WGAN = B4) from the Phase 3 grid; baselines B1 (stationary block bootstrap), B2 (Gaussian
copula), B3 (seasonal AR) and, when present, the deep baselines from <phase4 out>/grid. Per metric: median over sites of the
per-site seed mean; pooled log-ratio test of every model against WGAN-SD over (site, seed) pairs, Holm within the table;
Friedman/Nemenyi over sites on the mean rank across the table metrics (critical-difference figure).
Writes phase4_main.tex, phase4_tests.md/.csv, phase4_runs.csv and figs/phase4_cd.pdf/.png.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ship_ess.engine_a.stats import friedman_nemenyi, holm, pooled_log_ratio  # noqa: E402

SITES = [f"S{i}" for i in range(1, 9)]
MODELS = [("V1", r"\ours"), ("V0", r"\fwgan\ (B4)"), ("B1_hist", "Historical windows (B1a)"), ("B1_sb", "Block bootstrap (B1b)"), ("B2_copula", "Gaussian copula (B2)"),
          ("B3_ar", "Seasonal AR (B3)"), ("B5_timegan", "TimeGAN (B5)"), ("B6_ddpm", "DDPM (B6)"),
          ("B7_diffts", "Diffusion-TS (B7)"), ("B8_imagentime", "ImagenTime (B8)")]
COLS = [("w1", r"$\Wone$"), ("acf_err_48h", "ACF err."), ("psd_2-6h", r"$E_{2\text{--}6\,\mathrm{h}}$"),
        ("psd_>48h", r"$E_{>48\,\mathrm{h}}$"), ("ramp_w1_1h", r"Ramp $\Wone$ 1\,h ($\times10^{3}$)"), ("lull_w1_h", r"Lull $\Wone$ (h)"),
        ("seam_ratio", r"$\rho_{\mathrm{seam}}$"), ("variogram_score", r"VS vs \ours\ (\%)"), ("disc_score", "Disc. score")]
RANK_COLS = ["w1", "acf_err_48h", "psd_2-6h", "psd_>48h", "ramp_w1_1h", "lull_w1_h", "variogram_score"]


def load(root, models):
    rows = []
    for f in glob.glob(os.path.join(root, "grid", "*", "H8", "*", "seed*.json")):
        if f.endswith(".learned.json"):
            continue
        rec = json.load(open(f))
        if "metrics" not in rec or rec["model"] not in models:
            continue
        r = dict(site=rec["meta"]["site"], model=rec["model"], seed=rec["seed"],
                 params=rec.get("params"), train_s=rec.get("train_s"), sample_s=rec.get("sample_s"))
        r.update({k: v for k, v in rec["metrics"].items() if isinstance(v, (int, float))})
        side = f[:-5] + ".learned.json"
        if os.path.exists(side):
            r.update({k: v for k, v in json.load(open(side)).items() if isinstance(v, (int, float))})
        rows.append(r)
    return pd.DataFrame(rows)


def fmt(x):
    if not np.isfinite(x):
        return "--"
    e = int(np.floor(np.log10(abs(x)))) if x else 0
    return f"{x:.3f}" if -2 <= e <= 0 else (f"{x:.2f}" if e >= 1 else f"{x:.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase3-root", required=True)
    ap.add_argument("--phase4-root", required=True)
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--figs", default="results/figs")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    ids = [m for m, _ in MODELS]
    df = pd.concat([load(os.path.expanduser(a.phase3_root), {"V0", "V1"}),
                    load(os.path.expanduser(a.phase4_root), set(ids))], ignore_index=True)
    df = df[df.seed < a.seeds]
    present = [m for m in ids if m in set(df.model)]
    df.to_csv(os.path.join(a.tables, "phase4_runs.csv"), index=False)
    cols = [c for c, _ in COLS if c in df.columns]
    sm = df.groupby(["model", "site"])[cols].mean()
    if "variogram_score" in cols:                                  # % change from WGAN-SD at the same site
        ref = sm["variogram_score"].xs("V1", level="model")
        sm["variogram_score"] = (sm["variogram_score"] / sm.index.get_level_values("site").map(ref).to_numpy() - 1) * 100
    med = sm.groupby(level="model").median().reindex(present)

    # tests vs WGAN-SD
    rows = []
    for m in present:
        if m == "V1":
            continue
        for c in cols:
            x = df[df.model == m].set_index(["site", "seed"])[c]
            y = df[df.model == "V1"].set_index(["site", "seed"])[c]
            j = pd.concat([x.rename("a"), y.rename("b")], axis=1, join="inner").dropna()
            r = pooled_log_ratio(j["a"].to_numpy(), j["b"].to_numpy(), groups=j.index.get_level_values("site").to_numpy())
            rows.append(dict(model=m, metric=c, **r))
    t = pd.DataFrame(rows)
    ok = t["p"].notna()
    t["p_holm"] = np.nan
    t.loc[ok, "p_holm"] = holm(t.loc[ok, "p"].to_numpy())
    t.to_csv(os.path.join(a.tables, "phase4_tests.csv"), index=False)

    # Friedman / Nemenyi on the per-site mean rank over RANK_COLS
    rc = [c for c in RANK_COLS if c in cols]
    per_site = sm[rc].unstack("model")
    site_rank = sum(per_site[c][present].rank(axis=1) for c in rc) / len(rc)
    site_rank = site_rank.dropna()
    fn = friedman_nemenyi(site_rank.to_numpy())

    # LaTeX
    names = dict(MODELS)
    lines = [r"\begin{tabular}{@{}l" + "r" * len(cols) + "r@{}}", r"\toprule",
             "Model & " + " & ".join(dict(COLS)[c] for c in cols) + r" & Mean rank\\", r"\midrule"]
    for i, m in enumerate(present):
        cells = []
        for c in cols:
            v = med.loc[m, c] * (1e3 if c == "ramp_w1_1h" else 1)
            s = (f"{v:+.1f}" if c == "variogram_score" and m != "V1" else ("0" if c == "variogram_score" else fmt(v)))
            best = np.nanmin(med[c].to_numpy()) * (1e3 if c == "ramp_w1_1h" else 1)
            if c != "seam_ratio" and np.isfinite(v) and v == best:
                s = r"\textbf{" + s + "}"
            cells.append(s.replace("-", "$-$") if c == "variogram_score" else s)
        lines.append(f"{names[m]} & " + " & ".join(cells) + f" & {fn['mean_ranks'][i]:.2f}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.tables, "phase4_main.tex"), "w").write("\n".join(lines) + "\n")

    with open(os.path.join(a.tables, "phase4_tests.md"), "w") as f:
        f.write(f"# Phase 4: every model vs WGAN-SD (V1), H8, {len(SITES)} sites, seeds 0-{a.seeds - 1}\n\n"
                "Pooled log-ratio test over (site, seed) pairs; ratio > 1 means the model has the larger (worse) error. "
                f"Holm over the {int(ok.sum())} tests of the table.\n\n")
        f.write("```\n" + t.round(4).to_string(index=False) + "\n```" + "\n\n")
        f.write(f"Friedman over {site_rank.shape[0]} sites on the mean rank over {rc}: p = {fn['p_friedman']:.4g}, "
                f"Nemenyi CD = {fn['cd']:.2f}\n\n")
        f.write(pd.Series(fn["mean_ranks"], index=present).round(2).to_string() + "\n")
    cd_figure(present, names, fn, os.path.join(a.figs, "phase4_cd"))
    print(med.round(4).to_string())
    print(f"Friedman p={fn['p_friedman']:.3g} CD={fn['cd']:.2f}", dict(zip(present, np.round(fn["mean_ranks"], 2))))


def cd_figure(models, names, fn, path):
    """Mean rank per model (dots, best at the top) with the Nemenyi critical difference drawn from the best rank."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plain = {m: names[m].replace(r"\ours", "WGAN-SD").replace(r"\fwgan\ ", "F-WGAN ") for m in models}
    r = np.asarray(fn["mean_ranks"])
    order = np.argsort(r)
    k = len(models)
    fig, ax = plt.subplots(figsize=(6.0, 0.38 * k + 1.0))
    best = r[order[0]]
    ax.axvspan(best, best + fn["cd"], color="#e8e8e8", zorder=0, lw=0)
    for y, idx in enumerate(order):
        ax.plot(r[idx], y, "o", ms=7, color="#1f5fa8" if models[idx] == "V1" else "#606060", zorder=2)
        ax.text(r[idx] + 0.12, y, f"{r[idx]:.2f}", va="center", fontsize=8)
    ax.set_yticks(range(k), [plain[models[i]] for i in order], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.8, k + 0.5)
    ax.set_xlabel("mean rank over the eight sites (1 = best)")
    ax.text(best + fn["cd"] / 2, -0.75, f"CD = {fn['cd']:.2f}", ha="center", fontsize=8)
    ax.set_ylim(k - 0.4, -1.1)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    ax.set_title(f"Friedman p = {fn['p_friedman']:.1e}; shaded: within CD of the best", fontsize=9)
    fig.tight_layout()
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
