"""Phase 2 (Results I) tables, tests and the fold-sweep spectrum figure from the run records.

    python experiments/tables_phase2.py --root <phase2 out> --g1d-root <exp25 out> --phase3-root <phase3 out> \
        [--data-root data/v2/era5] [--tables results/tables] [--figs results/figs] [--seeds 3]

<root> holds <tag>/<site>/<setting>/<variant>/seed*.json (+ .npz) for the tags fold16x12, fold8x24, fold4x48, rf13,
rf61, I5, M5; <g1d-root> holds g1d/... (code V14, Exp 2.5). fold8x24 is the Phase 3 run copied in by `phase2.py reuse`,
and its V1 is also the r=29 point of the receptive-field sweep. Only seeds < --seeds enter (the I5 extra seeds 3-4 are
reported in phase2_tests.md as a check).

Writes to --tables
  phase2_seam.tex     tab:seam: seam ratio and fold-harmonic error, V0 and V1, H8 sites + M5 areas
  phase2_fold.tex     fold-width sweep W = 12, 24, 48 (median over S1, S2, S5 of seed means)
  phase2_rf.tex       receptive-field sweep r = 13, 29, 61 with V0 as the no-D_s reference
  phase2_i5.tex       interpolation control I5 (S1, S2), band errors incl. < 2 h
  phase2_g1d.tex      1-D generator without fold (V14) vs V0 and V1
  phase2_tests.md/.csv  paired Wilcoxon on log ratios over (site, seed), Holm over the whole file
  phase2_runs.csv     every run with all scalar metrics
and to --figs: phase2_fold_spectrum.pdf/.png (|log PSD error| vs period, V0 and V1, one panel per fold width).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ship_ess.engine_a.metrics_v2 import _log_psd_pair  # noqa: E402

H8_SITES = ["S1", "S2", "S5"]
FOLDS = [("fold16x12", 12), ("fold8x24", 24), ("fold4x48", 48)]
BANDS = ["psd_>48h", "psd_24-48h", "psd_12-24h", "psd_6-12h", "psd_2-6h"]
BAND_TEX = {"psd_>48h": r"$>$48 h", "psd_24-48h": "24--48 h", "psd_12-24h": "12--24 h", "psd_6-12h": "6--12 h",
            "psd_2-6h": "2--6 h", "psd_<2h": r"$<$2 h"}
LOWER_IS_BETTER = ["seam_ratio", "fold_harmonic_err", "fold_excess", "psd_<2h", *BANDS, "lull_w1_h", "ramp_w1_1h",
                   "acf_err_48h", "w1"]
COLORS = {"V0": "#c0392b", "V1": "#1f5fa8"}           # as in figs_paper.py


def load(root):
    rows = []
    for f in glob.glob(os.path.join(root, "*", "*", "*", "*", "seed*.json")):
        d = json.load(open(f))
        if "metrics" not in d:                      # skip markers and claim placeholders
            continue
        tag, site, setting, var, seed = f[len(root):].strip("/").split("/")
        r = dict(tag=tag, site=site, setting=setting, var=var, seed=int(seed[4:-5]),
                 epoch=d.get("selected_epoch"), train_h=d["train_s"] / 3600, npz=f[:-5] + ".npz")
        r.update({k: v for k, v in d["metrics"].items() if isinstance(v, (int, float))})
        rows.append(r)
    return pd.DataFrame(rows)


def fmt(x, nd=2):
    return "--" if not np.isfinite(x) else f"{x:.{nd}f}"


def cell(g, m):
    """seed mean (sd) of metric m in group g"""
    v = g[m].dropna()
    return f"{v.mean():.2f} ({v.std(ddof=1):.2f})" if len(v) > 1 else fmt(v.mean())


def site_median(df, m):
    return df.groupby("site")[m].mean().median()


# ---------------------------------------------------------------- tables
def seam_table(df):
    rows = [("fold8x24", s, f"{s} / H8") for s in H8_SITES] + [("M5", s, f"{s} / M5") for s in ("DK1", "DK2")]
    out = []
    for tag, site, label in rows:
        g = df[(df.tag == tag) & (df.site == site)]
        g0, g1 = g[g["var"] == "V0"], g[g["var"] == "V1"]
        q95 = g["seam_ratio_null_q95"].iloc[0]
        out.append(f"{label} & {cell(g0, 'seam_ratio')} & {cell(g1, 'seam_ratio')} & {q95:.2f} & "
                   f"{cell(g0, 'fold_harmonic_err')} & {cell(g1, 'fold_harmonic_err')}\\\\")
    head = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
            r"& \multicolumn{3}{c}{$\rho_{\mathrm{seam}}$} & \multicolumn{2}{c}{Fold-harmonic error}\\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
            r"Site / setting & \fwgan & \ours & $q_{95}$ & \fwgan & \ours\\", r"\midrule"]
    return "\n".join(head + out + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def fold_table(df):
    cols = [("seam_ratio", r"$\rho_{\mathrm{seam}}$"), ("fold_harmonic_err", "fold-harm."),
            ("fold_excess", "fold excess"), ("psd_2-6h", "PSD 2--6 h"), ("lull_w1_h", "lull (h)")]
    lines = [r"\begin{tabular}{@{}cl" + "r" * len(cols) + "@{}}", r"\toprule",
             r"$W$ (h) & Model & " + " & ".join(c[1] for c in cols) + r"\\", r"\midrule"]
    for i, (tag, W) in enumerate(FOLDS):
        for var, name in (("V0", r"\fwgan"), ("V1", r"\ours")):
            g = df[(df.tag == tag) & (df["var"] == var)]
            lines.append((f"{W}" if var == "V0" else "") + f" & {name} & " +
                         " & ".join(fmt(site_median(g, m)) for m, _ in cols) + r"\\")
        if i < len(FOLDS) - 1:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def rf_rows(df):
    return [(r"\fwgan\ (no $\Ds$)", df[(df.tag == "fold8x24") & (df["var"] == "V0")]),
            (r"$r=13$", df[df.tag == "rf13"]),
            (r"$r=29$ (\ours)", df[(df.tag == "fold8x24") & (df["var"] == "V1")]),
            (r"$r=61$", df[df.tag == "rf61"])]


def rf_table(df):
    cols = BANDS + ["lull_w1_h", "ramp_w1_1h"]
    head = [BAND_TEX[b] for b in BANDS] + ["lull (h)", r"ramp 1 h ($\times10^{3}$)"]
    lines = [r"\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}", r"\toprule",
             r"& \multicolumn{5}{c}{Band PSD error $E_b$} & & \\", r"\cmidrule(lr){2-6}",
             "Discriminator & " + " & ".join(head) + r"\\", r"\midrule"]
    for name, g in rf_rows(df):
        vals = [site_median(g, m) * (1e3 if m == "ramp_w1_1h" else 1) for m in cols]
        lines.append(name + " & " + " & ".join(fmt(v) for v in vals) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def i5_table(df):
    cols = ["psd_<2h", "psd_2-6h", "psd_6-12h", "psd_12-24h", "psd_24-48h", "psd_>48h", "seam_ratio", "lull_w1_h"]
    head = [BAND_TEX[c] for c in cols[:6]] + [r"$\rho_{\mathrm{seam}}$", "lull (h)"]
    lines = [r"\begin{tabular}{@{}ll" + "r" * len(cols) + "@{}}", r"\toprule",
             r"& & \multicolumn{6}{c}{Band PSD error $E_b$} & & \\", r"\cmidrule(lr){3-8}",
             "Site & Model & " + " & ".join(head) + r"\\", r"\midrule"]
    for i, s in enumerate(("S1", "S2")):
        for var, name in (("V0", r"\fwgan"), ("V1", r"\ours")):
            g = df[(df.tag == "I5") & (df.site == s) & (df["var"] == var)]
            lines.append((s if var == "V0" else "") + f" & {name} & " +
                         " & ".join(fmt(g[m].mean()) for m in cols) + r"\\")
        if i == 0:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def g1d_table(df, g1d, v12):
    cols = ["seam_ratio", *BANDS, "acf_err_48h", "lull_w1_h", "w1"]
    head = [r"$\rho_{\mathrm{seam}}$"] + [BAND_TEX[b] for b in BANDS] + ["ACF 48 h", "lull (h)", r"$W_1$"]
    rows = [(r"\fwgan", df[(df.tag == "fold8x24") & (df["var"] == "V0")]),
            (r"\ours", df[(df.tag == "fold8x24") & (df["var"] == "V1")]),
            (r"folded $G$, $\Ds$ only (V9)", v12),
            (r"1-D $G$, $\Ds$ only (no fold)", g1d)]
    lines = [r"\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}", r"\toprule",
             r"& & \multicolumn{5}{c}{Band PSD error $E_b$} & & & \\", r"\cmidrule(lr){3-7}",
             "Model & " + " & ".join(head) + r"\\", r"\midrule"]
    for name, g in rows:
        lines.append(name + " & " + " & ".join(fmt(site_median(g, m), 3 if m in ("acf_err_48h", "w1") else 2)
                                              for m in cols) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- tests
def cliff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float((np.sign(a[:, None] - b[None, :])).mean())


def paired(a, b, m, label, ref, family):
    """Wilcoxon on log(a/b) over (site, seed) pairs present in both."""
    x = a.set_index(["site", "seed"])[m]
    y = b.set_index(["site", "seed"])[m]
    j = x.index.intersection(y.index)
    x, y = x.loc[j], y.loc[j]
    ok = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    lr = np.log(x[ok] / y[ok])
    p = wilcoxon(lr).pvalue if len(lr) >= 5 and (lr != 0).any() else np.nan
    wins = int((a.groupby("site")[m].median() < b.groupby("site")[m].median()).sum())
    return dict(family=family, comparison=label, ref=ref, metric=m, n=int(ok.sum()),
                ratio=float(np.exp(np.median(lr))), cliff=cliff(x[ok], y[ok]), p=p, wins=f"{wins}/{a.site.nunique()}")


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    idx = np.where(np.isfinite(p))[0]
    order = idx[np.argsort(p[idx])]
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - k) * p[i]))
        out[i] = run
    return out


# Test families (Holm within each; the paper's "within each hypothesis"). H1-seam is the primary H1 test.
FAMILIES = ("H1-seam", "H1-other", "I5", "H2", "Exp2.5", "Exp2.5-layout")


def tests(df, g1d, v12):
    v = lambda tag, var: df[(df.tag == tag) & (df["var"] == var)]  # noqa: E731
    rows = []
    for tag, W in FOLDS:                                           # H1: D_s removes the seam at every width
        rows.append(paired(v(tag, "V1"), v(tag, "V0"), "seam_ratio", f"V1 vs V0, W={W}", "V0", "H1-seam"))
    rows.append(paired(v("M5", "V1"), v("M5", "V0"), "seam_ratio", "V1 vs V0, M5", "V0", "H1-seam"))
    for tag, W in FOLDS:
        for m in ("fold_harmonic_err", "psd_2-6h", "lull_w1_h"):
            rows.append(paired(v(tag, "V1"), v(tag, "V0"), m, f"V1 vs V0, W={W}", "V0", "H1-other"))
    for m in ("fold_harmonic_err", "lull_w1_h"):
        rows.append(paired(v("M5", "V1"), v("M5", "V0"), m, "V1 vs V0, M5", "V0", "H1-other"))
    for m in ("psd_<2h", "psd_2-6h", "seam_ratio"):
        rows.append(paired(v("I5", "V1"), v("I5", "V0"), m, "V1 vs V0, I5", "V0", "I5"))
    r29 = v("fold8x24", "V1")                                      # H2: receptive field
    for tag in ("rf13", "rf61"):
        for m in ("psd_2-6h", "psd_6-12h", "psd_12-24h", "psd_24-48h", "lull_w1_h"):
            rows.append(paired(df[df.tag == tag], r29, m, f"{tag} vs r=29", "V1", "H2"))
    for ref in ("V0", "V1"):                                       # Exp 2.5: no fold
        for m in ("seam_ratio", "psd_2-6h", "psd_>48h", "acf_err_48h", "lull_w1_h"):
            rows.append(paired(g1d, v("fold8x24", ref), m, f"V14 vs {ref}", ref, "Exp2.5"))
    if len(v12):                                                   # same D, folded vs 1-D generator
        for m in ("seam_ratio", "psd_2-6h", "psd_>48h", "acf_err_48h", "lull_w1_h"):
            rows.append(paired(g1d, v12, m, "V14 vs V9 (code V12)", "V9", "Exp2.5-layout"))
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for fam in FAMILIES:
        i = t.family == fam
        t.loc[i, "p_holm"] = holm(t.loc[i, "p"].values)
    t["p_holm_all"] = holm(t["p"])
    return t


def tests_md(t, df_all, seeds):
    lines = ["# Phase 2 tests", "",
             f"Seeds 0-{seeds - 1}. Paired over (site, seed): Wilcoxon signed-rank on log(model/ref); ratio = "
             "exp(median log ratio), < 1 means the model has the lower (better) value. With 9 pairs the smallest "
             f"two-sided p is 0.0039 (0.031 with 6). p (Holm) is corrected within the family; p (Holm, all) over all "
             f"{int(t.p.notna().sum())} tests (supplement). Cliff = Cliff's delta of model vs ref (< 0: model lower). "
             "Wins = sites where the model's seed median is lower.", "",
             "| family | comparison | metric | n | ratio | Cliff | p | p (Holm) | p (Holm, all) | wins |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        lines.append(f"| {r.family} | {r.comparison} | {r.metric} | {r.n} | {r.ratio:.2f} | {r.cliff:+.2f} | "
                     f"{r.p:.4f} | {r.p_holm:.3f} | {r.p_holm_all:.3f} | {r.wins} |")
    i5 = df_all[df_all.tag == "I5"]
    if i5.seed.max() >= seeds:                                     # 5-seed check for I5
        lines += ["", "## I5 with all seeds (check)", ""]
        for m in ("psd_<2h", "psd_2-6h", "seam_ratio"):
            r = paired(i5[i5["var"] == "V1"], i5[i5["var"] == "V0"], m, "V1 vs V0, I5 (all seeds)", "V0", "I5")
            lines.append(f"- {m}: n={r['n']}, ratio {r['ratio']:.2f}, p={r['p']:.4f}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- figure
def spectrum_figure(df, data_root, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    real = {}
    for s in H8_SITES:
        z = np.load(os.path.join(data_root, f"{s}_H8.npz"))
        real[s] = z["X"][z["idx_test"]].reshape(len(z["idx_test"]), -1)
    T = next(iter(real.values())).shape[1]
    f = np.fft.rfftfreq(T, d=1.0)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
    for ax, (tag, W) in zip(axes, FOLDS):
        for k in range(T // W, T // 2 + 1, T // W):
            ax.axvline(f[k], color="#b8b8b8", lw=0.8, ls=":", zorder=0)
        for var in ("V0", "V1"):
            curves = []
            for _, r in df[(df.tag == tag) & (df["var"] == var)].iterrows():
                gen = np.load(r.npz)["gen"].reshape(-1, T)
                lr, lg = _log_psd_pair(real[r.site], gen)
                curves.append(np.abs(lg - lr))
            c = np.mean(curves, axis=0)
            ax.plot(f[1:], c[1:], color=COLORS[var], lw=1.6, label={"V0": "F-WGAN (V0)", "V1": "WGAN-SD (V1)"}[var])
        ax.set_xscale("log")
        ax.set_title(f"$W={W}$ h  ({T // W} rows)", fontsize=10)
        ax.set_xlabel("frequency (cycles/h)")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel(r"$|\log S_{\mathrm{gen}} - \log S_{\mathrm{real}}|$")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--g1d-root", required=True)
    ap.add_argument("--phase3-root", required=True, help="Phase 3 out (grid/<site>/H8/V12 = paper V9)")
    ap.add_argument("--data-root", default="data/v2/era5")
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--figs", default="results/figs")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args(argv)
    os.makedirs(a.tables, exist_ok=True)
    os.makedirs(a.figs, exist_ok=True)

    df_all = pd.concat([load(a.root), load(a.g1d_root)], ignore_index=True)
    df_all.drop(columns="npz").to_csv(os.path.join(a.tables, "phase2_runs.csv"), index=False)
    df = df_all[df_all.seed < a.seeds]
    g1d = df[df.tag == "g1d"]
    p3 = load(a.phase3_root)
    v12 = p3[(p3.tag == "grid") & (p3["var"] == "V12") & p3.site.isin(H8_SITES) & (p3.seed < a.seeds)]

    out = {"phase2_seam.tex": seam_table(df), "phase2_fold.tex": fold_table(df), "phase2_rf.tex": rf_table(df),
           "phase2_i5.tex": i5_table(df), "phase2_g1d.tex": g1d_table(df, g1d, v12)}
    for name, txt in out.items():
        with open(os.path.join(a.tables, name), "w") as fh:
            fh.write(txt)
    t = tests(df, g1d, v12)
    t.to_csv(os.path.join(a.tables, "phase2_tests.csv"), index=False)
    with open(os.path.join(a.tables, "phase2_tests.md"), "w") as fh:
        fh.write(tests_md(t, df_all, a.seeds))
    spectrum_figure(df, a.data_root, os.path.join(a.figs, "phase2_fold_spectrum"))
    counts = df.groupby(["tag", "var"]).size()
    print(counts.to_string())
    print(f"{len(df)} runs used ({len(df_all)} finished)")


if __name__ == "__main__":
    main()
