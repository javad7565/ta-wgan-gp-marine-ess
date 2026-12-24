"""Phase 5 tables (Results IV) from phase5_decisions.py output and the run records.

    python experiments/tables_phase5.py --csv <phase5_runs.csv> [--csv <more.csv>] --records <phase3 out> --records <phase4 out>
        [--tables results/tables]

Writes
  phase5_regret.tex   regret (% of the optimal cost on the real windows) by wind penetration, and the relative errors of the
                      P95 firming storage E^req (phi = 0.5) and of the 1-h / 3-h reserve; median over sites of per-site seed means
  phase5_corr.tex     Spearman rho between each intrinsic metric and regret, computed within each site and averaged over the
                      eight sites, with a 95 % bootstrap interval over sites; all models, and the GAN variants only
  phase5_tests.md     paired Wilcoxon tests on per-run regret (mean over the nine operating cases)
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ship_ess.engine_a.results_v2 import CODE_TO_PAPER  # noqa: E402

MAIN = [("V1", r"\ours"), ("V0", r"\fwgan\ (B4)"), ("B1_hist", "Historical windows (B1a)"),
        ("B1_sb", "Block bootstrap (B1b)"), ("B2_copula", "Gaussian copula (B2)"), ("B3_ar", "Seasonal AR (B3)")]
CORR = [("ramp_w1_1h", r"Ramp $\Wone$ 1\,h"), ("lull_w1_h", r"Lull $\Wone$"), ("psd_2-6h", r"$E_{2\text{--}6\,\mathrm{h}}$"),
        ("surplus_w1_h", r"Surplus $\Wone$"), ("variogram_score", "Variogram score"), ("acf_err_48h", "ACF error"),
        ("energy_score", "Energy score"), ("psd_>48h", r"$E_{>48\,\mathrm{h}}$"), ("w1", r"Marginal $\Wone$"),
        ("cf_err", "Capacity-factor error"), ("coverage", "Coverage")]


def records(roots):
    rows = []
    for root in roots:
        for f in glob.glob(os.path.join(os.path.expanduser(root), "grid", "*", "H8", "*", "seed*.json")):
            if f.endswith(".learned.json"):
                continue
            rec = json.load(open(f))
            if "metrics" in rec:
                r = dict(model=rec["model"], site=rec["meta"]["site"], seed=rec["seed"])
                r.update({k: v for k, v in rec["metrics"].items() if isinstance(v, (int, float))})
                rows.append(r)
    return pd.DataFrame(rows).set_index(["model", "site", "seed"])


def site_rho(j, m, sites):
    out = []
    for s in sites:
        g = j.xs(s, level="site")[[m, "regret"]].dropna()
        ok = len(g) > 5 and g[m].nunique() > 1 and g["regret"].nunique() > 1
        out.append(spearmanr(g[m], g["regret"]).statistic if ok else np.nan)
    return np.array(out)


def rho_ci(v, rng, n=4000):
    v = v[np.isfinite(v)]
    bs = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="append", required=True)
    ap.add_argument("--records", action="append", required=True)
    ap.add_argument("--tables", default="results/tables")
    a = ap.parse_args()
    d = pd.concat([pd.read_csv(c) for c in a.csv], ignore_index=True)
    sites = sorted(d.site.unique())
    run = d.groupby(["model", "site", "seed"])
    reg = run["regret"].mean()
    first = run.first()

    # ---- regret / D1 / D2 table
    by_pen = d.groupby(["model", "pen", "site"])["regret"].mean().groupby(["model", "pen"]).median().unstack() * 100
    allc = reg.groupby(["model", "site"]).mean().groupby("model").median() * 100
    err = first[["d1_relerr_phi0.5", "d2_relerr_1h", "d2_relerr_3h"]].abs().groupby(["model", "site"]).mean() \
        .groupby("model").median() * 100
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r"& \multicolumn{4}{c}{Regret (\%)} & \multicolumn{3}{c}{Relative error (\%)}\\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}",
             r"Model & $\pi=0.3$ & $\pi=0.6$ & $\pi=1.0$ & all & $E^{\mathrm{req}}_{95}$ & $R_{1}$ & $R_{3}$\\", r"\midrule"]
    for m, name in MAIN:
        p = by_pen.loc[m]
        lines.append(f"{name} & {p[0.3]:.2f} & {p[0.6]:.2f} & {p[1.0]:.2f} & {allc[m]:.2f} & "
                     f"{err.loc[m, 'd1_relerr_phi0.5']:.1f} & {err.loc[m, 'd2_relerr_1h']:.1f} & "
                     f"{err.loc[m, 'd2_relerr_3h']:.1f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.tables, "phase5_regret.tex"), "w").write("\n".join(lines) + "\n")

    # ---- metric vs regret
    j = records(a.records).join(reg, how="inner")
    rng = np.random.default_rng(0)
    gan = j[j.index.get_level_values("model").str.startswith("V")]
    lines = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
             r"Intrinsic metric & All models & GAN variants only\\", r"\midrule"]
    md = []
    for m, name in CORR:
        if m not in j.columns:
            continue
        r1, r2 = rho_ci(site_rho(j, m, sites), rng), rho_ci(site_rho(gan, m, sites), rng)
        f2 = lambda x: f"{x:.2f}".replace("-", "$-$")  # noqa: E731
        lines.append(f"{name} & {f2(r1[0])} [{f2(r1[1])}, {f2(r1[2])}] & {f2(r2[0])} [{f2(r2[1])}, {f2(r2[2])}]\\\\")
        md.append(f"| {m} | {r1[0]:.3f} [{r1[1]:.3f}, {r1[2]:.3f}] | {r2[0]:.3f} [{r2[1]:.3f}, {r2[2]:.3f}] |")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.tables, "phase5_corr.tex"), "w").write("\n".join(lines) + "\n")

    # ---- tests
    out = ["# Phase 5 tests", "",
           f"Runs: {reg.groupby('model').size().to_dict()}", "",
           "Per-run regret = mean over 9 operating cases (3 loads x 3 penetrations). Paired over (site, seed); Wilcoxon on "
           "the difference (log-ratios are undefined because many regrets are 0).", "",
           "| model | ref | n | median diff (pp) | p | sites lower |", "|---|---|---|---|---|---|"]
    for m, ref in [("V1", "V0"), ("B1_hist", "V1"), ("B1_hist", "V0"), ("V1", "B3_ar"), ("V1", "B1_sb"), ("V1", "B2_copula")]:
        x = pd.concat([reg.xs(m, level="model").rename("a"), reg.xs(ref, level="model").rename("b")], axis=1,
                      join="inner").dropna()
        diff = x["a"] - x["b"]
        sm = x.groupby(level="site").mean()
        out.append(f"| {m} | {ref} | {len(x)} | {100 * diff.median():+.3f} | {wilcoxon(diff).pvalue:.4g} | "
                   f"{int((sm['a'] < sm['b']).sum())}/{len(sm)} |")
    out += ["", "Share of (run, case) with regret > 0: " + f"{(d.regret > 1e-12).mean():.3f}", "",
            "Regret by model (all cases, median over sites of seed means, %):", "",
            "```", (reg.groupby(["model", "site"]).mean().groupby("model").median() * 100)
            .rename(index=CODE_TO_PAPER).sort_values().round(3).to_string(), "```", "",
            "| metric | rho all [95 % CI] | rho GAN only |", "|---|---|---|", *md]
    open(os.path.join(a.tables, "phase5_tests.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
