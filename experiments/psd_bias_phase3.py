"""Phase 3: signed log-PSD bias per period band, generated vs real test windows.

    python experiments/psd_bias_phase3.py --npz-root <dir with S*/H8/<code>/seed*.npz> \
        [--data-root data/v2/era5] [--tables results/tables] [--figs results/figs]

The band-PSD metric in metrics_v2 is unsigned (mean |log real - log gen|), so a model whose spectrum is too
rough and one that is too smooth can score alike. This script keeps the sign:
    bias(band) = mean over rfft bins in band of log(PSD_gen / PSD_real)    (> 0 too much power, < 0 too smooth)
It also reports the 1-h step std ratio (gen / real). Seeds are averaged per site.

Writes
  phase3_psd_bias.csv     every (variant, site, seed, band) bias + step-std ratio
  phase3_psd_bias.tex     body of a table: 2-6 h bias per site (seed mean), all variants
  figs/phase3_psd_bias.pdf/.png   small multiples, one panel per site: bias vs band for V0, V1, V5
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ship_ess.engine_a.metrics_v2 import mean_psd  # noqa: E402
from ship_ess.engine_a.results_v2 import CODE_TO_PAPER, PAPER_LABEL, PAPER_ORDER  # noqa: E402

SITES = [f"S{i}" for i in range(1, 9)]
SITE_NAME = {"S1": "Gulf of Oman", "S2": "Persian Gulf", "S3": "Arabian Sea", "S4": "Red Sea",
             "S5": "North Sea", "S6": "Baltic", "S7": "C. Mediterranean", "S8": "Trop. Atlantic"}
BANDS = [(">48h", 48, np.inf), ("24-48h", 24, 48), ("12-24h", 12, 24), ("6-12h", 6, 12), ("2-6h", 2, 6)]
FIG_VARIANTS = [("V0", "#c0392b", "o"), ("V1", "#1f5fa8", "s"), ("V5", "#1b9e77", "^")]  # V0, V1 as in figs_paper.py


def flat(X):
    return X.reshape(len(X), -1)


def band_bias(real, gen, dt_hours=1.0):
    T = real.shape[1]
    f = np.fft.rfftfreq(T, d=dt_hours)
    period = np.full_like(f, np.inf)
    period[f > 0] = 1.0 / f[f > 0]
    sr, sg = mean_psd(real), mean_psd(gen)
    eps = 1e-9 * sr[1:].mean() + 1e-300
    d = np.log(sg + eps) - np.log(sr + eps)
    return {name: float(d[(f > 0) & (period >= lo) & (period < hi)].mean()) for name, lo, hi in BANDS}


def compute(npz_root, data_root, seeds):
    rows = []
    for s in SITES:
        z = np.load(os.path.join(data_root, f"{s}_H8.npz"))
        real = flat(z["X"][z["idx_test"]])
        step_real = np.diff(real, axis=1).std()
        for code, paper in CODE_TO_PAPER.items():
            for k in seeds:
                p = os.path.join(npz_root, s, "H8", code, f"seed{k}.npz")
                if not os.path.exists(p):
                    continue
                gen = flat(np.load(p)["gen"])
                b = band_bias(real, gen)
                ratio = float(np.diff(gen, axis=1).std() / step_real)
                for band, v in b.items():
                    rows.append({"variant": paper, "code": code, "site": s, "seed": k, "band": band,
                                 "bias": v, "step_std_ratio": ratio})
    df = pd.DataFrame(rows)
    df["variant"] = pd.Categorical(df["variant"], PAPER_ORDER, ordered=True)
    return df


def table_tex(df):
    t = (df[df.band == "2-6h"].groupby(["variant", "site"], observed=True)["bias"].mean()
         .unstack("site").reindex(columns=SITES))
    lines = [r"\begin{tabular}{@{}l" + "r" * len(SITES) + "r@{}}", r"\toprule",
             "Variant & " + " & ".join(SITES) + r" & mean $|\cdot|$\\", r"\midrule"]
    for v, r in t.iterrows():
        cells = [("0.00" if abs(x) < 0.005 else f"{x:+.2f}").replace("-", "$-$") for x in r.values]
        lines.append(f"{PAPER_LABEL[v]} & " + " & ".join(cells) + f" & {np.abs(r.values).mean():.2f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def figure(df, out_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    bands = [b[0] for b in BANDS]
    x = np.arange(len(bands))
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6), sharex=True, sharey=True)
    for ax, s in zip(axes.flat, SITES):
        ax.axhline(0, color="#999999", lw=0.8, zorder=0)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
        for v, col, mk in FIG_VARIANTS:
            d = df[(df.site == s) & (df.variant == v)].groupby("band")["bias"]
            m, lo, hi = (d.mean().reindex(bands), d.min().reindex(bands), d.max().reindex(bands))
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(x, m, color=col, lw=1.5, marker=mk, ms=4, label=PAPER_LABEL[v].split()[0])
        ax.set_title(f"{s} {SITE_NAME[s]}", fontsize=8, color="#191919")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes[1]:
        ax.set_xticks(x, bands, rotation=45, ha="right")
        ax.set_xlabel("Period band")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\log(\mathrm{PSD_{gen}}/\mathrm{PSD_{real}})$")
    h, l = axes[0, 0].get_legend_handles_labels()
    labels = {"V0": "F-WGAN (V0)", "V1": "WGAN-SD (V1)", "V5": r"V5 $\mathcal{L}_\mathrm{PSD}$"}
    fig.legend(h, [labels[k] for k in l], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_base}.{ext}", dpi=300, bbox_inches="tight")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", required=True)
    ap.add_argument("--data-root", default="data/v2/era5")
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--figs", default="results/figs")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args(argv)
    os.makedirs(a.tables, exist_ok=True)
    os.makedirs(a.figs, exist_ok=True)
    df = compute(a.npz_root, a.data_root, range(a.seeds))
    n = df.groupby(["variant", "site", "seed"], observed=True).ngroups
    df.sort_values(["variant", "site", "seed", "band"]).to_csv(os.path.join(a.tables, "phase3_psd_bias.csv"), index=False)
    with open(os.path.join(a.tables, "phase3_psd_bias.tex"), "w") as f:
        f.write(f"% signed 2-6 h log-PSD bias, seed mean, {n} runs\n" + table_tex(df))
    figure(df, os.path.join(a.figs, "phase3_psd_bias"))
    print(f"{n} runs; wrote {a.tables}/phase3_psd_bias.* and {a.figs}/phase3_psd_bias.pdf/.png")


if __name__ == "__main__":
    main()
