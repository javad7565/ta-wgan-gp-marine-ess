"""Two comparison figures from saved samples and records, CPU only.

    python experiments/figs_compare.py --gan-root runs/phase3/grid --b1-root runs/phase4/grid [--out DIR] [--tables DIR]

fig_distribution  distribution of normalized power, ensemble-mean autocorrelation and power spectrum of the real test windows, F-WGAN,
                  WGAN-SD and historical windows at S1 and S5 (setting H8); the samples of seeds 0-2 are pooled
fig_sites         1-h ramp distance, lull distance, 1-h reserve error and sizing regret at each of the eight sites for the same three
                  models; markers: mean over three seeds, lines: seed range (phase4_runs.csv, phase5_runs*.csv)
"""
import argparse
import os

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figs_paper import COL, NAME, REPO, gen, plt, real_test, save
from ship_ess.engine_a.metrics_v2 import mean_acf, mean_psd

MODELS = ("V0", "V1", "B1_hist")
STYLE = {"real": "-", "V0": (0, (5, 1.5)), "V1": "-", "B1_hist": (0, (1.2, 1.2))}
MARK = {"V0": "o", "V1": "s", "B1_hist": "^"}


def fig_distribution(gan, b1, out, sites=("S1", "S5")):
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.2))
    lags = np.arange(1, 49)
    for i, site in enumerate(sites):
        data = {"real": real_test(site).astype(float)}
        for m in MODELS:
            data[m] = np.concatenate([gen(b1 if m == "B1_hist" else gan, site, m, k) for k in range(3)])
        for m, x in data.items():
            kw = dict(color=COL[m], ls=STYLE[m], lw=1.6 if m == "real" else 1.1, label=NAME[m], zorder=1 if m == "real" else 2)
            q = np.linspace(0, 1, 401)
            axs[i, 0].plot(q, np.searchsorted(np.sort(x.ravel()), q, side="right") / x.size, **kw)
            axs[i, 1].plot(lags, mean_acf(x, lags), **kw)
            f = np.fft.rfftfreq(x.shape[1])[1:]
            axs[i, 2].loglog(1 / f, mean_psd(x)[1:], **kw)
        axs[i, 0].set_ylabel(f"{site}\nCumulative probability")
        axs[i, 1].set_ylabel("Autocorrelation")
        axs[i, 2].set_ylabel("Power spectrum")
        axs[i, 2].invert_xaxis()
        axs[i, 2].axvspan(2, 6, color="0.93", zorder=0, lw=0)
        axs[i, 2].set_xticks([100, 24, 6, 2], ["100", "24", "6", "2"])
        axs[i, 2].minorticks_off()
        axs[i, 0].set_ylim(0, 1.01)
        axs[i, 1].set_xticks([0, 12, 24, 36, 48])
    for ax, t in zip(axs[1], ("Normalized power", "Lag (h)", "Period (h)")):
        ax.set_xlabel(t)
    fig.tight_layout(h_pad=0.6, w_pad=0.8, rect=(0, 0, 1, 0.95))
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, frameon=False, loc="upper center", handlelength=3)
    save(fig, out, "fig_distribution")


def fig_sites(tables, out):
    r = pd.read_csv(os.path.join(tables, "phase4_runs.csv"))
    g = pd.read_csv(os.path.join(tables, "phase3_runs.csv")).assign(model=lambda d: d["code"])
    keep = ["site", "model", "seed", "ramp_w1_1h", "lull_w1_h"]
    r = pd.concat([g.loc[g.model.isin(["V0", "V1"]), keep], r.loc[r.model == "B1_hist", keep]])
    d = pd.concat([pd.read_csv(os.path.join(tables, f)) for f in ("phase5_runs.csv", "phase5_runs_b1hist.csv")])
    d = d[d.model.isin(MODELS)].assign(res=lambda x: x.d2_relerr_1h.abs() * 100, reg=lambda x: x.regret * 100)
    r = r.merge(d.groupby(["site", "model", "seed"])[["res", "reg"]].mean().reset_index(), on=["site", "model", "seed"], validate="1:1")
    assert len(r) == 72, len(r)
    r["ramp_w1_1h"] *= 1e3
    panels = (("ramp_w1_1h", r"1-h ramp distance ($\times10^{3}$)"), ("lull_w1_h", "Lull distance (h)"),
              ("res", "1-h reserve error (%)"), ("reg", "Sizing regret (% of cost)"))
    sites = sorted(r.site.unique())
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.0), sharex=True)
    for ax, (c, t) in zip(axs.ravel(), panels):
        for j, m in enumerate(MODELS):
            s = r[r.model == m].groupby("site")[c].agg(["mean", "min", "max"]).loc[sites]
            x = np.arange(len(sites)) + (j - 1) * 0.22
            ax.vlines(x, s["min"], s["max"], color=COL[m], lw=0.9, alpha=0.6)
            ax.scatter(x, s["mean"], color=COL[m], marker=MARK[m], s=17, lw=0, zorder=3, clip_on=False)
        ax.set_title(t, loc="left", fontsize=8, pad=3)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="0.9", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xticks(range(len(sites)), sites)
        for k in range(1, len(sites)):
            ax.axvline(k - 0.5, color="0.93", lw=0.5, zorder=0)
    fig.tight_layout(h_pad=0.8, w_pad=1.0, rect=(0, 0, 1, 0.95))
    fig.legend([Line2D([], [], color=COL[m], marker=MARK[m], ms=4.5, lw=0.9) for m in MODELS], [NAME[m] for m in MODELS], ncol=3,
               frameon=False, loc="upper center")
    save(fig, out, "fig_sites")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gan-root", required=True)
    ap.add_argument("--b1-root", required=True)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "figs"))
    ap.add_argument("--tables", default=os.path.join(REPO, "results", "tables"))
    a = ap.parse_args()
    fig_distribution(a.gan_root, a.b1_root, a.out)
    r = fig_sites(a.tables, a.out)
    m = r.groupby(["site", "model"])[["ramp_w1_1h", "lull_w1_h", "res", "reg"]].mean().unstack()
    print(m.round(2).to_string())
    for c in ("ramp_w1_1h", "lull_w1_h", "res", "reg"):
        print(c, "sites with a lower mean: V1<V0", int((m[c]["V1"] < m[c]["V0"]).sum()), " V1<B1a", int((m[c]["V1"] < m[c]["B1_hist"]).sum()))


if __name__ == "__main__":
    main()
