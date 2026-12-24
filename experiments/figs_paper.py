"""Three paper figures from saved samples and CSVs, CPU only.

    python experiments/figs_paper.py --gan-root runs/phase3/grid [--out results/figs]

fig_traces      three real test windows and three generated windows each from F-WGAN (V0) and WGAN-SD (V1), seed 0, site S1,
                setting H8; each set is drawn independently with a fixed RNG (seed 0), not paired and not picked by eye
fig_seam_profile  increment error e_t of the fold diagnostics (Section Evaluation): W1 between generated and real increments at
                position t over the test windows, divided by the sd of the real increments there; mean over seeds 0-2; S1, S2,
                S5 (as tab:seam); grey: real/real floor from two random halves of the test windows
fig_record      sizing regret against the number of training years (22 = H8, 11, 5, 2) at S1 and S5 for V0, V1, B1a, under
                both fuel curves (rows); dots are runs (mean over the nine operating cases), lines are medians; from
                phase5_runs*.csv, phase6_runs.csv and phase6_record_fuel2.csv (tables_phase6.py)

The --gan-root holds <site>/H8/<model>/seed<k>.npz (the Phase 3 grid).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wasserstein_distance  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
COL = {"V0": "#c0392b", "V1": "#1f5fa8", "B1_hist": "#4d4d4d", "real": "#000000"}
NAME = {"V0": "F-WGAN", "V1": "WGAN-SD", "B1_hist": "History (B1a)", "real": "Real (ERA5)"}
W = 24  # fold width (h), setting H8: 8 rows x 24 h

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 0.9, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})


def real_test(site):
    z = np.load(os.path.join(REPO, "data", "v2", "era5", f"{site}_H8.npz"))
    return z["X"][z["idx_test"]].reshape(len(z["idx_test"]), -1)


def gen(root, site, model, seed):
    return np.load(os.path.join(root, site, "H8", model, f"seed{seed}.npz"))["gen"].reshape(-1, 8 * W).astype(float)


def inc_error(g, r):
    dg, dr = np.diff(g, axis=1), np.diff(r, axis=1)
    return np.array([wasserstein_distance(dg[:, t], dr[:, t]) / dr[:, t].std() for t in range(dr.shape[1])])


def seam_lines(ax, T):
    for k in range(1, T // W):
        ax.axvline(k * W - 0.5, color="0.75", lw=0.5, ls=":", zorder=0)


def fig_traces(root, out, k=3):
    """k windows per model, each model's windows drawn independently with a fixed RNG (seed 0): not paired, not picked."""
    site = "S1"
    rng = np.random.default_rng(0)
    data = {"real": real_test(site), "V0": gen(root, site, "V0", 0), "V1": gen(root, site, "V1", 0)}
    picks = {m: rng.choice(len(x), k, replace=False) for m, x in data.items()}
    fig, axs = plt.subplots(3, k, figsize=(7.0, 4.0), sharex=True, sharey=True)
    t = np.arange(8 * W)
    for i, m in enumerate(data):
        for j, w in enumerate(picks[m]):
            ax = axs[i, j]
            seam_lines(ax, 8 * W)
            ax.plot(t, data[m][w], color=COL[m], lw=0.7)
            ax.set_ylim(-0.03, 1.03)
            ax.set_xlim(0, 8 * W - 1)
            ax.set_xticks([0, 48, 96, 144, 191])
        axs[i, 0].set_ylabel(f"{NAME[m]}\np.u.")
    for ax in axs[-1]:
        ax.set_xlabel("Hour")
    fig.tight_layout(h_pad=0.4, w_pad=0.4)
    save(fig, out, "fig_traces")
    return {m: v.tolist() for m, v in picks.items()}


def fig_seam_profile(root, out):
    sites = ("S1", "S2", "S5")
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    rng = np.random.default_rng(0)
    for ax, site in zip(axs, sites):
        r = real_test(site)
        p = rng.permutation(len(r))
        floor = inc_error(r[p[: len(r) // 2]], r[p[len(r) // 2:]])
        t = np.arange(len(floor))
        seam_lines(ax, 8 * W)
        ax.plot(t, floor, color="0.6", lw=0.7, label="Real vs real")
        for m in ("V0", "V1"):
            e = np.mean([inc_error(gen(root, site, m, s), r) for s in range(3)], axis=0)
            ax.plot(t, e, color=COL[m], label=NAME[m])
        ax.set_title(site, loc="left", fontsize=8, pad=2)
        ax.set_xlim(0, len(t) - 1)
        ax.set_xlabel("Increment position $t$ (h)")
    axs[0].set_ylabel("Increment error $e_t$")
    axs[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig_seam_profile")


def fig_record(tables, out):
    """Rows: the two fuel curves (paper curve; HOMER example curve). Columns: S1, S5."""
    base = pd.concat([pd.read_csv(os.path.join(tables, f)) for f in ("phase5_runs.csv", "phase5_runs_b1hist.csv")])
    base = base[base.seed < 3].assign(cond="base")
    d = pd.concat([base, pd.read_csv(os.path.join(tables, "phase6_runs.csv"))])
    d = d[d.cond.isin(["base", "half", "y5", "y2"]) & d.site.isin(["S1", "S5"]) & d.model.isin(["V0", "V1", "B1_hist"])]
    run1 = (d.groupby(["cond", "site", "model", "seed"]).regret.mean() * 100).reset_index()
    run2 = pd.read_csv(os.path.join(tables, "phase6_record_fuel2.csv"))
    years = {"base": 22, "half": 11, "y5": 5, "y2": 2}
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True, sharey=True)
    off = {"V0": -0.04, "V1": 0.0, "B1_hist": 0.04}
    for row, (run, curve) in enumerate(((run1, "fuel curve 0.08145/0.246"), (run2, "fuel curve 0.033/0.273"))):
        run = run.assign(years=run.cond.map(years))
        for col, site in enumerate(("S1", "S5")):
            ax = axs[row, col]
            for m in ("V0", "V1", "B1_hist"):
                s_ = run[(run.site == site) & (run.model == m)]
                ax.scatter(np.log2(s_.years) + off[m], s_.regret, s=7, color=COL[m], alpha=0.5, lw=0)
                med = s_.groupby("years").regret.median()
                ax.plot(np.log2(med.index) + off[m], med.values, color=COL[m], marker="o", ms=3, label=NAME[m])
            ax.set_title(f"{site}, {curve}", loc="left", fontsize=8, pad=2)
            if row == 1:
                ax.set_xlabel("Training years")
        axs[row, 0].set_ylabel("Regret (% of optimal cost)")
    axs[0, 0].set_xticks(np.log2([22, 11, 5, 2]), ["22", "11", "5", "2"])
    axs[0, 0].invert_xaxis()
    axs[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout(w_pad=0.8, h_pad=0.6)
    save(fig, out, "fig_record")


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gan-root", required=True)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "figs"))
    ap.add_argument("--tables", default=os.path.join(REPO, "results", "tables"))
    a = ap.parse_args()
    root = os.path.expanduser(a.gan_root)
    print("traces: windows", fig_traces(root, a.out))
    fig_seam_profile(root, a.out)
    fig_record(a.tables, a.out)
    print("done")


if __name__ == "__main__":
    main()
