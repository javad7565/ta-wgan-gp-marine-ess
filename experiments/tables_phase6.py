"""Phase 6 sensitivity table: sizing regret of F-WGAN (V0), WGAN-SD (V1) and historical windows (B1_hist) under H8 and under
each Phase 6 condition (build_phase6.py), CPU only.

    python experiments/tables_phase6.py --gan-root runs/phase6 --b1-root runs/phase6_b1 \
        [--out results/tables] [--workers 6]

Regret is computed exactly as in Phase 5 (phase5_decisions.one: nine operating cases, mean per run) against the real test windows
of the condition's own data. The H8 reference values are read from phase5_runs.csv / phase5_runs_b1hist.csv. A cell is the median
over seeds 0-2 of the per-run regret, in % of the optimal cost. Writes phase6_sens.tex (table body), phase6_runs.csv (every run x
case), phase6_summary.csv, phase6_intrinsic.csv, and for the second fuel curve FUEL2
(needs phase5_runs_fuel2.csv from `phase5_decisions.py --fuel 0.033 0.273 --csv phase5_runs_fuel2.csv`) the row "fuel" of the table
plus phase6_runs_fuel2.csv and phase6_record_fuel2.csv (per-run regret by record length; base = H8) (median 2-6 h PSD, 1-h ramp and lull errors).
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import phase5_decisions as P5  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONDS = (  # cond, limitation, test, sites
    ("qm", "ERA5 underestimates strong offshore winds~\\cite{gandoin2024era5offshore}", "ERA5 quantile-mapped to CERRA~\\cite{ridal2024cerra}", ("S5",)),
    ("deck", "Hub height of 100\\,m", "deck-height turbine (30\\,m)", ("S1", "S5")),
    ("fuel", "One generator fuel curve~\\cite{dufolopez2024shortterm}",
     "HOMER example curve, 0.033 and 0.273~\\cite{homer2026fuelcurve}", ("S1", "S5")),
    ("half", "Length of the training record (22 years)", "11 training years (2005--2015)", ("S1", "S5")),
    ("y5", "", "5 training years (2011--2015)", ("S1", "S5")),
    ("y2", "", "2 training years (2014--2015)", ("S1", "S5")),
)
FUEL2 = (0.033, 0.273)  # second fuel curve: L/h per kW rated, L/kWh output (HOMER manual example)
RECORD = ("half", "y5", "y2")
MODELS = (("V0", r"\fwgan"), ("V1", r"\ours"), ("B1_hist", "B1a"))


def _runs(cond, gan_root, b1_root, sites):
    pats = [os.path.join(gan_root, f"p6{cond}", s, "H8", m, "seed[0-2].npz") for s in sites for m in ("V0", "V1")]
    pats += [os.path.join(b1_root, cond, "grid", s, "H8", "B1_hist", "seed[0-2].npz") for s in sites]
    return sorted(p for pat in pats for p in glob.glob(pat))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gan-root", required=True)
    ap.add_argument("--b1-root", default=os.path.expanduser("runs/phase6_b1"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "tables"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    def regrets(conds, fuel=None):
        rows = []
        for cond, _, _, sites in CONDS:
            if cond not in conds:
                continue
            paths = _runs(cond, os.path.expanduser(a.gan_root), os.path.expanduser(a.b1_root), sites)
            droot = os.path.join(REPO, "data", "v2", "phase6", cond, "era5")
            P5._REAL.clear()
            if fuel:
                P5._set_fuel(*fuel)
            with ProcessPoolExecutor(a.workers, initializer=P5._set_fuel if fuel else None, initargs=tuple(fuel or ())) as ex:
                for r in ex.map(P5.one, [(p, droot) for p in paths]):
                    rows += [dict(x, cond=cond) for x in r]
            print(f"{cond}{' fuel2' if fuel else ''}: {len(paths)} runs", flush=True)
        return pd.DataFrame(rows)

    run = regrets({c for c, *_ in CONDS} - {"fuel"})
    run.to_csv(os.path.join(a.out, "phase6_runs.csv"), index=False)
    # second fuel curve: the H8 runs come from phase5_decisions.py --fuel (phase5_runs_fuel2.csv); the record-length runs here
    run2 = regrets(set(RECORD), FUEL2)
    run2.to_csv(os.path.join(a.out, "phase6_runs_fuel2.csv"), index=False)
    base = pd.concat([pd.read_csv(os.path.join(a.out, f)) for f in ("phase5_runs.csv", "phase5_runs_b1hist.csv")])
    base = base[base.seed < 3].assign(cond="base")
    base2 = pd.read_csv(os.path.join(a.out, "phase5_runs_fuel2.csv"))
    base2 = base2[(base2.seed < 3) & base2.site.isin(["S1", "S5"]) & base2.model.isin(["V0", "V1", "B1_hist"])]
    per2 = (pd.concat([base2.assign(cond="base"), run2]).groupby(["cond", "site", "model", "seed"]).regret.mean() * 100)
    per2.reset_index().to_csv(os.path.join(a.out, "phase6_record_fuel2.csv"), index=False)
    per_run = (pd.concat([base, run, base2.assign(cond="fuel")]).groupby(["cond", "site", "model", "seed"]).regret.mean()
               * 100).reset_index()
    med = per_run.groupby(["cond", "site", "model"]).regret.agg(["median", "count"]).reset_index()
    med.to_csv(os.path.join(a.out, "phase6_summary.csv"), index=False)

    def cell(cond, site, model):
        b = med[(med.cond == "base") & (med.site == site) & (med.model == model)]
        c = med[(med.cond == cond) & (med.site == site) & (med.model == model)]
        if b.empty or c.empty:
            return "--"
        return f"{b['median'].iloc[0]:.2f}\\,$\\to$\\,{c['median'].iloc[0]:.2f}" + ("" if c["count"].iloc[0] == 3 else "$^*$")

    lines = []
    for cond, lim, test, sites in CONDS:
        for i, s in enumerate(sites):
            first = (lim, test) if i == 0 else ("", "")
            lines.append(" & ".join([*first, s] + [cell(cond, s, m) for m, _ in MODELS]) + r"\\")
        lines.append(r"\addlinespace")
    head = (r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}Xcccc@{}}" "\n"
            r"\toprule" "\n" r"Limitation & Sensitivity test & Site & " + " & ".join(n for _, n in MODELS) + r"\\" "\n"
            r"\midrule" "\n")
    body = head + "\n".join(lines[:-1]) + "\n" + r"\bottomrule" "\n" r"\end{tabularx}" "\n"
    open(os.path.join(a.out, "phase6_sens.tex"), "w").write(body)
    # intrinsic outcome measures of the pre-stated short-record test (median over seeds 0-2), from the run records
    keys = ("psd_2-6h", "ramp_w1_1h", "lull_w1_h")
    irows = []
    for cond, _, _, sites in CONDS:
        for p in _runs(cond, os.path.expanduser(a.gan_root), os.path.expanduser(a.b1_root), sites):
            m = json.load(open(p[:-4] + ".json")).get("metrics")
            if m:
                parts = p.split(os.sep)
                irows.append(dict(cond=cond, site=parts[-4], model=parts[-2], seed=int(parts[-1][4]), **{k: m[k] for k in keys}))
    intr = pd.DataFrame(irows).groupby(["cond", "site", "model"])[list(keys)].median().reset_index()
    intr.to_csv(os.path.join(a.out, "phase6_intrinsic.csv"), index=False)
    print(intr.round(3).to_string())
    print(med.pivot_table(index=["cond", "site"], columns="model", values="median").round(3).to_string())


if __name__ == "__main__":
    main()
