"""Phase 5: decisions D1 (storage energy), D2 (reserve) and D4 (sizing regret) from saved samples, CPU only.

    python experiments/phase5_decisions.py --npz-root <phase3 grid> --npz-root <phase4 grid> --out <csv dir> [--workers 12]

Each --npz-root holds <site>/H8/<model>/seed<k>.npz (gen, idx_eval). For every run and every operating case (load L1-L3 x
wind penetration 0.3/0.6/1.0) it computes the regret of Eq. eq:regret against the real test windows, the relative error of the
P95 sequent-peak storage energy (phi = 0.3/0.5/0.7) and of the 1-h and 3-h down-ramp reserve. The installed capacity C is set
from the training-split capacity factor, so all models of a site face the same system. Writes phase5_runs.csv (one row per run x
case) and phase5_params.json (all assumptions). --fuel A B replaces the fuel curve (sensitivity case; use with --csv and
--params-json so the main results are not overwritten).
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ship_ess.engine_a import decisions as D  # noqa: E402

_REAL = {}


def real_site(data_root, site):
    if site not in _REAL:
        z = np.load(os.path.join(data_root, f"{site}_H8.npz"))
        X = z["X"].reshape(len(z["X"]), -1)
        te = z["idx_test"]
        xr, xbar = X[te], float(X[z["idx_train"]].mean())
        cases = {}
        for L in D.LOADS:
            load = D.load_profile(L, z["t_start"][te], X.shape[1])
            for pi in D.PENETRATION:
                C = pi / xbar
                cases[(L, pi)] = (load, C, D.cost_curve(xr, load, C))
        d1 = {phi: float(np.quantile(D.sequent_peak(xr, 1.0, phi, xbar), 0.95)) for phi in D.PHI}
        d2 = {h: D.reserve(xr, 1.0, h) for h in (1, 3)}
        _REAL[site] = (xbar, cases, d1, d2, len(te))
    return _REAL[site]


def one(args):
    path, data_root = args
    site, _, model, seed = path.split(os.sep)[-4:]
    xbar, cases, d1, d2, n = real_site(data_root, site)
    g = np.load(path)["gen"].reshape(n, -1).astype(float)
    base = dict(site=site, model=model, seed=int(seed[4:-4]))
    rows = []
    d1g = {phi: float(np.quantile(D.sequent_peak(g, 1.0, phi, xbar), 0.95)) for phi in D.PHI}
    d2g = {h: D.reserve(g, 1.0, h) for h in (1, 3)}
    extra = {f"d1_relerr_phi{phi}": d1g[phi] / d1[phi] - 1 for phi in D.PHI}
    extra.update({f"d2_relerr_{h}h": d2g[h] / d2[h] - 1 for h in (1, 3)})
    for (L, pi), (load, C, Jr) in cases.items():
        Jg = D.cost_curve(g, load, C)
        r, kg, kr = D.regret(Jg, Jr)
        rows.append(dict(base, load=L, pen=pi, regret=r, E_gen=D.PARAMS["e_grid"][kg],
                         E_real=D.PARAMS["e_grid"][kr], **extra))
    return rows


def _set_fuel(fa, fb):
    D.PARAMS["fuel_a"], D.PARAMS["fuel_b"] = fa, fb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", action="append", required=True)
    ap.add_argument("--data-root", default="data/v2/era5")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--models", nargs="*", default=None, help="only these model directories")
    ap.add_argument("--csv", default="phase5_runs.csv")
    ap.add_argument("--fuel", nargs=2, type=float, default=None, metavar=("A", "B"),
                    help="fuel curve: A L/h per kW rated, B L/kWh output (default: decisions.PARAMS)")
    ap.add_argument("--params-json", default="phase5_params.json")
    a = ap.parse_args()
    paths = sorted(p for r in a.npz_root for p in glob.glob(os.path.join(os.path.expanduser(r), "S*", "H8", "*", "seed*.npz"))
                   if int(os.path.basename(p)[4:-4]) < a.seeds
                   and (not a.models or p.split(os.sep)[-2] in a.models))
    print(f"{len(paths)} runs", flush=True)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    rows = []
    if a.fuel:
        _set_fuel(*a.fuel)
    with ProcessPoolExecutor(a.workers, initializer=_set_fuel if a.fuel else None, initargs=tuple(a.fuel or ())) as ex:
        for i, r in enumerate(ex.map(one, [(p, os.path.abspath(a.data_root)) for p in paths], chunksize=4), 1):
            rows += r
            if i % 24 == 0:
                print(f"{i}/{len(paths)}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, a.csv), index=False)
    P = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in D.PARAMS.items()}
    P.update(phi=D.PHI, penetration=D.PENETRATION, loads=D.LOADS)
    json.dump(P, open(os.path.join(a.out, a.params_json), "w"), indent=1)
    print("done", len(rows), "rows")


if __name__ == "__main__":
    main()
