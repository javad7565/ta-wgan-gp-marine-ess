"""Cross-product test: samples of models trained on ERA5 (H8) scored against the ECMWF IFS analysis test windows.

    python experiments/ifs_crossproduct.py --npz-root <phase3 grid> --npz-root <phase4 grid> [--models V0 V1 B1_sb ...]

The IFS test block covers the same 2019-2023 days as the ERA5 test block. Each model's saved samples are scored once against
ERA5-test (as in the main tables) and once against IFS-test; the reference row "ERA5 test" scores the real ERA5 test windows
against IFS-test, i.e. the floor set by the difference between the two products. Writes ifs_crossproduct.csv and .md.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ship_ess.engine_a.metrics_v2 import compute_all_v2  # noqa: E402

SITES = [f"S{i}" for i in range(1, 9)]
KEEP = ["w1", "acf_err_48h", "ramp_w1_1h", "psd_2-6h", "psd_>48h", "lull_w1_h", "seam_ratio"]


def test_windows(root, site):
    z = np.load(os.path.join(root, f"{site}_H8.npz"))
    return z["X"][z["idx_test"]]


def score(real, gen):
    m = compute_all_v2(real, gen, 1.0, fold_w=24, include_scores=False)
    return {k: m[k] for k in KEEP}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", action="append", required=True)
    ap.add_argument("--era5", default="data/v2/era5")
    ap.add_argument("--ifs", default="data/v2/ecmwf_ifs")
    ap.add_argument("--models", nargs="+", default=["V0", "V1", "B1_sb", "B2_copula", "B3_ar"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args()
    rows = []
    for s in SITES:
        era, ifs = test_windows(a.era5, s), test_windows(a.ifs, s)
        rows.append(dict(site=s, model="ERA5 test", seed=-1, target="IFS", **score(ifs, era)))
        for m in a.models:
            for k in range(a.seeds):
                p = [q for r in a.npz_root for q in glob.glob(os.path.join(os.path.expanduser(r), s, "H8", m, f"seed{k}.npz"))]
                if not p:
                    continue
                g = np.load(p[0])["gen"]
                for tgt, real in (("ERA5", era), ("IFS", ifs)):
                    rows.append(dict(site=s, model=m, seed=k, target=tgt, **score(real, g)))
        print(s, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "ifs_crossproduct.csv"), index=False)
    med = df.groupby(["model", "target", "site"])[KEEP].mean().groupby(["model", "target"]).median()
    with open(os.path.join(a.out, "ifs_crossproduct.md"), "w") as f:
        f.write("# Cross-product test (median over 8 sites of seed means)\n\n" + "```\n" + med.round(4).to_string() + "\n```\n")
    print(med.round(4).to_string())


if __name__ == "__main__":
    main()
