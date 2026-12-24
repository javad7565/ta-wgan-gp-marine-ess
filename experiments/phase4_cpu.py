"""Phase 4, CPU baselines: B1 historical windows (B1_hist) and stationary block bootstrap (B1_sb), B2 Gaussian copula, B3 seasonal AR on probit power.

    python experiments/phase4_cpu.py --out runs/phase4 [--data-root data/v2/era5] [--workers 12]

Setting H8 at the eight sites, seeds 0-2 (as Phase 3), test split, train_prior labels. Records and samples go to
<out>/grid/<site>/H8/<model>/seed<k>.{json,npz}, the same layout as Phase 3, so the table and decision scripts read both.
A run whose record exists is skipped. No GPU is used (CUDA_VISIBLE_DEVICES is cleared).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

SITES = [f"S{i}" for i in range(1, 9)]
MODELS = ("B1_hist", "B1_sb", "B2_copula", "B3_ar")
SETTING = "H8"


def one(spec):
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    import numpy as np
    from ship_ess.engine_a.experiment_v2 import run_one
    base = os.path.join(spec["data_root"], f"{spec['site']}_{SETTING}")
    man = json.load(open(base + ".json"))
    d = np.load(base + ".npz")
    data = {k: d[k] for k in d.files}
    data["meta"] = {"site": spec["site"], "setting": SETTING, "h": man["h"], "w": man["w"],
                    "dt_hours": man["dt_hours"], "stride": man["stride_steps"],
                    "source_dt_hours": None, "data_file": base + ".npz"}
    t0 = time.time()
    rec = run_one(data, spec["model"], spec["seed"], os.path.join(spec["out"], "grid", spec["site"], SETTING),
                  eval_split="test", device="cpu")
    return spec, time.time() - t0, rec["metrics"]["lull_w1_h"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default="data/v2/era5")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--sites", nargs="+", default=SITES)
    a = ap.parse_args()
    a.out = os.path.expanduser(a.out)
    jobs = [dict(site=s, model=m, seed=k, out=a.out, data_root=os.path.abspath(a.data_root))
            for m in a.models for s in a.sites for k in range(a.seeds)]
    todo = [j for j in jobs if not os.path.exists(
        os.path.join(a.out, "grid", j["site"], SETTING, j["model"], f"seed{j['seed']}.json"))]
    print(f"{len(todo)} of {len(jobs)} runs to do", flush=True)
    failed = []
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, j): j for j in todo}
        for i, f in enumerate(as_completed(futs), 1):
            j = futs[f]
            try:
                spec, dt, lull = f.result()
                print(f"[{i}/{len(todo)}] {j['model']} {j['site']} s{j['seed']} {dt:.0f}s lull={lull:.2f}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed.append(j)
                print(f"[{i}/{len(todo)}] FAILED {j['model']} {j['site']} s{j['seed']}: {e!r}", flush=True)
    print(f"all done in {(time.time() - t0) / 60:.1f} min; failed: {[(j['model'], j['site'], j['seed']) for j in failed]}")


if __name__ == "__main__":
    main()
