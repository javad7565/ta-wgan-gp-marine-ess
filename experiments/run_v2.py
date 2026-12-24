"""Run a grid of (model x seed) with the runner on one dataset.

The dataset .npz must hold X, y, idx_train and idx_val, plus idx_test for a
three-way split. The fold shape, time step and window stride are passed on the
command line and stored with every result.

Examples
--------
Smoke test on S1, setting H8:

    env PYTHONPATH=src python experiments/run_v2.py \\
        --data data/v2/era5/S1_H8.npz --site S1 --setting H8 \\
        --h 8 --w 24 --dt-hours 1 --stride 24 \\
        --models V0 V1 --seeds 0 1 --epochs 2 --eval-split val --out runs_v2/smoke

"""
import argparse
import json
import os
import time

import numpy as np
import torch

from ship_ess.engine_a.experiment_v2 import BASELINES, COND_MODES, run_one
from ship_ess.engine_a.variants import VARIANTS


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True)
    p.add_argument("--site", required=True)
    p.add_argument("--setting", required=True)
    p.add_argument("--h", type=int, required=True)
    p.add_argument("--w", type=int, required=True)
    p.add_argument("--dt-hours", type=float, required=True)
    p.add_argument("--stride", type=int, required=True, help="window stride in steps")
    p.add_argument("--source-dt-hours", type=float, default=None,
                   help="time step of the source data if it was interpolated")
    p.add_argument("--models", nargs="+", required=True,
                   help=f"variants {list(VARIANTS)} and/or baselines {list(BASELINES)}")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--ddpm-epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--n-critic", type=int, default=5)
    p.add_argument("--weight", type=float, default=None,
                   help="sequence-term or statistic-loss weight (tuned on validation)")
    p.add_argument("--cond-mode", default="train_prior", choices=COND_MODES)
    p.add_argument("--eval-split", default="test", choices=("val", "test"))
    p.add_argument("--no-scores", action="store_true", help="skip energy/variogram scores")
    p.add_argument("--ckpt-every", type=int, default=None,
                   help="GANs: score a checkpoint on the validation block every N epochs and "
                        "evaluate the one selected by experiment_v2.select_checkpoint")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile the model (opt-in; off reproduces earlier runs)")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    d = np.load(a.data)
    data = {k: d[k] for k in d.files}
    data["meta"] = {"site": a.site, "setting": a.setting, "h": a.h, "w": a.w,
                    "dt_hours": a.dt_hours, "stride": a.stride,
                    "source_dt_hours": a.source_dt_hours, "data_file": a.data}
    if f"idx_{a.eval_split}" not in data:
        raise SystemExit(f"{a.data} has no idx_{a.eval_split}; use --eval-split val")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(a.out, a.site, a.setting)
    print(f"device={device} N={len(data['X'])} train={len(data['idx_train'])} "
          f"eval({a.eval_split})={len(data['idx_' + a.eval_split])} -> {out}", flush=True)

    for name in a.models:
        for seed in a.seeds:
            t0 = time.time()
            rec = run_one(data, name, seed, out, epochs=a.epochs, batch=a.batch,
                          n_critic=a.n_critic, weight=a.weight, cond_mode=a.cond_mode,
                          eval_split=a.eval_split, device=device,
                          ddpm_epochs=a.ddpm_epochs, include_scores=not a.no_scores,
                          ckpt_every=a.ckpt_every, compile=a.compile)
            m = rec["metrics"]
            print(f"[{name} seed {seed}] {time.time() - t0:.0f}s  "
                  f"acf_err_48h={m['acf_err_48h']:.4f}  ramp_w1_1h={m['ramp_w1_1h']:.4f}  "
                  f"lull_w1_h={m['lull_w1_h']:.2f}  seam_ratio={m.get('seam_ratio', float('nan')):.2f}"
                  + (f"  selected_epoch={rec['selected_epoch']}" if "selected_epoch" in rec else ""),
                  flush=True)
    with open(os.path.join(out, "grid.json"), "w") as f:
        json.dump(vars(a), f, indent=2)


if __name__ == "__main__":
    main()
