"""Post-hoc learned metrics for finished grid runs (CPU by default, --device cuda): discriminative and predictive score.

    python experiments/learned_metrics.py --root <out> [--setting H8] [--workers 8] [--threads 2] [--reps 1]

For every finished record <root>/grid/<site>/<setting>/<V>/seed<k>.json with its samples seed<k>.npz
(``gen`` and ``idx_eval``), the real test windows are rebuilt from the record's ``meta.data_file``
(relative to the repository) and the scores of ``metrics_learned`` are written to the sidecar
seed<k>.learned.json (the training record is never modified). Existing sidecars are skipped unless
--force. ``--reps`` averages the scores over that many classifier seeds (0..reps-1).

The scores are stochastic and use a separate post-hoc classifier, so they are computed identically for
every model, including baselines. Context-FID is not implemented (needs a TS2Vec encoder).
"""
import argparse
import glob
import json
import os
import sys
import time
import multiprocessing as mp

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

ITERS = 2000


def _data_path(f):
    """Resolve a record's data_file: relative to the repo, or absolute from another machine's checkout (baseline
    records store the PC's absolute path), re-rooted at this repo via the part after 'data/'."""
    p = os.path.join(REPO, f)
    if os.path.exists(p) or not os.path.isabs(f) or "/data/" not in f:
        return p
    return os.path.join(REPO, "data", f.split("/data/", 1)[1])


def _job(args):
    rec_path, reps, threads, force, device = args
    import torch
    from ship_ess.engine_a.metrics_learned import discriminative_score, predictive_score
    torch.set_num_threads(threads)
    side = rec_path[:-len(".json")] + ".learned.json"
    if os.path.exists(side) and not force:
        return rec_path, "skip"
    npz = rec_path[:-len(".json")] + ".npz"
    if not os.path.exists(npz):
        return rec_path, "no samples"
    with open(rec_path) as f:
        rec = json.load(f)
    if "metrics" not in rec:
        return rec_path, "not finished"
    s = np.load(npz)
    data = np.load(_data_path(rec["meta"]["data_file"]))
    real = data["X"][s["idx_eval"]].reshape(len(s["idx_eval"]), -1)
    gen = s["gen"].reshape(len(s["gen"]), -1)
    t = time.time()
    disc = [discriminative_score(real, gen, iters=ITERS, seed=r, device=device) for r in range(reps)]
    pred = [predictive_score(real, gen, iters=ITERS, seed=r, device=device) for r in range(reps)]
    out = {"disc_score": float(np.mean(disc)), "pred_score": float(np.mean(pred)),
           "disc_score_reps": disc, "pred_score_reps": pred, "reps": reps, "iters": ITERS,
           "n_real": int(len(real)), "n_gen": int(len(gen)), "device": device, "seconds": round(time.time() - t, 1)}
    tmp = side + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, side)
    return rec_path, f"disc {out['disc_score']:.3f} pred {out['pred_score']:.4f} ({out['seconds']} s)"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--setting", default="H8")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda; scores differ slightly between devices")
    a = ap.parse_args(argv)
    if a.device == "cpu":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")      # CPU only: leave the GPUs to training
    recs = [f for f in sorted(glob.glob(os.path.join(a.root, "grid", "*", a.setting, "*", "seed*.json")))
            if not f.endswith(".learned.json")]
    jobs = [(f, a.reps, a.threads, a.force, a.device) for f in recs]
    print(f"{len(jobs)} records", flush=True)
    ctx = mp.get_context("spawn" if a.device != "cpu" else "fork")   # CUDA cannot be forked
    with ctx.Pool(a.workers) as pool:
        for path, msg in pool.imap_unordered(_job, jobs):
            if msg != "skip":
                print(f"{os.path.relpath(path, a.root)}: {msg}", flush=True)


if __name__ == "__main__":
    main()
