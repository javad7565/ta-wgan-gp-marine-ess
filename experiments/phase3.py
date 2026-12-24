"""Phase 3 substitution grid (H3) on ERA5 H8: weight tuning on validation, then the grid.

Stage 1 (tuning): every weighted variant (V1-V10, V13) at ``tune_mults`` (``TUNE_MULTS`` plus ``EXTRA_MULTS``) x its
default (sequence term 0.5, statistic loss 1.0), on ``TUNE_SITES`` with the tuning seed, scored on
the validation block. The selected weight of a variant has the lowest mean rank over
``SELECT_METRICS`` (ranks across the four weights within a site, averaged over sites).
Stage 2 (grid): all 14 variants x 8 sites x seeds, evaluated on the test block with the selected
weight. Variants without a weight (V0, V11, V12) need no tuning and are queued in stage 1.
Checkpoints are selected on the validation block inside every run (``run_one``).

A file ``<root>/DRAIN`` makes the driver start no new runs and exit once the running ones finish (a planned
stop without losing in-flight work); the driver removes a leftover DRAIN when it starts.

The driver keeps ``--workers`` runs on the GPU at once and is resumable: a job whose JSON exists is
skipped, so rerunning the same command continues an interrupted grid.

    PYTHONPATH=src python experiments/phase3.py drive --root runs/phase3 --seeds 3 \\
        --variants V0 V1 V2 V5 V7 V8 V9 V10 V11 V12 V13

The paper reports three seeds and leaves out V3 (GRU), V4 (Transformer) and V6, dropped to bound GPU time.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
from scipy.stats import rankdata

from ship_ess.engine_a.experiment_v2 import SELECT_METRICS
from ship_ess.engine_a.variants import VARIANTS
VARIANTS = {k: v for k, v in VARIANTS.items() if k != "V14"}   # V14 (1-D generator) is Exp 2.5 of Phase 2, not a substitute

SITES = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8")
TUNE_SITES = ("S1", "S5", "S8")          # low-wind gulf, storm track, trade winds
TUNE_SEED = 100                          # never used by the grid (seeds 0..)
TUNE_MULTS = (0.1, 0.3, 1.0, 3.0)
# The first tuning pass picked an edge multiplier for 7 of 9 variants, so the range is
# widened one step past the chosen edge. V2 stays at four (its runs take ~3.7 h; its edge pick is reported).
EXTRA_MULTS = {"V1": (10.0,), "V6": (10.0,), "V9": (10.0,),
               "V5": (0.03,), "V7": (0.03,), "V8": (0.03,)}
UNWEIGHTED = ("V0", "V11", "V12")        # V12: one critic only, its weight is only a scale
SETTING = "H8"


def default_weight(vid):
    if vid in UNWEIGHTED:
        return None
    return 1.0 if VARIANTS[vid][1].get("stat_losses") else 0.5


def tune_mults(vid):
    """Tuning multipliers of one variant, ascending."""
    return tuple(sorted(TUNE_MULTS + EXTRA_MULTS.get(vid, ())))


def weighted_variants():
    return [v for v in VARIANTS if v not in UNWEIGHTED]


def record_path(out_dir, site, vid, seed):
    return os.path.join(out_dir, site, SETTING, vid, f"seed{seed}.json")


def tune_jobs(root, sites=TUNE_SITES):
    jobs = []
    for vid in weighted_variants():
        for m in tune_mults(vid):
            for s in sites:
                out = os.path.join(root, "tune", f"m{m:g}")
                jobs.append(dict(stage="tune", variant=vid, site=s, seed=TUNE_SEED,
                                 weight=m * default_weight(vid), mult=m, eval_split="val", out=out))
    return jobs


def grid_jobs(root, variants, seeds, weights, sites=SITES):
    """Ordered by seed, so a grid stopped early is balanced across variants and sites."""
    out = os.path.join(root, "grid")
    return [dict(stage="grid", variant=v, site=s, seed=k, weight=weights.get(v), eval_split="test",
                 out=out)
            for k in seeds for v in variants for s in sites]


def select_weights(root, metrics=SELECT_METRICS, sites=TUNE_SITES):
    """Selected weight per weighted variant from the tuning records (see module doc).
    Ties go to the multiplier closest to 1 (the default)."""
    res = {}
    for vid in weighted_variants():
        mults = tune_mults(vid)
        ranks, have = [], []
        for s in sites:
            rows = []
            for m in mults:
                p = record_path(os.path.join(root, "tune", f"m{m:g}"), s, vid, TUNE_SEED)
                if not os.path.exists(p):
                    rows = None
                    break
                rm = json.load(open(p))["metrics"]
                rows.append([rm[k] for k in metrics])
            if rows is None:
                continue
            M = np.array(rows, dtype=float)
            r = rankdata(M, axis=0)                      # average ranks: equal values tie
            ranks.append(r.mean(axis=1))
            have.append(s)
        if not ranks:
            res[vid] = {"weight": default_weight(vid), "mult": 1.0, "sites": [],
                        "note": "no complete tuning site; default weight"}
            continue
        mean_rank = np.mean(ranks, axis=0)
        order = sorted(range(len(mults)),
                       key=lambda i: (round(mean_rank[i], 9), abs(np.log(mults[i]))))
        i = order[0]
        res[vid] = {"weight": mults[i] * default_weight(vid), "mult": mults[i],
                    "mean_rank": {f"{m:g}": float(x) for m, x in zip(mults, mean_rank)},
                    "sites": have, "edge": i in (0, len(mults) - 1)}
    return res


def stale_weight(job):
    """Weight stored in an existing record when it differs from the job's (re-selected weights), else None."""
    p = record_path(job["out"], job["site"], job["variant"], job["seed"])
    if job.get("weight") is None or not os.path.exists(p):
        return None
    w = json.load(open(p)).get("weight")
    return None if w is None or np.isclose(w, job["weight"]) else w


def job_done(job):
    p = record_path(job["out"], job["site"], job["variant"], job["seed"])
    return os.path.exists(p) and stale_weight(job) is None


def job_name(job):
    w = "" if job["weight"] is None else f"_w{job['weight']:g}"
    return f"{job['stage']}_{job['site']}_{job['variant']}_s{job['seed']}{w}"


# ---- a second machine working from the tail of the queue (optional) ----
# The helper claims a grid run on the main machine by creating a placeholder record there (O_EXCL, so two
# claims cannot both win). The main driver's job_done() sees the record and skips the run, so the main
# driver needs no change. A run the main machine is already running (its status.json) is not claimed.
# When the helper's run finishes, its record and samples replace the placeholder; if it fails twice the
# placeholder is removed again. Placeholders carry "claimed_by" and have no "metrics".

def _remote_record(job, claim_root):
    return record_path(os.path.join(claim_root, "grid"), job["site"], job["variant"], job["seed"])


def claim_remote(job, host, claim_root, tag):
    rec = _remote_record(job, claim_root)
    ph = json.dumps({"claimed_by": tag, "weight": job["weight"],
                     "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    sh = (f"grep -q '\"{job_name(job)}\"' {claim_root}/status.json && exit 4; "
          f"mkdir -p {os.path.dirname(rec)} && (set -C; echo '{ph}' > {rec}) 2>/dev/null || exit 3")
    return subprocess.run(["ssh", "-o", "BatchMode=yes", host, sh]).returncode


def push_remote(job, host, claim_root):
    local = record_path(job["out"], job["site"], job["variant"], job["seed"])
    rdir = os.path.dirname(_remote_record(job, claim_root))
    for f in (local[:-5] + ".npz", local):            # samples first, the record last
        if os.path.exists(f):
            r = subprocess.run(["rsync", "-a", f, f"{host}:{rdir}/"])
            if r.returncode:
                return r.returncode
    return 0


def unclaim_remote(job, host, claim_root):
    rec = _remote_record(job, claim_root)
    subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"grep -q claimed_by {rec} && rm -f {rec}"])


def run_job(spec, data_root, epochs, batch, ckpt_every):
    """One run in this process (called by the driver through a subprocess)."""
    if os.environ.get("WGANSD_BLOCKING_SYNC", "1") != "0":
        from ship_ess.engine_a.repro import cuda_blocking_sync
        cuda_blocking_sync()                      # before the CUDA context exists
    import torch
    from ship_ess.engine_a.experiment_v2 import run_one
    base = os.path.join(data_root, f"{spec['site']}_{SETTING}")
    man = json.load(open(base + ".json"))
    d = np.load(base + ".npz")
    data = {k: d[k] for k in d.files}
    data["meta"] = {"site": spec["site"], "setting": SETTING, "h": man["h"], "w": man["w"],
                    "dt_hours": man["dt_hours"], "stride": man["stride_steps"],
                    "source_dt_hours": None, "data_file": base + ".npz"}
    out = os.path.join(spec["out"], spec["site"], SETTING)
    t0 = time.time()
    rec = run_one(data, spec["variant"], spec["seed"], out, epochs=epochs, batch=batch,
                  weight=spec["weight"], eval_split=spec["eval_split"],
                  device="cuda" if torch.cuda.is_available() else "cpu", ckpt_every=ckpt_every,
                  resumable=os.environ.get("WGANSD_RESUMABLE", "1") != "0")
    m = rec["metrics"]
    print(f"[{job_name(spec)}] {time.time() - t0:.0f}s train {rec['train_s']:.0f}s "
          f"selected_epoch={rec.get('selected_epoch')} lull={m['lull_w1_h']:.2f} "
          f"seam={m['seam_ratio']:.2f}", flush=True)


def drive(a):
    root = a.root
    os.makedirs(os.path.join(root, "logs"), exist_ok=True)
    seeds = list(range(a.seeds))
    variants = a.variants or list(VARIANTS)
    tj = [j for j in tune_jobs(root, a.tune_sites) if j["variant"] in variants] if not a.no_tune else []
    pending = tj + grid_jobs(root, [v for v in variants if v in UNWEIGHTED], seeds, {}, a.sites)
    stage2 = [v for v in variants if v not in UNWEIGHTED]
    stage2_added = False
    json.dump(vars(a), open(os.path.join(root, "driver_args.json"), "w"), indent=2)
    drain_file = os.path.join(root, "DRAIN")
    if os.path.exists(drain_file):
        os.remove(drain_file)

    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    running, failed, tries, durations = {}, [], {}, []
    t_start = time.time()

    def status():
        st = {"utc": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()),
              "elapsed_h": round((time.time() - t_start) / 3600, 2),
              "running": sorted(running), "pending": len(pending), "failed": failed,
              "done_this_session": len(durations),
              "mean_job_min": round(np.mean(durations) / 60, 1) if durations else None,
              "stage2_queued": stage2_added, "draining": os.path.exists(drain_file)}
        if durations:
            st["eta_h"] = round(len(pending) * np.mean(durations) / max(1, a.workers) / 3600, 1)
        json.dump(st, open(os.path.join(root, "status.json"), "w"), indent=2)

    while True:
        # stage 2 opens once every tuning job is finished (done or failed)
        if not stage2_added and stage2:
            tune_left = [j for j in tj if not job_done(j) and job_name(j) not in failed]
            if not tune_left and not any(n.startswith("tune_") for n in running):
                sel = select_weights(root, sites=a.tune_sites) if tj else {}
                weights = {v: r["weight"] for v, r in sel.items()}
                if tj:
                    json.dump(sel, open(os.path.join(root, "weights.json"), "w"), indent=2)
                elif a.weights:
                    weights = {v: r["weight"] for v, r in json.load(open(a.weights)).items()}
                pending.extend(grid_jobs(root, stage2, seeds, weights, a.sites))
                pending.sort(key=lambda j: (j["stage"] != "tune", j["seed"]))
                if a.tail:                       # helper: the main machine's queue, from its end
                    pending.reverse()            # --first variants lead, lowest seed first (the main
                    pending.sort(key=lambda j: (j["variant"] not in (a.first or ()),   # machine reaches
                                                j["seed"] if j["variant"] in (a.first or ()) else 0))  # it sooner)
                stage2_added = True
                print(f"stage 2 queued: {len(stage2)} weighted variants, weights {weights}", flush=True)

        draining = os.path.exists(drain_file)
        while pending and len(running) < a.workers and not draining:
            job = pending.pop(0)
            if job_done(job):
                continue
            if a.claim_host:
                rc = claim_remote(job, a.claim_host, a.claim_root, a.tag)
                if rc:
                    print(f"skip {job_name(job)}: {'running' if rc == 4 else 'done or claimed'} on "
                          f"{a.claim_host}", flush=True)
                    continue
            w_old = stale_weight(job)
            if w_old is not None:                 # weights were re-selected: keep the old record aside
                p = record_path(job["out"], job["site"], job["variant"], job["seed"])
                os.replace(p, p[:-5] + f".stale_w{w_old:g}.json")
                print(f"stale {job_name(job)}: old weight {w_old:g} moved aside", flush=True)
            name = job_name(job)
            log = open(os.path.join(root, "logs", name + ".log"), "a")
            cmd = [sys.executable, os.path.abspath(__file__), "run-job", "--spec", json.dumps(job),
                   "--data-root", a.data_root, "--epochs", str(a.epochs), "--batch", str(a.batch),
                   "--ckpt-every", str(a.ckpt_every)]
            running[name] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env),
                             job, time.time(), log)

        for name in list(running):
            proc, job, t0, log = running[name]
            if proc.poll() is None:
                continue
            log.close()
            del running[name]
            if proc.returncode == 0 and job_done(job):
                durations.append(time.time() - t0)
                print(f"done {name} {(time.time() - t0) / 60:.1f} min", flush=True)
                if a.claim_host:
                    rc = push_remote(job, a.claim_host, a.claim_root)
                    print(f"pushed {name} to {a.claim_host}" if rc == 0 else
                          f"PUSH FAILED {name} (rsync {rc}); placeholder stays, push by hand", flush=True)
            else:
                tries[name] = tries.get(name, 0) + 1
                print(f"FAILED {name} (exit {proc.returncode}, try {tries[name]})", flush=True)
                if tries[name] < 2:
                    pending.insert(0, job)
                else:
                    failed.append(name)
                    if a.claim_host:
                        unclaim_remote(job, a.claim_host, a.claim_root)
        status()
        if not pending and not running and (stage2_added or not stage2):
            break
        if draining and not running:
            print(f"drained: stopped with {len(pending)} runs pending (resume with the same command)", flush=True)
            return
        time.sleep(10)
    print(f"all done in {(time.time() - t_start) / 3600:.1f} h; failed: {failed}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("drive")
    d.add_argument("--root", required=True)
    d.add_argument("--data-root", default="data/v2/era5")
    d.add_argument("--seeds", type=int, default=5, help="grid seeds 0..N-1")
    d.add_argument("--variants", nargs="+", default=None)
    d.add_argument("--sites", nargs="+", default=list(SITES))
    d.add_argument("--tune-sites", nargs="+", default=list(TUNE_SITES))
    d.add_argument("--epochs", type=int, default=400)
    d.add_argument("--batch", type=int, default=128)
    d.add_argument("--ckpt-every", type=int, default=50)
    d.add_argument("--workers", type=int, default=4)
    d.add_argument("--threads", type=int, default=6, help="CPU threads per run")
    d.add_argument("--no-tune", action="store_true")
    d.add_argument("--weights", default=None, help="weights.json to use with --no-tune")
    d.add_argument("--tail", action="store_true", help="helper machine: take the grid from the end of the queue")
    d.add_argument("--first", nargs="+", default=None, help="with --tail: these variants first (longest runs)")
    d.add_argument("--claim-host", default=None, help="ssh host of the main machine (claims + pushes records)")
    d.add_argument("--claim-root", default="runs/phase3", help="main machine's --root")
    d.add_argument("--tag", default="helper", help="name written into placeholders")
    r = sub.add_parser("run-job")
    r.add_argument("--spec", required=True)
    r.add_argument("--data-root", required=True)
    r.add_argument("--epochs", type=int, required=True)
    r.add_argument("--batch", type=int, required=True)
    r.add_argument("--ckpt-every", type=int, required=True)
    w = sub.add_parser("select-weights")
    w.add_argument("--root", required=True)
    a = p.parse_args()
    if a.cmd == "drive":
        drive(a)
    elif a.cmd == "run-job":
        run_job(json.loads(a.spec), a.data_root, a.epochs, a.batch, a.ckpt_every)
    else:
        print(json.dumps(select_weights(a.root), indent=2))


if __name__ == "__main__":
    main()
