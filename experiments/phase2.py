"""Phase 2 (diagnosis, H1/H2), F-WGAN (V0) vs WGAN-SD (V1).

The driver allows seeds 0-4. The paper uses seeds 0-2 everywhere: the other runs were cut to bound GPU time. The few
seeds 3-4 that were finished are in the run archive; for setting I5 they are reported as a check in results/tables/phase2_tests.md.

Experiments (tag -> runs):
  fold16x12, fold4x48   Exp 2.3 fold-width sweep at T = 192 (H8 data refolded), sites S1 S2 S5.
  fold8x24              the Phase 3 configuration itself: seeds 0-2 are taken from the Phase 3 grid
                        (``--reuse-root``, copied in by ``reuse``), only seeds 3-4 are trained here.
  rf13, rf61            Exp 2.4 receptive field: V1 whose sequence discriminator only sees windows of 13 / 61 h
                        (2 / 4 stride-2 layers, per-position score averaged, ``head="mean"``). The full-length
                        point is V1 itself (fold8x24). Sites S1 S2 S5.
  I5                    Exp 2.6 interpolation control: ERA5 hourly interpolated to 5 min, 48 h = 24 x 24, S1 S2.
  M5                    measured Energinet 5-min offshore power (capacity_monthly normalization), DK1 DK2.
  g1d                   Exp 2.5 "is the fold needed at all?" (added reduced form): V14 = 1-D generator
                        (parameter-matched) + the 1-D sequence discriminator only, nothing folded; sites S1 S2 S5,
                        5 seeds = 15 runs. Run as its own job (``--tags g1d``, own root); not in the default batch.

Same protocol as Phase 3 (batch 128, 400 epochs, checkpoint every 50 epochs chosen on validation, test block
evaluated); V1's sequence weight = the Phase 3 tuned value (``V1_WEIGHT``). Records:
``<root>/<tag>/<site>/<setting>/<variant>/seed<k>.json``. Runs are resumable mid-run (``.resume.pt``).

The driver is the Phase 3 one in spirit: a worker pool, ``<root>/DRAIN`` for a clean stop, one retry, and the
``--tail/--claim-host`` helper mode for a second machine (claims by placeholder records on the main machine).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

SEEDS = (0, 1, 2, 3, 4)
V1_WEIGHT = 1.5                       # Phase 3 tuning: 3 x the default 0.5 (weights.json)
H8_SITES = ("S1", "S2", "S5")
SETTING_DATA = {                      # setting -> (data subdir, source_dt_hours)
    "H8": ("era5", None),
    "I5": ("era5", 1.0),
    "M5": ("energinet/capacity_monthly", None),
}
# relative cost per run (V0 H8 = 1), only to order the queue (longest first on the main machine)
COST = {"V0": 1.0, "V1": 1.6, "V14": 1.0}
DEFAULT_TAGS = ("fold16x12", "fold4x48", "fold8x24", "rf13", "rf61", "I5", "M5")   # the default batch


def experiments():
    """tag -> dict(setting, sites, variants, fold or None, overrides or None, seeds, cost factor)."""
    ex = {}
    for h, w in ((16, 12), (4, 48)):
        ex[f"fold{h}x{w}"] = dict(setting="H8", sites=H8_SITES, variants=("V0", "V1"), fold=(h, w),
                                  overrides=None, seeds=SEEDS, cost=1.0)
    ex["fold8x24"] = dict(setting="H8", sites=H8_SITES, variants=("V0", "V1"), fold=None, overrides=None,
                          seeds=(3, 4), cost=1.0)
    for nl, rf in ((2, 13), (4, 61)):
        ex[f"rf{rf}"] = dict(setting="H8", sites=H8_SITES, variants=("V1",), fold=None,
                             overrides={"seq_disc_kwargs": {"n_layers": nl, "head": "mean"}},
                             seeds=SEEDS, cost=1.0)
    ex["I5"] = dict(setting="I5", sites=("S1", "S2"), variants=("V0", "V1"), fold=None, overrides=None,
                    seeds=SEEDS, cost=3.0)
    ex["M5"] = dict(setting="M5", sites=("DK1", "DK2"), variants=("V0", "V1"), fold=None, overrides=None,
                    seeds=SEEDS, cost=1.0)
    ex["g1d"] = dict(setting="H8", sites=H8_SITES, variants=("V14",), fold=None, overrides=None,
                     seeds=SEEDS, cost=1.0)
    # Phase 6 sensitivity: H8 geometry on the data of build_phase6.py.
    # "half" keeps the number of generator updates of H8 (800 epochs on half the training windows).
    for cond, sites, ep in (("deck", ("S1", "S5"), None), ("qm", ("S5",), None), ("half", ("S1", "S5"), 800)):
        ex[f"p6{cond}"] = dict(setting="H8", sites=sites, variants=("V0", "V1"), fold=None, overrides=None,
                               seeds=(0, 1, 2), cost=2.0 if ep else 1.0, data_sub=f"phase6/{cond}/era5", epochs=ep)
    # Short records: last 5 / 2 training years at S1, S5, generator updates matched to
    # H8 (400 epochs x 8028 windows) and the same 8 validation snapshots as H8 (ckpt_every = epochs / 8).
    for cond, ep, ck in (("y5", 1760, 220), ("y2", 4440, 555)):
        ex[f"p6{cond}"] = dict(setting="H8", sites=("S1", "S5"), variants=("V0", "V1"), fold=None, overrides=None,
                               seeds=(0, 1, 2), cost=1.0, data_sub=f"phase6/{cond}/era5", epochs=ep, ckpt_every=ck)
    return ex


def all_jobs(root, tags=None):
    jobs = []
    for tag, e in experiments().items():
        if tag not in (tags or DEFAULT_TAGS):
            continue
        for k in e["seeds"]:
            for v in e["variants"]:
                for s in e["sites"]:
                    jobs.append(dict(tag=tag, setting=e["setting"], site=s, variant=v, seed=k,
                                     weight=V1_WEIGHT if v == "V1" else None, fold=e["fold"],
                                     overrides=e["overrides"], eval_split="test",
                                     cost=e["cost"] * COST[v], out=os.path.join(root, tag),
                                     data_sub=e.get("data_sub"), epochs=e.get("epochs"),
                                     ckpt_every=e.get("ckpt_every")))
    return jobs


def record_path(job, root=None):
    out = job["out"] if root is None else os.path.join(root, job["tag"])
    return os.path.join(out, job["site"], job["setting"], job["variant"], f"seed{job['seed']}.json")


def job_done(job):
    return os.path.exists(record_path(job))


def job_name(job):
    return f"{job['tag']}_{job['site']}_{job['variant']}_s{job['seed']}"


def run_job(spec, data_root, epochs, batch, ckpt_every):
    """One run in this process (called by the driver through a subprocess)."""
    if os.environ.get("WGANSD_BLOCKING_SYNC", "1") != "0":
        from ship_ess.engine_a.repro import cuda_blocking_sync
        cuda_blocking_sync()
    import torch
    from ship_ess.engine_a.experiment_v2 import run_one
    sub, src_dt = SETTING_DATA[spec["setting"]]
    sub = spec.get("data_sub") or sub
    epochs = spec.get("epochs") or epochs
    ckpt_every = spec.get("ckpt_every") or ckpt_every
    base = os.path.join(data_root, sub, f"{spec['site']}_{spec['setting']}")
    man = json.load(open(base + ".json"))
    d = np.load(base + ".npz")
    data = {k: d[k] for k in d.files}
    h, w = spec["fold"] if spec["fold"] else (man["h"], man["w"])
    if h * w != man["h"] * man["w"]:
        raise ValueError(f"fold {h}x{w} does not match T = {man['h'] * man['w']}")
    data["meta"] = {"site": spec["site"], "setting": spec["setting"], "h": h, "w": w,
                    "dt_hours": man["dt_hours"], "stride": man["stride_steps"],
                    "source_dt_hours": src_dt, "data_file": base + ".npz"}
    out = os.path.join(spec["out"], spec["site"], spec["setting"])
    t0 = time.time()
    rec = run_one(data, spec["variant"], spec["seed"], out, epochs=epochs, batch=batch,
                  weight=spec["weight"], eval_split=spec["eval_split"],
                  device="cuda" if torch.cuda.is_available() else "cpu", ckpt_every=ckpt_every,
                  resumable=os.environ.get("WGANSD_RESUMABLE", "1") != "0",
                  model_overrides=spec["overrides"])
    m = rec["metrics"]
    print(f"[{job_name(spec)}] {time.time() - t0:.0f}s train {rec['train_s']:.0f}s "
          f"selected_epoch={rec.get('selected_epoch')} lull={m['lull_w1_h']:.2f} "
          f"seam={m['seam_ratio']:.2f}", flush=True)


# ---- helper machine: claims on the main machine (same scheme as phase3.py) ----

def claim_remote(job, host, claim_root, tag):
    rec = record_path(job, claim_root)
    ph = json.dumps({"claimed_by": tag, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    sh = (f"grep -q '\"{job_name(job)}\"' {claim_root}/status.json 2>/dev/null && exit 4; "
          f"mkdir -p {os.path.dirname(rec)} && (set -C; echo '{ph}' > {rec}) 2>/dev/null || exit 3")
    return subprocess.run(["ssh", "-o", "BatchMode=yes", host, sh]).returncode


def push_remote(job, host, claim_root):
    local = record_path(job)
    rdir = os.path.dirname(record_path(job, claim_root))
    for f in (local[:-5] + ".npz", local):
        if os.path.exists(f):
            r = subprocess.run(["rsync", "-a", f, f"{host}:{rdir}/"])
            if r.returncode:
                return r.returncode
    return 0


def unclaim_remote(job, host, claim_root):
    rec = record_path(job, claim_root)
    subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"grep -q claimed_by {rec} && rm -f {rec}"])


def drive(a):
    root = a.root
    os.makedirs(os.path.join(root, "logs"), exist_ok=True)
    pending = [j for j in all_jobs(root, a.tags)]
    # main machine: longest runs first, then by seed (a stopped queue stays balanced); helper: the reverse
    pending.sort(key=lambda j: (-j["cost"], j["seed"], j["tag"], j["variant"], j["site"]))
    if a.tail:
        pending.reverse()
        pending.sort(key=lambda j: -j["cost"])          # the heavy (T = 576) runs first on the helper too
    json.dump(vars(a), open(os.path.join(root, "driver_args.json"), "w"), indent=2)
    drain_file = os.path.join(root, "DRAIN")
    if os.path.exists(drain_file):
        os.remove(drain_file)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    running, failed, tries, durations = {}, [], {}, []
    t_start = time.time()

    def status():
        st = {"utc": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()),
              "elapsed_h": round((time.time() - t_start) / 3600, 2), "running": sorted(running),
              "pending": len(pending), "failed": failed, "done_this_session": len(durations),
              "mean_job_min": round(np.mean(durations) / 60, 1) if durations else None,
              "draining": os.path.exists(drain_file)}
        json.dump(st, open(os.path.join(root, "status.json"), "w"), indent=2)

    while True:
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
        if not pending and not running:
            break
        if draining and not running:
            print(f"drained: stopped with {len(pending)} runs pending (resume with the same command)", flush=True)
            return
        time.sleep(10)
    print(f"all done in {(time.time() - t_start) / 3600:.1f} h; failed: {failed}", flush=True)


def reuse(a):
    """Copy the Phase 3 V0/V1 grid records of seeds 0-2 at the H8 sites into fold8x24 (records + samples)."""
    import shutil
    n = 0
    for v in ("V0", "V1"):
        for s in H8_SITES:
            for k in (0, 1, 2):
                src = os.path.join(a.reuse_root, "grid", s, "H8", v, f"seed{k}")
                dst = os.path.join(a.root, "fold8x24", s, "H8", v)
                if not os.path.exists(src + ".json") or "claimed_by" in open(src + ".json").read():
                    print(f"missing in Phase 3: {src}.json")
                    continue
                os.makedirs(dst, exist_ok=True)
                for ext in (".npz", ".json"):
                    if os.path.exists(src + ext):
                        shutil.copy2(src + ext, os.path.join(dst, f"seed{k}{ext}"))
                n += 1
    print(f"copied {n} of 18 Phase 3 records into fold8x24")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("drive")
    d.add_argument("--root", required=True)
    d.add_argument("--data-root", default="data/v2")
    d.add_argument("--tags", nargs="+", default=None, help=f"subset of {list(experiments())}")
    d.add_argument("--epochs", type=int, default=400)
    d.add_argument("--batch", type=int, default=128)
    d.add_argument("--ckpt-every", type=int, default=50)
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--threads", type=int, default=3)
    d.add_argument("--tail", action="store_true", help="helper machine: take the queue from its end")
    d.add_argument("--claim-host", default=None)
    d.add_argument("--claim-root", default="runs/phase2")
    d.add_argument("--tag", default="helper")
    r = sub.add_parser("run-job")
    r.add_argument("--spec", required=True)
    r.add_argument("--data-root", required=True)
    r.add_argument("--epochs", type=int, required=True)
    r.add_argument("--batch", type=int, required=True)
    r.add_argument("--ckpt-every", type=int, required=True)
    u = sub.add_parser("reuse")
    u.add_argument("--root", required=True)
    u.add_argument("--reuse-root", default="runs/phase3")
    ls = sub.add_parser("list")
    ls.add_argument("--root", default="out")
    a = p.parse_args()
    if a.cmd == "drive":
        drive(a)
    elif a.cmd == "run-job":
        run_job(json.loads(a.spec), a.data_root, a.epochs, a.batch, a.ckpt_every)
    elif a.cmd == "reuse":
        reuse(a)
    else:
        jobs = all_jobs(a.root)
        by = {}
        for j in jobs:
            by[j["tag"]] = by.get(j["tag"], 0) + 1
        print(json.dumps(by), "total", len(jobs))


if __name__ == "__main__":
    main()
