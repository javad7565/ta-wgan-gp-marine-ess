"""experiment runner (Phase 0).

One call to ``run_one`` = one (model, seed) run on one dataset. It
* seeds everything and uses deterministic kernels;
* trains every GAN variant with the same routine;
* samples conditioning labels from the *training* class frequencies by
  default (``cond_mode="train_prior"``), so no model sees the labels of the
  evaluation windows; ``"oracle"`` reproduces the earlier protocol;
* evaluates on the validation or the test block of a three-way split;
* writes ``<out_dir>/<model>/seed<k>.json`` (config, metrics, parameter counts,
  timings, environment) and ``seed<k>.npz`` (generated samples and labels), so
  new metrics and decisions can be computed later without retraining.

A dataset is a dict with ``X`` (N, H, W) or (N, T), ``y`` (N,) integer labels or
(N, n_events) label compositions (data v2: fraction of 48-h blocks per class), ``idx_train``,
``idx_val``, ``idx_test`` and ``meta`` = {site, setting, h, w, dt_hours, stride,
optional source_dt_hours}.
"""
import json
import os
import time

import numpy as np
import torch

from ship_ess import config
from ship_ess.engine_a import metrics_v2 as M2
from ship_ess.engine_a.baselines.ar import ARProbitBaseline
from ship_ess.engine_a.baselines import (
    DDPMUNet1DBaseline, GaussianCopulaBaseline, HistoricalSampler, StationaryBootstrap,
)
from ship_ess.engine_a.data.dataset import block_steps_for, composition_fn, label_window
from ship_ess.engine_a.models.gan import TAWGANGP
from ship_ess.engine_a.repro import run_metadata, set_determinism
from ship_ess.engine_a.train import label_matrix, train
from ship_ess.engine_a.variants import VARIANTS, variant_kwargs

BASELINES = {
    "B1_hist": "historical window sampler",
    "B1_sb": "stationary block bootstrap",
    "B2_copula": "Gaussian copula",
    "B3_ar": "seasonal AR on probit power + hour-of-day mean",
    "B6_ddpm": "1-D U-Net DDPM (cosine schedule)",
}
COND_MODES = ("train_prior", "oracle", "none")

# Checkpoint selection (proposal, to be confirmed before the Phase 2/3 grids): mean rank over
# these validation errors, lower is better. Fold diagnostics (seam ratio, fold excess) are left
# out on purpose, so selection cannot favour or hide the H1 effect.
SELECT_METRICS = ("acf_err_48h", "ramp_w1_1h", "ramp_w1_6h", "lull_w1_h", "surplus_w1_h",
                  "cf_err", "variogram_score")


class preserve_rng:
    """Save and restore torch's CPU and CUDA RNG states, so evaluating a
    checkpoint in the middle of training does not change the training run."""

    def __enter__(self):
        self.cpu = torch.get_rng_state()
        self.cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        return self

    def __exit__(self, *exc):
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state_all(self.cuda)
        return False


def select_checkpoint(checkpoints, metrics=SELECT_METRICS):
    """Index of the checkpoint with the lowest mean rank over ``metrics``
    (ties -> the earlier checkpoint). ``checkpoints`` = list of metric dicts."""
    M = np.array([[c[m] for m in metrics] for c in checkpoints], dtype=float)
    ranks = np.argsort(np.argsort(M, axis=0, kind="stable"), axis=0, kind="stable")
    return int(np.argmin(ranks.mean(axis=1)))


class GANAdapter:
    """fit/sample wrapper around ``TAWGANGP`` for the runner."""

    def __init__(self, model, device, compile=False):
        self.model = model.to(device)
        self.device = device
        self.compile = compile

    def fit(self, X, y, epochs, batch, n_critic, seed, lr=None, on_epoch_end=None,
            resume=None, on_state=None):
        return train(self.model, X, y, n_epochs=epochs, batch=batch, n_critic=n_critic,
                     lr=lr, seed=seed, device=self.device, on_epoch_end=on_epoch_end,
                     compile=self.compile, resume=resume, on_state=on_state)

    def g_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.G.state_dict().items()}

    def load_g_state(self, state):
        self.model.G.load_state_dict(state)

    @torch.no_grad()
    def sample(self, n, y=None, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        if y is None:
            y = np.random.default_rng(seed).integers(0, self.model.n_events, n)
        yb = label_matrix(y, self.model.n_events, self.device)
        z = torch.randn(n, self.model.dim_z, device=self.device)
        return self.model.G(z, yb).reshape(n, self.model.h, self.model.w).cpu().numpy()

    def n_params(self):
        return self.model.n_params()


def sample_labels(cond_mode, y_train, y_eval, n, seed):
    """Conditioning labels for the generated ensemble."""
    if cond_mode == "oracle":
        return np.asarray(y_eval)[:n].copy()
    if cond_mode == "train_prior":
        rng = np.random.default_rng(10_000 + int(seed))
        y_train = np.asarray(y_train)
        if y_train.ndim == 2:
            # label compositions: draw whole training rows (their joint frequency)
            return y_train[rng.integers(0, len(y_train), size=n)].copy()
        classes, counts = np.unique(y_train, return_counts=True)
        return rng.choice(classes, size=n, p=counts / counts.sum())
    if cond_mode == "none":
        return None
    raise ValueError(f"cond_mode must be one of {COND_MODES}")


def build_model(name, meta, device="cpu", weight=None, n_steps_ddpm=500, compile=False,
                model_overrides=None):
    """Model object for a variant id (V0-V13) or a baseline id (B*). ``model_overrides`` (variants only)
    updates the ``TAWGANGP`` kwargs, e.g. ``{"seq_disc_kwargs": {"n_layers": 2, "head": "mean"}}``."""
    h, w, dt = meta["h"], meta["w"], meta["dt_hours"]
    T = h * w
    if name in VARIANTS:
        kw = variant_kwargs(name, T, h, w, dt, weight=weight, n_events=config.EA_N_EVENTS)
        kw.update(model_overrides or {})
        model = TAWGANGP(dim_z=config.EA_DIM_Z, n_events=config.EA_N_EVENTS, **kw)
        return GANAdapter(model, device, compile=compile), kw
    if name == "B1_hist":
        return HistoricalSampler(), {}
    if name == "B1_sb":
        mb = max(1, int(round(24.0 / dt)))
        return StationaryBootstrap(mean_block=mb, stride=meta["stride"]), {"mean_block": mb}
    if name == "B2_copula":
        return GaussianCopulaBaseline(), {}
    if name == "B3_ar":
        return ARProbitBaseline(dt_hours=dt, stride=meta["stride"]), {}
    if name == "B6_ddpm":
        return DDPMUNet1DBaseline(T, h=h, w=w, n_steps=n_steps_ddpm, device=device,
                                  compile=compile), \
            {"n_steps": n_steps_ddpm}
    raise KeyError(f"unknown model {name!r}")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def run_one(data, name, seed, out_dir, epochs=100, batch=32, n_critic=5, lr=None,
            weight=None, cond_mode="train_prior", eval_split="test", device="cpu",
            ddpm_epochs=None, n_steps_ddpm=500, include_scores=True,
            save_samples=True, ckpt_every=None, select_metrics=SELECT_METRICS, compile=False,
            resumable=False, model_overrides=None):
    """Train, sample and evaluate one model with one seed; returns the record.

    ``ckpt_every`` (GAN variants only): every that many epochs, sample the
    validation-block size and score it against the *validation* block; after
    training, the generator snapshot chosen by :func:`select_checkpoint` is the
    one evaluated on ``eval_split``. The test block is never used for selection.

    ``resumable`` (GAN variants with ``ckpt_every``): at every checkpoint epoch except the last, the full
    training state is written to ``<out_dir>/<name>/seed<seed>.resume.pt``; a later call with the same
    settings continues from it (bit-identical on the same device type) instead of starting over. The
    file is removed once the record is written.
    """
    meta = dict(data["meta"])
    h, w, dt = meta["h"], meta["w"], meta["dt_hours"]
    set_determinism(seed)

    X = np.asarray(data["X"], dtype=np.float32).reshape(-1, h, w)
    y = np.asarray(data["y"])
    tr, ev = np.asarray(data["idx_train"]), np.asarray(data[f"idx_{eval_split}"])
    Xtr, ytr, Xev, yev = X[tr], y[tr], X[ev], y[ev]

    model, kw = build_model(name, meta, device, weight, n_steps_ddpm, compile=compile,
                            model_overrides=model_overrides)
    t0 = time.time()
    ckpts, states, sel = [], [], None
    resume_state, resumed_from, wall_prev = None, [], 0.0
    run_dir = os.path.join(out_dir, name)
    resume_path = os.path.join(run_dir, f"seed{seed}.resume.pt")
    resume_key = {"name": name, "seed": int(seed), "epochs": int(epochs), "batch": int(batch),
                  "n_critic": int(n_critic), "lr": lr, "weight": weight, "cond_mode": cond_mode,
                  "ckpt_every": ckpt_every, "select_metrics": list(select_metrics),
                  "device_type": torch.device(device).type}
    if model_overrides is not None:             # (kept out otherwise: Phase 3 resume files stay valid)
        resume_key["model_overrides"] = model_overrides
    resumable = bool(resumable and isinstance(model, GANAdapter) and ckpt_every)
    if resumable and os.path.exists(resume_path):
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        if st.get("key") == resume_key:
            resume_state, ckpts, states = st["train"], st["ckpts"], st["states"]
            resumed_from, wall_prev = st["resumed_from"] + [int(st["train"]["epoch"])], st["wall_s"]
            print(f"[resume] {name} seed {seed}: continuing after epoch {st['train']['epoch']}", flush=True)
        else:
            print(f"[resume] {resume_path}: settings differ, starting over", flush=True)

    def _save_state(ep, get_state):
        if ep % ckpt_every or ep == epochs:
            return
        os.makedirs(run_dir, exist_ok=True)
        tmp = resume_path + ".tmp"
        torch.save({"key": resume_key, "train": get_state(), "ckpts": ckpts, "states": states,
                    "resumed_from": resumed_from, "wall_s": wall_prev + time.time() - t0}, tmp)
        os.replace(tmp, resume_path)

    if isinstance(model, GANAdapter) and ckpt_every:
        va = np.asarray(data["idx_val"])
        Xva = X[va]
        lab_va = sample_labels(cond_mode, ytr, y[va], len(va), seed)

        def _ckpt(ep):
            if ep % ckpt_every and ep != epochs:
                return
            with preserve_rng():
                g = np.asarray(model.sample(len(va), y=lab_va, seed=seed + 7919)).reshape(len(va), h, w)
            m = M2.compute_all_v2(Xva, g, dt, fold_w=w, source_dt_hours=meta.get("source_dt_hours"),
                                  include_scores="variogram_score" in select_metrics)
            ckpts.append({"epoch": int(ep), **{k: float(m[k]) for k in m}})
            states.append(model.g_state())
            model.model.train()

    if isinstance(model, GANAdapter):
        model.fit(Xtr, ytr, epochs, batch, n_critic, seed, lr,
                  on_epoch_end=_ckpt if ckpt_every else None,
                  resume=resume_state, on_state=_save_state if resumable else None)
        if ckpts:
            sel = select_checkpoint(ckpts, select_metrics)
            model.load_g_state(states[sel])
            states.clear()
    elif name == "B6_ddpm":
        model.fit(Xtr, n_epochs=ddpm_epochs or epochs, seed=seed)
    elif name in ("B1_sb", "B3_ar"):
        # data v2 windows carry t_start, so gaps between runs of windows are respected
        ts = data.get("t_start")
        model.fit(Xtr, stride=meta["stride"], dt_hours=dt,
                  t_start=None if ts is None else np.asarray(ts)[tr])
        if name == "B3_ar":
            kw = {"p": model.p, "lags": model.lags, "n_segments": model.n_segments}
    else:
        model.fit(Xtr, ytr)
    train_s = wall_prev + time.time() - t0

    labels = sample_labels(cond_mode, ytr, yev, len(ev), seed)
    t1 = time.time()
    gen = np.asarray(model.sample(len(ev), y=labels, seed=seed)).reshape(len(ev), h, w)
    sample_s = time.time() - t1

    uses_labels = labels is not None and (isinstance(model, GANAdapter) or name == "B1_hist")
    if uses_labels and np.asarray(labels).ndim == 2:
        label_fn = composition_fn(block_steps_for(dt))
    else:
        label_fn = label_window
    metrics = M2.compute_all_v2(
        Xev, gen, dt, fold_w=w,
        gen_labels=labels if uses_labels else None,
        label_fn=label_fn if uses_labels else None,
        source_dt_hours=meta.get("source_dt_hours"),
        include_scores=include_scores)

    record = {
        "model": name,
        "description": VARIANTS[name][0] if name in VARIANTS else BASELINES[name],
        "seed": int(seed), "cond_mode": cond_mode, "eval_split": eval_split,
        "epochs": epochs, "batch": batch, "n_critic": n_critic, "lr": lr, "weight": weight,
        "n_train": int(len(tr)), "n_eval": int(len(ev)),
        "params": model.n_params() if isinstance(model, GANAdapter) else None,
        "train_s": train_s, "sample_s": sample_s,
        "metrics": metrics, "meta": meta, "model_kwargs": kw, "env": run_metadata(),
    }
    if compile:                 # only recorded when on, so uncompiled records keep their format
        record["compile"] = True
    if resumed_from:            # only recorded when the run was resumed
        record["resumed_after_epochs"] = resumed_from
    if ckpts:
        record["checkpoints"] = ckpts
        record["selected_epoch"] = ckpts[sel]["epoch"]
        record["selection"] = {"split": "val", "rule": "min mean rank", "metrics": list(select_metrics)}
    record = _jsonable(record)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, f"seed{seed}.json"), "w") as f:
        json.dump(record, f, indent=2)
    if save_samples:
        np.savez_compressed(os.path.join(run_dir, f"seed{seed}.npz"),
                            gen=gen.astype(np.float32),
                            labels=np.asarray(labels if labels is not None else []),
                            idx_eval=ev)
    if os.path.exists(resume_path):
        os.remove(resume_path)
    return record
