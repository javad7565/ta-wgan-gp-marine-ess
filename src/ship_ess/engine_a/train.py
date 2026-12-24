"""Training loop for the folded WGAN-GP family (engine_a Task 2.6; Phase 0.2).

n_critic discriminator updates per generator update, Adam(beta1, beta2) from
config, and a cosine LR schedule over epochs. Since Phase 0 this single routine
trains *every* GAN variant, including the single-discriminator reference: the
earlier WGAN-GP baseline was trained by a separate loop without the cosine schedule
, which confounded the main comparison. Runs on CPU for the tiny
configs used in tests.
"""
import inspect
import random
import time

import numpy as np
import torch
from torch import optim

from ship_ess import config
from ship_ess.engine_a.compile_utils import maybe_compile


def label_matrix(y, n_events, device="cpu"):
    """Conditioning vectors (N, n_events): one-hot for integer labels (N,),
    unchanged for label compositions (N, n_events) from data v2."""
    y = np.asarray(y)
    if y.ndim == 1:
        eye = torch.eye(n_events, device=device)
        return eye[torch.as_tensor(y, dtype=torch.long, device=device)]
    if y.ndim != 2 or y.shape[1] != n_events:
        raise ValueError(f"labels of shape {y.shape} do not match n_events={n_events}")
    return torch.as_tensor(y, dtype=torch.float32, device=device)


def make_optimizers(model, lr=None, beta1=None, beta2=None):
    """Adam optimizers: one for the generator, one for all *used* discriminators."""
    lr = config.EA_LR if lr is None else lr
    beta1 = config.EA_BETA1 if beta1 is None else beta1
    beta2 = config.EA_BETA2 if beta2 is None else beta2
    opt_g = optim.Adam(model.G.parameters(), lr=lr, betas=(beta1, beta2))
    if hasattr(model, "discriminator_parameters"):
        d_params = model.discriminator_parameters()
    else:
        d_params = list(model.Ds.parameters()) + list(model.Dt.parameters())
    opt_d = optim.Adam(d_params, lr=lr, betas=(beta1, beta2))
    return opt_g, opt_d


def train_step(model, opt_g, opt_d, real, y, n_critic=None):
    """One outer step: ``n_critic`` critic updates, then one generator update.

    ``n_critic=0`` performs a generator-only step (used to probe descent against
    a frozen critic). The real batch is passed to the generator loss so that
    statistic-matching losses (variants V7-V10) can use it.
    """
    n_critic = config.EA_N_CRITIC if n_critic is None else n_critic
    d_losses = []
    for _ in range(n_critic):
        opt_d.zero_grad()
        loss_d = model.discriminator_loss(real, y)
        loss_d.backward()
        opt_d.step()
        d_losses.append(loss_d.item())

    opt_g.zero_grad()
    if "real" in inspect.signature(model.generator_loss).parameters:
        loss_g = model.generator_loss(real.shape[0], y, real=real)
    else:                                   # models without the `real` argument
        loss_g = model.generator_loss(real.shape[0], y)
    loss_g.backward()
    opt_g.step()

    return {
        "loss_d": float(np.mean(d_losses)) if d_losses else float("nan"),
        "loss_g": float(loss_g.item()),
    }


def train(model, X, y, n_epochs=None, batch=None, n_critic=None,
          lr=None, seed=None, device="cpu", cosine=True, on_epoch_end=None, compile=False,
          resume=None, on_state=None):
    """Train ``model`` on dataset arrays ``X`` (N, H, W) or (N, T) and ``y`` (N,) ints.

    Returns a history dict with per-step ``loss_d`` and ``loss_g`` lists and the
    wall-clock training time ``train_s``. ``on_epoch_end(epoch)`` (1-based) is
    called after each epoch, e.g. to evaluate a checkpoint; its time is not
    counted in ``train_s``. ``compile=True`` torch.compiles the generator only: the critics
    stay eager because the gradient penalty needs double backward.

    Mid-run resume: ``on_state(epoch, get_state)`` is called after ``on_epoch_end``; ``get_state()``
    returns the full training state (model, optimizers, schedulers, every RNG, history, elapsed
    training time). Passing such a state as ``resume`` continues from the epoch after it, and the
    run is bit-identical to one that was never stopped (same device type; see tests). Taking the
    state consumes no random numbers, so a run with ``on_state`` equals one without it.
    """
    n_epochs = config.EA_N_EPOCHS if n_epochs is None else n_epochs
    batch = config.EA_BATCH if batch is None else batch
    seed = config.SEED if seed is None else seed

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    maybe_compile(model.G, compile, "generator")

    opt_g, opt_d = make_optimizers(model, lr=lr)
    sched_g = sched_d = None
    if cosine:
        sched_g = optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, n_epochs))
        sched_d = optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, n_epochs))

    Xa = np.asarray(X)
    h = getattr(model, "h", config.EA_H)
    w = getattr(model, "w", config.EA_W)
    Xt = torch.as_tensor(Xa.reshape(Xa.shape[0], 1, h, w), dtype=torch.float32,
                         device=device)
    Y = label_matrix(y, model.n_events, device)

    n = Xt.shape[0]
    history = {"loss_d": [], "loss_g": []}
    start_ep, prev_s = 0, 0.0
    if resume is not None:
        model.load_state_dict(resume["model"])
        opt_g.load_state_dict(resume["opt_g"])
        opt_d.load_state_dict(resume["opt_d"])
        if sched_g is not None:
            sched_g.load_state_dict(resume["sched_g"])
            sched_d.load_state_dict(resume["sched_d"])
        history = {k: list(v) for k, v in resume["history"].items()}
        start_ep, prev_s = int(resume["epoch"]), float(resume["train_s"])
        rng.bit_generator.state = resume["np_rng"]
        np.random.set_state(resume["np_global"])
        random.setstate(resume["py_random"])
        torch.set_rng_state(resume["torch_cpu"])
        if resume.get("torch_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(resume["torch_cuda"])
    t0 = time.time()
    cb_s = 0.0

    def get_state(ep):
        return {"epoch": ep, "model": model.state_dict(), "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "sched_g": sched_g.state_dict() if sched_g is not None else None,
                "sched_d": sched_d.state_dict() if sched_d is not None else None,
                "history": history, "train_s": prev_s + time.time() - t0 - cb_s,
                "np_rng": rng.bit_generator.state, "np_global": np.random.get_state(),
                "py_random": random.getstate(), "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

    for ep in range(start_ep, n_epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            real = Xt[idx]
            yb = Y[idx]
            out = train_step(model, opt_g, opt_d, real, yb, n_critic)
            history["loss_d"].append(out["loss_d"])
            history["loss_g"].append(out["loss_g"])
        if sched_g is not None:
            sched_g.step()
            sched_d.step()
        if on_epoch_end is not None:
            tc = time.time()
            on_epoch_end(ep + 1)
            cb_s += time.time() - tc
        if on_state is not None:
            tc = time.time()
            on_state(ep + 1, lambda: get_state(ep + 1))
            cb_s += time.time() - tc
    history["train_s"] = prev_s + time.time() - t0 - cb_s
    return history
