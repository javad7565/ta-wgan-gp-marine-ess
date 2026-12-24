"""Tests for the TA-WGAN-GP training loop (engine_a Task 2.6).

Tiny configs throughout so the suite runs on CPU in seconds. The model
architecture is fixed (>1M-param generator), so we keep N, batch, epochs and
n_critic small rather than shrinking the nets.
"""
import math

import numpy as np
import torch

from ship_ess import config
from ship_ess.engine_a.models.gan import TAWGANGP
from ship_ess.engine_a import train as T


def _tiny_model():
    return TAWGANGP(
        dim_z=config.EA_DIM_Z,
        n_events=config.EA_N_EVENTS,
        seq_len=config.EA_T,
    )


def _tiny_data(n=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, config.EA_H, config.EA_W)).astype(np.float32)
    y = rng.integers(0, config.EA_N_EVENTS, size=n)
    return X, y


def test_make_optimizers_uses_config_betas_and_splits_params():
    m = _tiny_model()
    opt_g, opt_d = T.make_optimizers(m)
    # Betas come from config.
    assert opt_g.defaults["betas"] == (config.EA_BETA1, config.EA_BETA2)
    assert opt_d.defaults["betas"] == (config.EA_BETA1, config.EA_BETA2)
    # opt_g owns exactly the generator params; opt_d owns both critics' params.
    g_ids = {id(p) for grp in opt_g.param_groups for p in grp["params"]}
    d_ids = {id(p) for grp in opt_d.param_groups for p in grp["params"]}
    assert g_ids == {id(p) for p in m.G.parameters()}
    expected_d = {id(p) for p in m.Ds.parameters()} | {id(p) for p in m.Dt.parameters()}
    assert d_ids == expected_d
    assert g_ids.isdisjoint(d_ids)


def test_train_step_updates_both_nets_with_finite_losses():
    m = _tiny_model()
    opt_g, opt_d = T.make_optimizers(m)
    real = torch.rand(4, 1, config.EA_H, config.EA_W)
    y = torch.eye(config.EA_N_EVENTS)[torch.randint(0, config.EA_N_EVENTS, (4,))]

    g_before = [p.detach().clone() for p in m.G.parameters()]
    d_before = [p.detach().clone() for p in m.Ds.parameters()]

    out = T.train_step(m, opt_g, opt_d, real, y, n_critic=2)

    assert math.isfinite(out["loss_d"]) and math.isfinite(out["loss_g"])
    assert any(not torch.equal(a, b) for a, b in zip(g_before, m.G.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(d_before, m.Ds.parameters()))


def test_train_loop_returns_finite_history():
    m = _tiny_model()
    X, y = _tiny_data(n=8)
    hist = T.train(m, X, y, n_epochs=2, batch=4, n_critic=1, seed=1)
    assert set(hist) >= {"loss_d", "loss_g"}
    # 2 epochs * 2 batches = 4 steps.
    assert len(hist["loss_g"]) == 4
    assert all(math.isfinite(v) for v in hist["loss_d"] + hist["loss_g"])


def test_generator_only_steps_reduce_generator_loss_against_frozen_critic():
    """With the critics frozen, repeated generator updates must descend the
    generator loss it is given — a direct check that the optimizer is wired to
    minimize the loss (no adversarial moving target)."""
    m = _tiny_model()
    for p in m.Ds.parameters():
        p.requires_grad_(False)
    for p in m.Dt.parameters():
        p.requires_grad_(False)
    opt_g, opt_d = T.make_optimizers(m)
    real = torch.rand(4, 1, config.EA_H, config.EA_W)
    y = torch.eye(config.EA_N_EVENTS)[torch.randint(0, config.EA_N_EVENTS, (4,))]

    losses = [
        T.train_step(m, opt_g, opt_d, real, y, n_critic=0)["loss_g"]
        for _ in range(20)
    ]
    assert np.mean(losses[-5:]) < np.mean(losses[:5])


def test_train_is_reproducible_under_fixed_seed():
    X, y = _tiny_data(n=8)
    # Identical initial weights so the test isolates train()'s own determinism
    # (z sampling + batch shuffling) from model-init randomness.
    torch.manual_seed(0)
    m1 = _tiny_model()
    torch.manual_seed(0)
    m2 = _tiny_model()
    h1 = T.train(m1, X, y, n_epochs=1, batch=4, n_critic=1, seed=7)
    h2 = T.train(m2, X, y, n_epochs=1, batch=4, n_critic=1, seed=7)
    assert np.allclose(h1["loss_g"], h2["loss_g"])
    assert np.allclose(h1["loss_d"], h2["loss_d"])
