import torch
from ship_ess.engine_a.models.gan import TAWGANGP, gradient_penalty
from ship_ess.engine_a.models.generator import Generator
from ship_ess.engine_a.models.discriminators import (
    SpatialDiscriminator, TemporalDiscriminator,
)
from ship_ess import config


def _labels(B):
    return torch.eye(config.EA_N_EVENTS)[torch.randint(0, config.EA_N_EVENTS, (B,))]


def test_gradient_penalty_nonnegative_and_differentiable():
    d = SpatialDiscriminator()
    real = torch.rand(3, 1, config.EA_H, config.EA_W)
    fake = torch.rand(3, 1, config.EA_H, config.EA_W)
    gp = gradient_penalty(d, real, fake, _labels(3))
    assert gp.item() >= 0.0
    assert gp.requires_grad


def test_assembly_has_three_nets():
    m = TAWGANGP(dim_z=config.EA_DIM_Z, n_events=config.EA_N_EVENTS, seq_len=config.EA_T)
    assert isinstance(m.G, Generator)
    assert isinstance(m.Ds, SpatialDiscriminator)
    assert isinstance(m.Dt, TemporalDiscriminator)


def test_discriminator_loss_scalar_and_backward():
    m = TAWGANGP(seq_len=config.EA_T)
    loss = m.discriminator_loss(torch.rand(4, 1, config.EA_H, config.EA_W), _labels(4))
    assert loss.dim() == 0
    loss.backward()
    assert any(p.grad is not None for p in m.Ds.parameters())


def test_generator_loss_scalar_and_backward():
    m = TAWGANGP(seq_len=config.EA_T)
    loss = m.generator_loss(4, _labels(4))
    assert loss.dim() == 0
    loss.backward()
    assert any(p.grad is not None for p in m.G.parameters())


def test_discriminator_step_does_not_touch_generator():
    m = TAWGANGP(seq_len=config.EA_T)
    m.discriminator_loss(torch.rand(2, 1, config.EA_H, config.EA_W), _labels(2)).backward()
    assert all(p.grad is None for p in m.G.parameters())
