"""Tests that ablations are produced by actually-disabled components (Task 2.11).

Each flag must materially remove the named component (identity attention, no
spectral-norm parametrization, no temporal-critic gradient) — not merely rename
it — so an ablation table row is real, never hand-typed.
"""
import torch

from ship_ess import config
from ship_ess.engine_a.models.generator import Generator
from ship_ess.engine_a.models.discriminators import SpatialDiscriminator
from ship_ess.engine_a.models.gan import TAWGANGP


def _labels(B):
    return torch.eye(config.EA_N_EVENTS)[torch.randint(0, config.EA_N_EVENTS, (B,))]


def test_generator_attention_ablation_is_identity():
    g = Generator(use_attention=False)
    assert isinstance(g.attn, torch.nn.Identity)
    out = g(torch.randn(2, config.EA_DIM_Z), _labels(2))
    assert out.shape == (2, 1, config.EA_H, config.EA_W)


def test_generator_keeps_attention_by_default():
    assert not isinstance(Generator().attn, torch.nn.Identity)


def test_spatial_discriminator_spectral_norm_toggle():
    on = SpatialDiscriminator()
    off = SpatialDiscriminator(use_spectral_norm=False)
    assert hasattr(on.conv1, "weight_orig")        # SN reparametrization present
    assert not hasattr(off.conv1, "weight_orig")
    off(torch.rand(2, 1, config.EA_H, config.EA_W), _labels(2))   # still runs


def test_spatial_discriminator_attention_ablation_is_identity():
    assert isinstance(SpatialDiscriminator(use_attention=False).attn, torch.nn.Identity)


def test_temporal_ablation_leaves_Dt_without_gradient():
    m = TAWGANGP(seq_len=config.EA_T, use_temporal=False)
    loss = m.discriminator_loss(torch.rand(4, 1, config.EA_H, config.EA_W), _labels(4))
    assert loss.dim() == 0
    loss.backward()
    assert all(p.grad is None for p in m.Dt.parameters())


def test_proposed_model_is_spectral_norm_free_by_default():
    # The shipped TA-WGAN-GP is SN-free: the ablation showed spectral norm hurts
    # on the marine regime, so neither critic should carry the SN reparametrization.
    m = TAWGANGP(seq_len=config.EA_T)
    assert not hasattr(m.Ds.conv1, "weight_orig")
    assert not hasattr(m.Dt.conv1, "weight_orig")


def test_temporal_on_by_default_uses_Dt():
    m = TAWGANGP(seq_len=config.EA_T)
    m.discriminator_loss(torch.rand(4, 1, config.EA_H, config.EA_W), _labels(4)).backward()
    assert any(p.grad is not None for p in m.Dt.parameters())


def test_generator_loss_temporal_ablation_excludes_Dt():
    m = TAWGANGP(seq_len=config.EA_T, use_temporal=False)
    m.generator_loss(4, _labels(4)).backward()
    assert all(p.grad is None for p in m.Dt.parameters())
