"""Phase 0: generalized fold shapes, sequence-discriminator family, statistic
losses, and backward compatibility with the earlier model."""
import pytest
import torch

from ship_ess import config
from ship_ess.engine_a.models.discriminators import SpatialDiscriminator, TemporalDiscriminator
from ship_ess.engine_a.models.gan import TAWGANGP, gradient_penalty
from ship_ess.engine_a.models.generator import Generator
from ship_ess.engine_a.models.seq_discriminators import (
    SEQ_KINDS, build_seq_discriminator, count_params, match_width,
)
from ship_ess.engine_a.models import stat_losses as SL
from ship_ess.engine_a.variants import VARIANTS, variant_kwargs

FOLDS = [(8, 24), (16, 12), (4, 48), (24, 24)]


def _y(B, n=5):
    return torch.eye(n)[torch.randint(0, n, (B,))]


def test_eaai_default_parameter_counts_unchanged():
    # Values of the earlier complexity table (tab_complexity.tex).
    m = TAWGANGP(seq_len=576)
    assert sum(p.numel() for p in m.parameters()) == 10_105_437


@pytest.mark.parametrize("h,w", FOLDS)
def test_generator_and_folded_discriminator_any_fold(h, w):
    G = Generator(h=h, w=w, use_attention=False)
    x = G(torch.randn(3, 100), _y(3))
    assert x.shape == (3, 1, h, w)
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0
    D = SpatialDiscriminator(h=h, w=w, use_spectral_norm=False, use_attention=False)
    assert D(x, _y(3)).shape == (3, 1)


def test_generator_feature_attention_option():
    G = Generator(h=8, w=24, use_attention=True, attn_at="feature")
    assert G(torch.randn(2, 100), _y(2)).shape == (2, 1, 8, 24)
    assert any("attn_feat" in k for k in G.state_dict())


def test_fold_must_be_divisible_by_four():
    with pytest.raises(ValueError):
        Generator(h=6, w=32)


@pytest.mark.parametrize("n_layers,rf", [(2, 13), (3, 29), (4, 61), (5, 125)])
def test_cnn_receptive_field(n_layers, rf):
    d = TemporalDiscriminator(192, use_spectral_norm=False, n_layers=n_layers, head="mean")
    assert d.receptive_field == rf
    assert d(torch.rand(2, 192)).shape == (2, 1)


@pytest.mark.parametrize("kind", [k for k in SEQ_KINDS if k != "cnn_cond"])
def test_seq_discriminator_shapes_and_double_backward(kind):
    d = build_seq_discriminator(kind, 192)
    real, fake = torch.rand(4, 1, 8, 24), torch.rand(4, 1, 8, 24)
    assert d(real).shape == (4, 1)
    gp = gradient_penalty(lambda x: d(x), real, fake)
    gp.backward()                       # needs a double-backward-safe forward
    assert any(p.grad is not None for p in d.parameters())


def test_conditional_seq_discriminator_uses_labels():
    d = build_seq_discriminator("cnn_cond", 192)
    x = torch.rand(4, 192)
    y1, y2 = torch.eye(5)[[0, 0, 0, 0]], torch.eye(5)[[1, 1, 1, 1]]
    assert d(x, y1).shape == (4, 1)
    assert not torch.allclose(d(x, y1), d(x, y2))


@pytest.mark.parametrize("kind", ["tcn", "gru", "transformer", "spectral"])
def test_width_matching_within_ten_percent(kind):
    target = count_params(build_seq_discriminator("cnn", 192))
    width, n = match_width(kind, 192, target)
    assert abs(n - target) / target <= 0.10


def test_statistic_losses_are_differentiable_and_zero_on_identical_batches():
    real = torch.rand(8, 192)
    fake = real.clone().requires_grad_(True)
    cfg = {"acf_lags": list(range(1, 25)), "ramp_horizons": [1, 3, 6]}
    total = SL.stat_loss(fake, real, {"acf": 1.0, "psd": 1.0, "ramp": 1.0}, cfg)
    assert float(total) < 1e-5
    noisy = (real + 0.2 * torch.randn_like(real)).requires_grad_(True)
    loss = SL.stat_loss(noisy, real, {"acf": 1.0, "psd": 1.0, "ramp": 1.0}, cfg)
    assert float(loss) > 1e-3
    loss.backward()
    assert noisy.grad is not None and torch.isfinite(noisy.grad).all()


@pytest.mark.parametrize("vid", list(VARIANTS))
def test_every_variant_builds_and_both_losses_backprop(vid):
    kw = variant_kwargs(vid, 192, 8, 24, 1.0)
    m = TAWGANGP(**kw)
    real, y = torch.rand(4, 1, 8, 24), _y(4)
    m.discriminator_loss(real, y).backward()
    assert all(p.grad is None for p in m.G.parameters())
    m.zero_grad()
    m.generator_loss(4, y, real=real).backward()
    assert any(p.grad is not None for p in m.G.parameters())


def test_capacity_control_adds_about_the_sequence_discriminator_params():
    target = count_params(build_seq_discriminator("cnn", 192))
    base = TAWGANGP(**variant_kwargs("V0", 192, 8, 24, 1.0)).n_params()["D_fold"]
    wide = TAWGANGP(**variant_kwargs("V11", 192, 8, 24, 1.0)).n_params()["D_fold"]
    assert abs((wide - base) - target) / target < 0.05


def test_unused_sequence_discriminator_excluded_from_optimizer_params():
    m = TAWGANGP(**variant_kwargs("V0", 192, 8, 24, 1.0))
    ids = {id(p) for p in m.discriminator_parameters()}
    assert not ids & {id(p) for p in m.Dt.parameters()}
    assert m.n_params()["D_seq"] == 0


def test_dilated_conv1d_matches_dilated_conv_and_its_double_backward():
    import torch
    import torch.nn as nn
    from ship_ess.engine_a.models.seq_discriminators import dilated_conv1d
    torch.manual_seed(0)
    for T, d in ((192, 4), (576, 16), (192, 1), (190, 4)):     # 190 % 4 != 0 -> fallback path
        conv = nn.Conv1d(6, 5, 3, dilation=d, padding=d).double()
        x = torch.randn(3, 6, T, dtype=torch.float64, requires_grad=True)
        a, b = conv(x), dilated_conv1d(conv, x)
        assert torch.allclose(a, b, atol=1e-12)
        ga, = torch.autograd.grad(a.pow(2).sum(), x, create_graph=True)
        gb, = torch.autograd.grad(b.pow(2).sum(), x, create_graph=True)
        assert torch.allclose(ga, gb, atol=1e-10)
        wa, = torch.autograd.grad(ga.pow(2).sum(), conv.weight)
        wb, = torch.autograd.grad(gb.pow(2).sum(), conv.weight)
        assert torch.allclose(wa, wb, atol=1e-8)


def test_patch_gru_v3_shapes_params_and_double_backward():
    import torch
    from ship_ess.engine_a.models.seq_discriminators import (
        GRUDiscriminator, build_seq_discriminator, count_params)
    from ship_ess.engine_a.variants import variant_kwargs
    for T, patch in ((192, 8), (576, 24)):
        kw = variant_kwargs("V3", T, 8 if T == 192 else 24, 24, 1.0)
        assert kw["seq_disc_kwargs"]["n_tokens"] == 24
        D = build_seq_discriminator("gru", T, **kw["seq_disc_kwargs"])
        assert D.patch == patch
        target = count_params(build_seq_discriminator("cnn", T))
        assert abs(count_params(D) - target) / target <= 0.10
        x = torch.randn(4, T, requires_grad=True)
        g, = torch.autograd.grad(D(x).sum(), x, create_graph=True)
        g.pow(2).sum().backward()                     # gradient penalty path
        assert all(p.grad is not None for p in D.gru.parameters())
    with pytest.raises(ValueError):
        GRUDiscriminator(190, n_tokens=24)
