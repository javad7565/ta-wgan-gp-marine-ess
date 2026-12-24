import pytest
import torch

from ship_ess.engine_a.models.gan import TAWGANGP
from ship_ess.engine_a.models.generator import Generator, Generator1D, match_generator_1d
from ship_ess.engine_a.variants import variant_kwargs


def test_param_match_and_shape():
    c, n, target = match_generator_1d(8, 24)
    assert abs(n - target) <= 0.1 * target
    g = Generator1D(base_ch=c, h=8, w=24)
    x = g(torch.randn(4, 100), torch.rand(4, 5))
    assert x.shape == (4, 1, 8, 24) and (x >= 0).all() and (x <= 1).all()


def test_1d_generator_does_not_see_the_fold():
    """Same T, other fold: same parameters, and the same flattened output for the same weights and inputs."""
    torch.manual_seed(0)
    a = Generator1D(base_ch=35, h=8, w=24)
    b = Generator1D(base_ch=35, h=16, w=12)
    b.load_state_dict(a.state_dict())
    z, y = torch.randn(3, 100), torch.rand(3, 5)
    assert torch.equal(a(z, y).reshape(3, -1), b(z, y).reshape(3, -1))


def test_v14_model_trains_one_step():
    kw = variant_kwargs("V14", 192, 8, 24, 1.0)
    assert kw["generator"] == "1d" and kw["use_folded"] is False and kw["alpha_temporal"] == 1.0
    m = TAWGANGP(dim_z=100, n_events=5, **kw)
    assert isinstance(m.G, Generator1D) and m.Ds is None
    real, y = torch.rand(8, 1, 8, 24), torch.rand(8, 5)
    m.discriminator_loss(real, y).backward()
    m.generator_loss(8, y, real).backward()
    assert m.n_params()["D_fold"] == 0


def test_folded_variants_unchanged():
    """Adding the option must not change how V1 is built (same RNG use, same weights)."""
    kw = variant_kwargs("V1", 192, 8, 24, 1.0, weight=1.5)
    assert "generator" not in kw
    torch.manual_seed(0)
    m1 = TAWGANGP(dim_z=100, n_events=5, **kw)
    torch.manual_seed(0)
    m2 = TAWGANGP(dim_z=100, n_events=5, generator="folded", **kw)
    assert isinstance(m1.G, Generator)
    for (k, p), (_, q) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(p, q), k
    with pytest.raises(ValueError):
        TAWGANGP(dim_z=100, n_events=5, generator="2d", **kw)
