import torch
from ship_ess.engine_a.models.generator import Generator
from ship_ess.engine_a.models.attention import SelfAttention2d
from ship_ess import config


def _labels(B):
    idx = torch.randint(0, config.EA_N_EVENTS, (B,))
    return torch.eye(config.EA_N_EVENTS)[idx]


def test_generator_output_shape_and_range():
    g = Generator(dim_z=config.EA_DIM_Z, n_events=config.EA_N_EVENTS)
    B = 4
    out = g(torch.randn(B, config.EA_DIM_Z), _labels(B))
    assert out.shape == (B, 1, config.EA_H, config.EA_W)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_generator_param_count_substantial():
    g = Generator()
    assert sum(p.numel() for p in g.parameters()) > 1_000_000


def test_generator_uses_attention():
    assert isinstance(Generator().attn, SelfAttention2d)


def test_generator_gradients_flow():
    g = Generator()
    g(torch.randn(2, config.EA_DIM_Z), _labels(2)).sum().backward()
    assert g.fc1.weight.grad is not None
    assert g.deconv2.weight.grad is not None


def test_generator_label_conditioning_matters():
    torch.manual_seed(0)
    g = Generator().eval()
    z = torch.randn(1, config.EA_DIM_Z)
    y0 = torch.eye(config.EA_N_EVENTS)[[0]]
    y1 = torch.eye(config.EA_N_EVENTS)[[1]]
    assert not torch.allclose(g(z, y0), g(z, y1))
