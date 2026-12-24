import torch
from ship_ess.engine_a.models.attention import SelfAttention2d


def test_output_shape_preserved():
    m = SelfAttention2d(16)
    x = torch.randn(4, 16, 8, 8)
    assert m(x).shape == x.shape


def test_gamma_zero_is_identity():
    m = SelfAttention2d(16)            # gamma initialized to 0
    x = torch.randn(2, 16, 6, 6)
    assert torch.allclose(m(x), x, atol=1e-6)


def test_gamma_learnable_and_zero_init():
    m = SelfAttention2d(16)
    assert m.gamma.requires_grad
    assert float(m.gamma) == 0.0


def test_small_channel_reduction_clamped():
    m = SelfAttention2d(4, reduction=8)   # 4//8 == 0 -> clamp to 1
    x = torch.randn(1, 4, 5, 5)
    assert m(x).shape == x.shape


def test_gradients_flow_through_attention():
    m = SelfAttention2d(8)
    # nudge gamma off zero so the attention path contributes to the gradient
    with torch.no_grad():
        m.gamma.fill_(0.5)
    x = torch.randn(2, 8, 4, 4, requires_grad=True)
    m(x).sum().backward()
    assert x.grad is not None
    assert m.query.weight.grad is not None
