import inspect
import torch
import torch.nn as nn
from ship_ess.engine_a.models.discriminators import (
    SpatialDiscriminator, TemporalDiscriminator,
)
from ship_ess import config


def _labels(B):
    idx = torch.randint(0, config.EA_N_EVENTS, (B,))
    return torch.eye(config.EA_N_EVENTS)[idx]


def test_spatial_output_shape():
    d = SpatialDiscriminator(config.EA_N_EVENTS)
    assert d(torch.randn(4, 1, config.EA_H, config.EA_W), _labels(4)).shape == (4, 1)


def test_spatial_no_sigmoid():
    d = SpatialDiscriminator()
    assert not any(isinstance(m, nn.Sigmoid) for m in d.modules())


def test_spatial_gradients_flow():
    d = SpatialDiscriminator()
    d(torch.randn(2, 1, config.EA_H, config.EA_W), _labels(2)).sum().backward()
    assert any(p.grad is not None for p in d.parameters())


def test_temporal_output_shape():
    d = TemporalDiscriminator(config.EA_T)
    assert d(torch.randn(4, 1, config.EA_H, config.EA_W)).shape == (4, 1)


def test_temporal_is_unconditional():
    d = TemporalDiscriminator()
    assert "y" not in inspect.signature(d.forward).parameters


def test_temporal_no_sigmoid():
    d = TemporalDiscriminator()
    assert not any(isinstance(m, nn.Sigmoid) for m in d.modules())


def test_temporal_gradients_flow():
    d = TemporalDiscriminator()
    d(torch.randn(2, 1, config.EA_H, config.EA_W)).sum().backward()
    assert any(p.grad is not None for p in d.parameters())
