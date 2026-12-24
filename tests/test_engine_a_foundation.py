"""Foundation tests for the engine_a subpackage skeleton."""


def test_torch_available():
    import torch
    # version string like "2.2.1+cu118"; compare major.minor
    major, minor = (int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
    assert (major, minor) >= (2, 0)


def test_device_selectable():
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.zeros(2, 2, device=dev)
    assert x.sum().item() == 0.0


def test_engine_a_subpackages_import():
    import ship_ess.engine_a
    import ship_ess.engine_a.data
    import ship_ess.engine_a.models
    import ship_ess.engine_a.baselines


def test_engine_a_config_present():
    from ship_ess import config
    assert config.EA_T == 576
    assert config.EA_H == 24 and config.EA_W == 24
    assert config.EA_H * config.EA_W == config.EA_T
    assert config.EA_N_EVENTS == 5
    assert config.EA_N_CRITIC == 5
    assert config.EA_LAMBDA_GP == 10.0
