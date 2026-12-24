import numpy as np
from ship_ess.engine_a.data.power_curve import power_from_speed


def test_region_boundaries():
    v = np.array([0., 3., 12., 20., 25., 26.])
    p = power_from_speed(v, rated_kw=100.)
    assert p[0] == 0.0                 # below cut-in
    assert p[1] == 0.0                 # at cut-in -> 0
    assert abs(p[2] - 100.) < 1e-9     # at rated
    assert abs(p[3] - 100.) < 1e-9     # flat region
    assert abs(p[4] - 100.) < 1e-9     # at cut-out (inclusive)
    assert p[5] == 0.0                 # above cut-out


def test_cubic_region_monotonic_and_bounded():
    v = np.linspace(3., 12., 50)
    p = power_from_speed(v, rated_kw=100.)
    assert np.all(np.diff(p) >= 0)              # monotincreasing
    assert np.all(p >= 0) and np.all(p <= 100.) # bounded
    mid = power_from_speed(np.array([7.5]), rated_kw=100.)[0]
    assert 0. < mid < 100.                      # genuinely interpolated


def test_scalar_input_accepted():
    p = power_from_speed(15.0, rated_kw=250.)
    assert float(p) == 250.0


def test_scales_with_rated():
    p1 = power_from_speed(8.0, rated_kw=100.)
    p2 = power_from_speed(8.0, rated_kw=200.)
    assert abs(float(p2) - 2 * float(p1)) < 1e-9
