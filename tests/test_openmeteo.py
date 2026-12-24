"""Tests for the credential-free Open-Meteo ERA5 fetcher (Task 1.4 support).

The live HTTP call is never exercised in CI: parsing, NaN-filling, hourly->5-min
interpolation, and cache-first behavior are all tested with injected fixtures.
"""
import numpy as np

from ship_ess.engine_a.data import openmeteo as OM


def _fixture(speeds):
    return {
        "latitude": 25.0, "longitude": 58.0,
        "hourly_units": {"wind_speed_10m": "m/s"},
        "hourly": {"time": list(range(len(speeds))), "wind_speed_10m": speeds},
    }


def test_parse_response_extracts_speed():
    j = _fixture([1.0, 2.0, 3.0])
    s = OM.parse_response(j, "wind_speed_10m")
    assert np.allclose(s, [1.0, 2.0, 3.0])


def test_parse_response_fills_missing_values():
    j = _fixture([1.0, None, 3.0])      # Open-Meteo returns null for gaps
    s = OM.parse_response(j, "wind_speed_10m")
    assert np.isfinite(s).all()
    assert abs(s[1] - 2.0) < 1e-9       # linear fill between 1 and 3


def test_to_5min_interpolation_length_and_anchors():
    hourly = np.array([0.0, 12.0, 0.0])
    fine = OM.to_5min(hourly)
    assert len(fine) == (len(hourly) - 1) * 12 + 1
    assert fine[0] == 0.0
    assert abs(fine[12] - 12.0) < 1e-9   # the second hourly anchor
    assert fine[-1] == 0.0
    assert abs(fine[6] - 6.0) < 1e-9     # halfway up the first ramp


def test_fetch_is_cache_first(tmp_path):
    calls = {"n": 0}

    def fake_fetch(lat, lon, start, end, variable):
        calls["n"] += 1
        return _fixture([4.0, 5.0, 6.0, 7.0])

    a = OM.fetch_openmeteo_era5(25.0, 58.0, "2023-01-01", "2023-01-01",
                                str(tmp_path), fetch_fn=fake_fetch)
    # Second call must hit the cache, not the network.
    def boom(*args, **kwargs):
        raise AssertionError("should not re-fetch")

    b = OM.fetch_openmeteo_era5(25.0, 58.0, "2023-01-01", "2023-01-01",
                                str(tmp_path), fetch_fn=boom)
    assert calls["n"] == 1
    assert np.allclose(a, b)
    assert np.allclose(a, [4.0, 5.0, 6.0, 7.0])
