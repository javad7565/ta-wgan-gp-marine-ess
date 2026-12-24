"""Credential-free ERA5 marine-wind fetch via the Open-Meteo archive API.

Open-Meteo's archive endpoint serves genuine ERA5 reanalysis hourly wind at any
lat/lon with no API key, which sidesteps the Copernicus CDS credential step. We
fetch an hourly wind-speed series for a date range, fill any gaps, and provide an
hourly->5-min interpolation so the series feeds the 48 h @ 5-min dataset builder.

The live HTTP call lives in `_http_fetch` and is never run in tests; everything
else (parsing, NaN-fill, interpolation, cache-first) is injectable/testable.
"""
import json
import os

import numpy as np

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/era5"


def _http_fetch(lat, lon, start_date, end_date, variable, retries=4, backoff=3.0):
    """Live Open-Meteo ERA5 request -> parsed JSON dict. Not exercised by tests.

    Retries on transient network/SSL errors with exponential backoff, since a
    long multi-year fetch occasionally trips a flaky TLS connection or rate limit.
    """
    import time

    import requests
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": variable,
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    last_exc = None
    for attempt in range(retries):
        try:
            r = requests.get(ARCHIVE_URL, params=params, timeout=180)
            r.raise_for_status()
            return r.json()
        except requests.exceptions.RequestException as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(backoff * (2 ** attempt))
    raise last_exc


def _fill_nans(x):
    """Linearly interpolate over NaNs (Open-Meteo returns null for occasional gaps)."""
    x = np.asarray(x, dtype=float)
    good = ~np.isnan(x)
    if good.all():
        return x
    if not good.any():
        raise ValueError("all values missing")
    idx = np.arange(len(x))
    x = x.copy()
    x[~good] = np.interp(idx[~good], idx[good], x[good])
    return x


def parse_response(payload, variable):
    """Extract the hourly wind-speed series for `variable`, NaN-filled."""
    raw = payload["hourly"][variable]
    speed = np.array([np.nan if v is None else v for v in raw], dtype=float)
    return _fill_nans(speed)


def to_5min(hourly_speed):
    """Linearly interpolate an hourly series to 5-min resolution (12x upsample)."""
    hourly = np.asarray(hourly_speed, dtype=float)
    n = len(hourly)
    xh = np.arange(n)
    xf = np.arange(0.0, n - 1 + 1e-9, 1.0 / 12.0)
    return np.interp(xf, xh, hourly)


def _cache_path(cache_dir, lat, lon, start_date, end_date, variable):
    name = f"openmeteo_{variable}_{lat:.3f}_{lon:.3f}_{start_date}_{end_date}.npz"
    return os.path.join(cache_dir, name)


def fetch_openmeteo_era5(lat, lon, start_date, end_date, cache_dir,
                         variable="wind_speed_10m", fetch_fn=None):
    """Cache-first fetch of an hourly ERA5 wind-speed series (m/s).

    On a cache miss, calls `fetch_fn(lat, lon, start_date, end_date, variable)`
    (defaults to the live Open-Meteo request), parses + NaN-fills, and caches an
    `.npz`. Returns a 1-D NumPy array of hourly wind speed.
    """
    os.makedirs(cache_dir, exist_ok=True)
    path = _cache_path(cache_dir, lat, lon, start_date, end_date, variable)
    if os.path.exists(path):
        return np.load(path)["speed"]

    payload = (fetch_fn or _http_fetch)(lat, lon, start_date, end_date, variable)
    speed = parse_response(payload, variable)
    np.savez(path, speed=speed)
    return speed


# ---------------------------------------------------------------------------
# Phase 1 (data v2): multi-variable, multi-product hourly fetch.
#
# Differences from the v1 path above, all deliberate:
#   * the generic ``/v1/archive`` endpoint with ``models=`` so the same code
#     fetches ERA5, ECMWF IFS (2017-) and CERRA (Europe, 1985-2021);
#   * gaps stay NaN (no interpolation); window builders drop windows with gaps;
#   * the time axis is returned and checked for a complete hourly grid;
#   * grid coordinates and DEM elevation are kept for the site check;
#   * polite pacing and 429 handling, because a 30-year x 8-site build is a few
#     thousand API-call units against Open-Meteo's free-tier limits.
# ---------------------------------------------------------------------------

ARCHIVE_V1_URL = "https://archive-api.open-meteo.com/v1/archive"
PRODUCTS = {
    "era5": "ERA5 reanalysis (ECMWF/Copernicus), 0.25 deg, via the Open-Meteo archive API",
    "ecmwf_ifs": "ECMWF IFS analysis, ~9 km, 2017 onward, via the Open-Meteo archive API",
    "cerra": "CERRA regional reanalysis (Copernicus), 5.5 km, Europe, via the Open-Meteo archive API",
}
V2_VARIABLES = ("wind_speed_100m", "wind_speed_10m")


class DailyLimitError(RuntimeError):
    """Open-Meteo's daily quota is used up; rerun later (the cache resumes)."""


_last_call = [0.0]


def _http_fetch_v2(lat, lon, start_date, end_date, variables, model,
                   retries=6, min_interval_s=12.0, timeout=180):
    """Live request to the Open-Meteo archive endpoint. Not exercised by tests."""
    import time

    import requests
    wait = min_interval_s - (time.monotonic() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start_date, "end_date": end_date,
        "hourly": ",".join(variables), "models": model,
        "wind_speed_unit": "ms", "timezone": "UTC",
    }
    last_exc = None
    for attempt in range(retries):
        try:
            r = requests.get(ARCHIVE_V1_URL, params=params, timeout=timeout)
            _last_call[0] = time.monotonic()
            if r.status_code == 429:
                reason = r.text[:300]
                if "daily" in reason.lower():
                    raise DailyLimitError(reason)
                time.sleep(65 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.exceptions.RequestException as exc:
            last_exc = exc
            time.sleep(5.0 * (2 ** attempt))
    raise last_exc or RuntimeError("Open-Meteo request failed (rate limited)")


def parse_hourly(payload, variables, start_date, end_date):
    """Parse an archive response onto the full hourly UTC grid [start, end].

    Returns ``{"time": datetime64[h] array, <var>: float array (NaN = missing),
    "grid_lat", "grid_lon", "elevation", "n_missing": {var: int}}``. Raises if
    the response time axis is not a subset of the expected hourly grid.
    """
    t0 = np.datetime64(f"{start_date}T00", "h")
    t1 = np.datetime64(f"{end_date}T23", "h")
    grid = np.arange(t0, t1 + np.timedelta64(1, "h"), dtype="datetime64[h]")
    times = np.array(payload["hourly"]["time"], dtype="datetime64[h]")
    pos = (times - t0).astype(int)
    if len(times) and (pos.min() < 0 or pos.max() >= len(grid)
                       or len(np.unique(pos)) != len(pos)):
        raise ValueError("response time axis is outside or duplicates the requested hourly grid")
    out = {"time": grid}
    n_missing = {}
    for v in variables:
        vals = np.full(len(grid), np.nan)
        raw = payload["hourly"][v]
        vals[pos] = [np.nan if x is None else x for x in raw]
        out[v] = vals
        n_missing[v] = int(np.isnan(vals).sum())
    out["grid_lat"] = float(payload["latitude"])
    out["grid_lon"] = float(payload["longitude"])
    out["elevation"] = payload.get("elevation")
    out["n_missing"] = n_missing
    return out


def fetch_hourly_v2(lat, lon, years, cache_dir, model="era5", variables=V2_VARIABLES,
                    fetch_fn=None):
    """Cache-first multi-year hourly fetch, one request (and one cache file) per year.

    Returns the same dict as :func:`parse_hourly`, concatenated over ``years``
    (which must be consecutive). A rerun after an interruption only fetches the
    missing years.
    """
    years = list(years)
    if years != list(range(years[0], years[-1] + 1)):
        raise ValueError("years must be consecutive")
    os.makedirs(cache_dir, exist_ok=True)
    fetch = fetch_fn or _http_fetch_v2
    parts = []
    for y in years:
        tag = "-".join(variables)
        path = os.path.join(cache_dir, f"om_{model}_{lat:.3f}_{lon:.3f}_{y}_{tag}.npz")
        if os.path.exists(path):
            with np.load(path, allow_pickle=False) as z:
                part = {k: z[k] for k in z.files}
            meta = json.loads(str(part.pop("meta")))
            part.update(meta)
        else:
            payload = fetch(lat, lon, f"{y}-01-01", f"{y}-12-31", list(variables), model)
            part = parse_hourly(payload, variables, f"{y}-01-01", f"{y}-12-31")
            meta = {k: part[k] for k in ("grid_lat", "grid_lon", "elevation", "n_missing")}
            np.savez_compressed(path, time=part["time"],
                                **{v: part[v] for v in variables},
                                meta=json.dumps(meta))
        parts.append(part)
    out = {"time": np.concatenate([p["time"] for p in parts])}
    for v in variables:
        out[v] = np.concatenate([p[v] for p in parts])
    out["grid_lat"] = parts[0]["grid_lat"]
    out["grid_lon"] = parts[0]["grid_lon"]
    out["elevation"] = parts[0]["elevation"]
    out["n_missing"] = {v: int(np.isnan(out[v]).sum()) for v in variables}
    return out
