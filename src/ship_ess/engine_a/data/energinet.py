"""Measured 5-min offshore wind power from Energinet (setting M5, Phase 1).

Source: Energi Data Service, dataset ``ElectricityProdex5MinRealtime``, column
``OffshoreWindPower`` (MW) for the price areas DK1 (west, North Sea) and DK2
(east, Baltic). The record starts on 2015-01-01 (Danish time). Reachable from
the main PC in Iran (checked 2026-11-28); the API rate-limits bursts (HTTP 429),
so requests are paced and retried.

The series is aggregate measured production of all offshore farms in an area,
so its scale grows when new farms connect (DK1: Horns Rev 3, 2019; DK2:
Kriegers Flak, 2021). ``normalize`` therefore divides by a per-year scale and
records it; see its docstring for the methods.

Missing 5-min steps stay NaN (no interpolation); window builders drop windows
that contain a gap.
"""
import json
import os

import numpy as np

API_URL = "https://api.energidataservice.dk/dataset/ElectricityProdex5MinRealtime"
DATASET = "ElectricityProdex5MinRealtime"
AREAS = ("DK1", "DK2")
FIRST_YEAR = 2015
SOURCE = ("Energinet, Energi Data Service, dataset ElectricityProdex5MinRealtime "
          "(OffshoreWindPower, MW), https://www.energidataservice.dk/")
STEP = np.timedelta64(5, "m")

_last_call = [0.0]


def _http_fetch(start, end, areas, retries=8, min_interval_s=3.0, timeout=180):
    """Live request for [start, end) (Danish-time strings, padded by the caller).

    Not exercised by tests. Returns the list of records.
    """
    import time

    import requests
    wait = min_interval_s - (time.monotonic() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    params = {
        "start": start, "end": end,
        "columns": "Minutes5UTC,PriceArea,OffshoreWindPower",
        "filter": json.dumps({"PriceArea": list(areas)}),
        "sort": "Minutes5UTC", "limit": 0,
    }
    last_exc = None
    for attempt in range(retries):
        try:
            r = requests.get(API_URL, params=params, timeout=timeout)
            _last_call[0] = time.monotonic()
            if r.status_code == 429:
                time.sleep(62)
                continue
            r.raise_for_status()
            return r.json()["records"]
        except requests.exceptions.RequestException as exc:
            last_exc = exc
            time.sleep(5.0 * (2 ** min(attempt, 4)))
    raise last_exc or RuntimeError("Energinet request failed (rate limited)")


def month_grid(year, month):
    """5-min UTC grid for one calendar month (UTC), as datetime64[m]."""
    t0 = np.datetime64(f"{year:04d}-{month:02d}", "M")
    return np.arange(t0.astype("datetime64[m]"), (t0 + 1).astype("datetime64[m]"), STEP)


def parse_records(records, areas, grid):
    """Place records on ``grid`` per area. Returns {area: float array, NaN = missing}.

    Records outside the grid are ignored (the request is padded to cover the
    UTC/Danish-time offset). Duplicate timestamps keep the last record.
    """
    t0 = grid[0]
    out = {a: np.full(len(grid), np.nan) for a in areas}
    for rec in records:
        a = rec.get("PriceArea")
        if a not in out:
            continue
        v = rec.get("OffshoreWindPower")
        if v is None:
            continue
        t = np.datetime64(rec["Minutes5UTC"], "m")
        i = int((t - t0) // STEP)
        if 0 <= i < len(grid) and (t - t0) % STEP == np.timedelta64(0, "m"):
            out[a][i] = float(v)
    return out


def fetch_energinet(start_year, end_year, cache_dir, areas=AREAS, fetch_fn=None,
                    end_month=12):
    """Cache-first monthly fetch for ``start_year``..``end_year`` (inclusive).

    Returns ``{"time": datetime64[m] array, <area>: MW array}`` on a complete
    5-min UTC grid. One cache file per month, so an interrupted build resumes.
    ``end_month`` truncates the last year (for a year still in progress).
    """
    os.makedirs(cache_dir, exist_ok=True)
    fetch = fetch_fn or _http_fetch
    times, vals = [], {a: [] for a in areas}
    for y in range(start_year, end_year + 1):
        for m in range(1, (end_month if y == end_year else 12) + 1):
            grid = month_grid(y, m)
            path = os.path.join(cache_dir, f"energinet_{'-'.join(areas)}_{y:04d}-{m:02d}.npz")
            if os.path.exists(path):
                with np.load(path) as z:
                    part = {a: z[a] for a in areas}
            else:
                pad0 = (grid[0] - np.timedelta64(1, "D")).astype("datetime64[m]")
                pad1 = (grid[-1] + np.timedelta64(1, "D")).astype("datetime64[m]")
                recs = fetch(str(pad0)[:16], str(pad1)[:16], list(areas))
                part = parse_records(recs, areas, grid)
                np.savez_compressed(path, **part)
            times.append(grid)
            for a in areas:
                vals[a].append(part[a])
    out = {"time": np.concatenate(times)}
    for a in areas:
        out[a] = np.concatenate(vals[a])
    return out


CAPACITY_URL = "https://api.energidataservice.dk/dataset/CapacityPerMunicipality"
CAPACITY_DATASET = "CapacityPerMunicipality"
# Pseudo-municipality codes used for offshore farms not tied to a municipality.
# Code 1 appears in 2026-03 with 1058.4 MW / 72 turbines (Thor, west of Jutland).
PSEUDO_MUNI_AREA = {1: "DK1"}


def muni_area(muni):
    """Price area of a Danish municipality code: Zealand, Lolland-Falster and
    Bornholm (codes up to 400) are DK2; Funen and Jutland (above 400) are DK1."""
    muni = int(muni)
    if muni in PSEUDO_MUNI_AREA:
        return PSEUDO_MUNI_AREA[muni]
    return "DK2" if muni <= 400 else "DK1"


def _http_fetch_capacity(retries=8, timeout=180):
    """Live request for the whole monthly capacity table. Not exercised by tests."""
    import time

    import requests
    params = {"limit": 0, "sort": "Month",
              "columns": "Month,MunicipalityNo,OffshoreWindCapacity,NumberOffshoreWindGenerators"}
    for attempt in range(retries):
        r = requests.get(CAPACITY_URL, params=params, timeout=timeout)
        if r.status_code == 429:
            time.sleep(62)
            continue
        r.raise_for_status()
        return r.json()["records"]
    raise RuntimeError("Energinet capacity request failed (rate limited)")


def fetch_capacity_table(cache_dir, fetch_fn=None):
    """Cache-first copy of the offshore columns of ``CapacityPerMunicipality``."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "capacity_per_municipality.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    recs = (fetch_fn or _http_fetch_capacity)()
    with open(path, "w") as f:
        json.dump(recs, f)
    return recs


def area_capacity_monthly(records, exclude_munis=(), require_turbines=True):
    """Monthly installed offshore MW per price area from the capacity table.

    Rows with zero offshore turbines are ignored when ``require_turbines`` is
    True (Kriegers Flak is booked at full MW with 0 turbines from 2020-10).
    ``exclude_munis`` drops whole municipalities (e.g. a suspected duplicate).
    Returns ``({area: {"YYYY-MM": MW}}, {area: {"YYYY-MM": {muni: MW}}})``.
    """
    excl = {int(m) for m in exclude_munis}
    tot, parts = {}, {}
    for r in records:
        mw = r.get("OffshoreWindCapacity") or 0.0
        n = r.get("NumberOffshoreWindGenerators")
        muni = int(r["MunicipalityNo"])
        if mw <= 0 or muni in excl or (require_turbines and not n):
            continue
        a, m = muni_area(muni), r["Month"][:7]
        tot.setdefault(a, {}).setdefault(m, 0.0)
        tot[a][m] += float(mw)
        parts.setdefault(a, {}).setdefault(m, {})[muni] = float(mw)
    return tot, parts


def monthly_scale(times, cap_by_month):
    """Per-sample scale from a {"YYYY-MM": MW} table; months before the first
    entry take the first entry (the table starts 2016-01). Returns (scale, backfilled_months)."""
    keys = sorted(cap_by_month)
    first = keys[0]
    months = times.astype("datetime64[M]").astype(str)
    uniq = np.unique(months)
    lookup, back = {}, []
    for m in uniq:
        if m in cap_by_month:
            lookup[m] = cap_by_month[m]
        elif m < first:
            lookup[m] = cap_by_month[first]
            back.append(str(m))
        else:
            prev = [k for k in keys if k <= m]
            lookup[m] = cap_by_month[prev[-1]]
    return np.array([lookup[m] for m in months], dtype=float), back


def commissioning_months(times, mw, cap_by_month, reach=0.85, min_increase=0.05):
    """Months in which booked capacity is ahead of the farms actually producing.

    New farms enter ``CapacityPerMunicipality`` when booked, often months
    before they export at full power (DK1 Horns Rev 3 booked 2018-12, full
    output 2019-07; DK2 Kriegers Flak booked 2021-01..04, full output 2021-06).
    Dividing by booked capacity in those months understates the capacity
    factor. Rule: after every booked increase of more than ``min_increase``
    (relative), flag months until the first month whose peak 5-min output
    reaches ``reach`` x the booked capacity. Returns a sorted list of
    "YYYY-MM" strings.
    """
    mw = np.asarray(mw, dtype=float)
    months = np.asarray(times).astype("datetime64[M]").astype(str)
    peak = {}
    for m in np.unique(months):
        v = mw[months == m]
        v = v[~np.isnan(v)]
        peak[m] = float(v.max()) if v.size else np.nan
    keys = sorted(cap_by_month)
    flagged, open_cap = [], None
    for i, m in enumerate(keys):
        cap = cap_by_month[m]
        if i > 0 and cap > (1 + min_increase) * cap_by_month[keys[i - 1]]:
            open_cap = cap
        if open_cap is not None:
            open_cap = max(open_cap, cap)
            pk = peak.get(m, np.nan)
            if np.isfinite(pk) and pk >= reach * open_cap:
                open_cap = None
            else:
                flagged.append(m)
    return [m for m in flagged if m in peak]          # only months covered by the data


def normalize(mw, times, method="annual_q999", capacity_mw=None):
    """Map MW to [0, 1] capacity factor with a per-calendar-year scale.

    Methods:
      * ``"annual_q999"`` (default): scale = 99.9th percentile of that year's
        production, a proxy for available offshore capacity. It absorbs farm
        additions but also any year-to-year change in the windiest hours.
      * ``"capacity"``: scale = ``capacity_mw[year]`` (installed offshore MW, from
        an external register). Use this once a verified capacity table exists.
      * ``"capacity_monthly"``: scale = installed offshore MW of the same month,
        ``capacity_mw = {"YYYY-MM": MW}`` (see :func:`area_capacity_monthly`).

    Returns ``(norm, scales)`` where ``scales`` maps year -> MW used.
    """
    mw = np.asarray(mw, dtype=float)
    if method == "capacity_monthly":
        # capacity_mw: {"YYYY-MM": MW} from area_capacity_monthly
        scale, back = monthly_scale(times, capacity_mw)
        norm = np.clip(mw / scale, 0.0, 1.0)
        months = sorted(capacity_mw)
        return norm, {"first_month": months[0], "last_month": months[-1],
                      "backfilled_months": back,
                      "mw_by_month": {k: capacity_mw[k] for k in months}}
    years = times.astype("datetime64[Y]").astype(int) + 1970
    norm = np.full_like(mw, np.nan)
    scales = {}
    for y in np.unique(years):
        sel = years == y
        if method == "annual_q999":
            good = mw[sel][~np.isnan(mw[sel])]
            if good.size == 0:
                continue
            s = float(np.quantile(good, 0.999))
        elif method == "capacity":
            if capacity_mw is None or int(y) not in capacity_mw:
                raise ValueError(f"capacity_mw has no entry for {y}")
            s = float(capacity_mw[int(y)])
        else:
            raise ValueError(f"unknown method {method!r}")
        if s <= 0:
            raise ValueError(f"non-positive scale for {y}")
        scales[int(y)] = s
        norm[sel] = np.clip(mw[sel] / s, 0.0, 1.0)
    return norm, scales
