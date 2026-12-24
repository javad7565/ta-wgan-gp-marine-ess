"""Phase 1 data builder (data v2): multi-site hourly ERA5/IFS/CERRA + measured 5-min.

Settings (Table 1 of the paper):

  =====  ==========================  ======  =====  ========  ===============
  name   source                      window  fold   stride    role
  =====  ==========================  ======  =====  ========  ===============
  H8     hourly, native              192 h   8x24   24 h      main results
  H24    hourly, native              576 h   24x24  24 h      long lulls
  I5     hourly ERA5 -> 5-min interp 48 h    24x24  24 h      control (A6)
  M5     Energinet 5-min, measured   48 h    24x24  24 h      measured check
  =====  ==========================  ======  =====  ========  ===============

Windows start at 00:00 UTC, so the H8 fold is (day, hour-of-day UTC). Splits are
calendar blocks; a window belongs to a block only if it lies wholly inside it,
so windows straddling a boundary are dropped and no two blocks share a time
step. Windows with any missing value are dropped (nothing is interpolated
except in the I5 control, whose whole point is the interpolation).

Outputs, under ``data/v2/<product>/``:
  ``<site>_hourly.npz``        raw hourly speeds (or 5-min MW for Energinet)
  ``<site>_<setting>.npz``     X (N,h,w) in [0,1], y, idx_train/val/test, t_start
  ``<site>_<setting>.json``    manifest: provenance, site check, split, counts,
                               and the matching ``run_v2.py`` arguments

Usage (CPU only; downloads are cached under ``data/v2/cache`` and resume)::

    PYTHONPATH=src python -m ship_ess.engine_a.data.build_v2 check-sites
    PYTHONPATH=src python -m ship_ess.engine_a.data.build_v2 era5 --sites S1 S2 --settings H8 H24 I5
    PYTHONPATH=src python -m ship_ess.engine_a.data.build_v2 ecmwf_ifs --settings H8
    PYTHONPATH=src python -m ship_ess.engine_a.data.build_v2 energinet
"""
import argparse
import datetime as _dt
import json
import os
import subprocess

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ship_ess import config
from ship_ess.engine_a.data import energinet as EN
from ship_ess.engine_a.data import openmeteo as OM
from ship_ess.engine_a.data.dataset import (
    LABEL_BLOCK_HOURS, block_steps_for, label_blocks, label_composition, label_window,
)
from ship_ess.engine_a.data.power_curve import power_from_speed
from ship_ess.engine_a.data.sites import SITES, check_site

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
OUT_ROOT = os.path.join(ROOT, "data", "v2")
CACHE = os.path.join(OUT_ROOT, "cache")

SETTINGS = {
    "H8":  dict(dt_hours=1.0,      h=8,  w=24, stride=24,  source="hourly"),
    "H24": dict(dt_hours=1.0,      h=24, w=24, stride=24,  source="hourly"),
    "I5":  dict(dt_hours=1 / 12,   h=24, w=24, stride=288, source="interp5"),
    "M5":  dict(dt_hours=1 / 12,   h=24, w=24, stride=288, source="measured5"),
}

# Calendar blocks [lo, hi) per product. Proposals; recorded in every manifest.
SPLITS = {
    "era5":      {"years": (1994, 2023), "train": ("1994-01-01", "2016-01-01"),
                  "val": ("2016-01-01", "2019-01-01"), "test": ("2019-01-01", "2024-01-01")},
    # IFS is a held-out product: ERA5-trained models are tested on it (no train block).
    "ecmwf_ifs": {"years": (2017, 2023), "train": None,
                  "val": ("2017-01-01", "2019-01-01"), "test": ("2019-01-01", "2024-01-01")},
    "cerra":     {"years": (1994, 2020), "train": ("1994-01-01", "2016-01-01"),
                  "val": ("2016-01-01", "2019-01-01"), "test": ("2019-01-01", "2021-01-01")},
    "energinet": {"years": (2015, 2025), "train": ("2015-01-01", "2022-01-01"),
                  "val": ("2022-01-01", "2023-01-01"), "test": ("2023-01-01", "2026-01-01")},
}
CERRA_SITES = ("S5", "S6", "S7")
HUB_VAR = "wind_speed_100m"

ERA5_LICENCE = ("Contains modified Copernicus Climate Change Service information. Neither the "
                "European Commission nor ECMWF is responsible for any use of the Copernicus "
                "information or data it contains.")


def speed_to_cf(speed):
    """Generic hub-height curve (config cut-in/rated/cut-out) -> capacity factor.

    NaN stays NaN: ``power_from_speed`` alone maps NaN to 0 kW, which would turn
    a missing hour into a 'low generation' sample.
    """
    v = np.asarray(speed, dtype=float)
    cf = power_from_speed(np.nan_to_num(v, nan=0.0), 1.0, config.EA_V_CUT_IN,
                          config.EA_V_RATED, config.EA_V_CUT_OUT)
    cf = np.clip(cf, 0.0, 1.0)
    cf[np.isnan(v)] = np.nan
    return cf


def interp_to_5min(hourly_cf, hourly_time):
    """I5 control: linear hourly -> 5-min, same as the earlier pipeline (``to_5min``)."""
    if np.isnan(hourly_cf).any():
        raise ValueError("I5 needs a gap-free hourly series")
    x5 = OM.to_5min(hourly_cf)
    t5 = hourly_time[0].astype("datetime64[m]") + np.arange(len(x5)) * np.timedelta64(5, "m")
    return x5, t5


def make_windows(values, times, window, stride, h, w, blocks, dt_hours=None,
                 exclude=None):
    """Slide windows, drop gaps, excluded samples and boundary straddlers, fold,
    label, split.

    ``blocks`` maps split name -> (lo, hi) date strings or None. ``exclude`` is
    an optional boolean mask over samples (e.g. commissioning months); windows
    touching it are dropped and counted separately. Labels: ``y_blocks`` (N, B)
    holds the event class of each 48-h block, ``y`` (N, 5) their composition
    (one-hot when B = 1) and ``y_window`` the old whole-window rule, kept for
    reference. Returns a dict with X (N,h,w) float32, labels, idx_<split>,
    t_start (datetime64[m]) and counts.
    """
    if window != h * w:
        raise ValueError(f"window {window} != h*w {h * w}")
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        raise ValueError("series shorter than one window")
    if dt_hours is None:
        dt_hours = float((times[1] - times[0]) / np.timedelta64(1, "m")) / 60.0
    bsteps = min(block_steps_for(dt_hours), window)
    starts = np.arange(0, len(values) - window + 1, stride)
    seg = sliding_window_view(values, window)[starts]
    t_start = times[starts].astype("datetime64[m]")
    t_last = times[starts + window - 1].astype("datetime64[m]")
    gap = np.isnan(seg).any(axis=1)
    if exclude is not None:
        excl = sliding_window_view(np.asarray(exclude, dtype=bool), window)[starts].any(axis=1)
    else:
        excl = np.zeros(len(starts), dtype=bool)

    split_of = np.full(len(starts), -1)
    names = ["train", "val", "test"]
    for k, name in enumerate(names):
        b = blocks.get(name)
        if b is None:
            continue
        lo, hi = (np.datetime64(b[0], "m"), np.datetime64(b[1], "m"))
        split_of[(t_start >= lo) & (t_last < hi)] = k
    keep = ~gap & ~excl & (split_of >= 0)

    Xflat = seg[keep].astype(np.float32)
    nb = window // bsteps
    yb = np.array([label_blocks(p, bsteps) for p in Xflat], dtype=np.int64).reshape(-1, nb)
    y = np.array([label_composition(b) for b in yb],
                 dtype=np.float32).reshape(-1, config.EA_N_EVENTS)
    yw = np.array([label_window(p) for p in Xflat], dtype=np.int64)
    s = split_of[keep]
    out = {"X": Xflat.reshape(-1, h, w), "y": y, "y_blocks": yb, "y_window": yw,
           "t_start": t_start[keep]}
    counts = {}
    for k, name in enumerate(names):
        idx = np.flatnonzero(s == k)
        out[f"idx_{name}"] = idx
        counts[name] = {
            "n": int(len(idx)),
            "block_label_counts": np.bincount(yb[idx].ravel(),
                                              minlength=config.EA_N_EVENTS).tolist(),
            "window_label_counts": np.bincount(yw[idx], minlength=config.EA_N_EVENTS).tolist()}
    out["counts"] = counts
    out["labels"] = {"block_hours": bsteps * dt_hours, "blocks_per_window": int(yb.shape[1]),
                     "y": "fraction of blocks per class (steady, +ramp, -ramp, high var, low gen)"}
    in_split = split_of >= 0
    out["dropped"] = {"gap": int((gap & in_split).sum()),
                      "excluded": int((excl & ~gap & in_split).sum()),
                      "outside_or_straddling": int((~in_split).sum())}
    return out


def _git_rev():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def _save(product, site_id, setting, win, meta, out_root=OUT_ROOT):
    d = os.path.join(out_root, product)
    os.makedirs(d, exist_ok=True)
    npz = os.path.join(d, f"{site_id}_{setting}.npz")
    np.savez_compressed(npz, X=win["X"], y=win["y"], y_blocks=win["y_blocks"],
                        y_window=win["y_window"], t_start=win["t_start"],
                        idx_train=win["idx_train"], idx_val=win["idx_val"],
                        idx_test=win["idx_test"])
    cfg = SETTINGS[setting]
    meta = dict(meta)
    meta.update({
        "setting": setting, "window": cfg["h"] * cfg["w"], "h": cfg["h"], "w": cfg["w"],
        "dt_hours": cfg["dt_hours"], "stride_steps": cfg["stride"],
        "counts": win["counts"], "dropped": win["dropped"], "labels": win["labels"],
        "npz": os.path.relpath(npz, ROOT),
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "code_rev": _git_rev(),
        "run_v2_args": (f"--data {os.path.relpath(npz, ROOT)} --site {site_id} --setting {setting} "
                        f"--h {cfg['h']} --w {cfg['w']} --dt-hours {cfg['dt_hours']:.6g} "
                        f"--stride {cfg['stride']}"
                        + (" --source-dt-hours 1" if setting == "I5" else "")),
    })
    with open(os.path.join(d, f"{site_id}_{setting}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def build_reanalysis(product, site_ids, settings, fetch_fn=None, out_root=OUT_ROOT,
                     cache_dir=CACHE, years=None):
    """Build H8/H24/I5 for reanalysis/analysis products. Returns list of manifests."""
    if product not in OM.PRODUCTS:
        raise ValueError(f"unknown product {product!r}")
    sp = SPLITS[product]
    y0, y1 = years or sp["years"]
    blocks = {k: sp[k] for k in ("train", "val", "test")}
    manifests = []
    for sid in site_ids:
        site = SITES[sid]
        hourly = OM.fetch_hourly_v2(site.lat, site.lon, range(y0, y1 + 1),
                                    os.path.join(cache_dir, "openmeteo"), model=product,
                                    fetch_fn=fetch_fn)
        d = os.path.join(out_root, product)
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, f"{sid}_hourly.npz"), time=hourly["time"],
                            **{v: hourly[v].astype(np.float32) for v in OM.V2_VARIABLES})
        chk = check_site(site, hourly)
        cf = speed_to_cf(hourly[HUB_VAR])
        base = {
            "site": site.to_dict(), "product": product,
            "source": OM.PRODUCTS[product], "endpoint": OM.ARCHIVE_V1_URL,
            "variable": HUB_VAR, "years": [y0, y1], "split_blocks": blocks,
            "site_check": chk, "n_missing_hours": hourly["n_missing"],
            "power_curve": {"type": "generic piecewise cubic, normalized",
                            "v_cut_in": config.EA_V_CUT_IN, "v_rated": config.EA_V_RATED,
                            "v_cut_out": config.EA_V_CUT_OUT},
            "licence": ERA5_LICENCE if product in ("era5", "cerra") else
                       "ECMWF open data (CC BY 4.0) via Open-Meteo",
        }
        for st in settings:
            cfg = SETTINGS[st]
            if cfg["source"] == "hourly":
                vals, t = cf, hourly["time"]
            elif cfg["source"] == "interp5":
                vals, t = interp_to_5min(cf, hourly["time"])
            else:
                raise ValueError(f"setting {st} is not built from {product}")
            win = make_windows(vals, t, cfg["h"] * cfg["w"], cfg["stride"], cfg["h"], cfg["w"],
                               blocks, dt_hours=cfg["dt_hours"])
            manifests.append(_save(product, sid, st, win, base, out_root))
    return manifests


def build_energinet(areas=EN.AREAS, norm="annual_q999", capacity_mw=None, fetch_fn=None,
                    out_root=OUT_ROOT, cache_dir=CACHE, years=None, exclude_munis=(),
                    capacity_fetch_fn=None, drop_commissioning=True):
    """Build M5 for DK1/DK2 measured offshore wind. Returns list of manifests.

    Outputs go to ``data/v2/energinet/<norm>/`` so normalizations coexist.
    ``norm="capacity_monthly"`` reads Energinet's CapacityPerMunicipality table
    (rows with 0 turbines ignored; ``exclude_munis`` drops whole municipalities).
    """
    sp = SPLITS["energinet"]
    y0, y1 = years or sp["years"]
    blocks = {k: sp[k] for k in ("train", "val", "test")}
    raw = EN.fetch_energinet(y0, y1, os.path.join(cache_dir, "energinet"), areas=areas,
                             fetch_fn=fetch_fn)
    d = os.path.join(out_root, "energinet")
    os.makedirs(d, exist_ok=True)
    # The booked-capacity table is used for both normalizations: it sets the
    # scale for "capacity_monthly" and, for every method, the commissioning
    # months that are dropped, so the two normalizations see the same windows.
    recs = EN.fetch_capacity_table(os.path.join(cache_dir, "energinet"),
                                   fetch_fn=capacity_fetch_fn)
    booked, cap_parts = EN.area_capacity_monthly(recs, exclude_munis=exclude_munis)
    if norm == "capacity_monthly":
        capacity_mw = booked
    else:
        cap_parts = None
    manifests = []
    for a in areas:
        np.savez_compressed(os.path.join(d, f"{a}_5min.npz"), time=raw["time"],
                            mw=raw[a].astype(np.float32))
        flagged = (EN.commissioning_months(raw["time"], raw[a], booked.get(a, {}))
                   if drop_commissioning and booked.get(a) else [])
        months = raw["time"].astype("datetime64[M]").astype(str)
        exclude = np.isin(months, flagged)
        cf, scales = EN.normalize(raw[a], raw["time"], method=norm,
                                  capacity_mw=(capacity_mw or {}).get(a))
        cfg = SETTINGS["M5"]
        win = make_windows(cf, raw["time"], cfg["h"] * cfg["w"], cfg["stride"], cfg["h"],
                           cfg["w"], blocks, dt_hours=cfg["dt_hours"], exclude=exclude)
        if cap_parts is not None:
            pa = cap_parts.get(a, {})
            ks = sorted(pa)
            scales["by_municipality_at_changes"] = {
                k: pa[k] for i, k in enumerate(ks) if i == 0 or pa[k] != pa[ks[i - 1]]}
            scales["source"] = EN.CAPACITY_DATASET
            scales["excluded_municipalities"] = [int(m) for m in exclude_munis]
        base = {
            "site": {"sid": a, "region": "Denmark offshore, price area " + a},
            "product": "energinet", "source": EN.SOURCE, "dataset": EN.DATASET,
            "variable": "OffshoreWindPower (MW), aggregate of all offshore farms in the area",
            "years": [y0, y1], "split_blocks": blocks,
            "normalization": {"method": norm, "scale_mw_per_year": scales},
            "commissioning_exclusion": {
                "applied": bool(drop_commissioning), "months": flagged,
                "rule": "after a booked capacity increase > 5%, months until the monthly "
                        "peak output first reaches 0.85 x booked capacity"},
            "n_missing_steps": int(np.isnan(raw[a]).sum()),
            "licence": "Energi Data Service data, CC BY 4.0 (confirm on the dataset page)",
        }
        manifests.append(_save(os.path.join("energinet", norm), a, "M5", win, base, out_root))
    return manifests


def check_sites(site_ids=tuple(SITES), fetch_fn=None, model="era5"):
    """One small request per site: report grid snap and DEM elevation."""
    fetch = fetch_fn or OM._http_fetch_v2
    res = {}
    for sid in site_ids:
        s = SITES[sid]
        p = fetch(s.lat, s.lon, "2020-01-01", "2020-01-01", [HUB_VAR], model)
        meta = OM.parse_hourly(p, [HUB_VAR], "2020-01-01", "2020-01-01")
        res[sid] = check_site(s, meta)
    return res


def _summary(m):
    c = m["counts"]
    return (f"{m['product']:>9} {m['site']['sid']:>4} {m['setting']:>3}  "
            f"train {c['train']['n']:>6}  val {c['val']['n']:>5}  test {c['test']['n']:>5}  "
            f"dropped {m['dropped']}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Phase 1 data builder (data v2)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-sites")
    for prod in OM.PRODUCTS:
        q = sub.add_parser(prod)
        default_sites = list(CERRA_SITES) if prod == "cerra" else list(SITES)
        q.add_argument("--sites", nargs="+", default=default_sites, choices=list(SITES))
        q.add_argument("--settings", nargs="+", default=["H8", "H24"] + (["I5"] if prod == "era5" else []),
                       choices=["H8", "H24", "I5"])
        q.add_argument("--years", type=int, nargs=2, default=None)
    q = sub.add_parser("energinet")
    q.add_argument("--areas", nargs="+", default=list(EN.AREAS), choices=list(EN.AREAS))
    q.add_argument("--norm", default="annual_q999",
                   choices=("annual_q999", "capacity", "capacity_monthly"))
    q.add_argument("--exclude-munis", type=int, nargs="*", default=[],
                   help="municipality codes to drop from the capacity table")
    q.add_argument("--capacity-json", default=None,
                   help='JSON {"DK1": {"2015": MW, ...}, "DK2": {...}} for --norm capacity')
    q.add_argument("--keep-commissioning", action="store_true",
                   help="keep windows in commissioning months (default: drop them)")
    q.add_argument("--years", type=int, nargs=2, default=None)
    a = p.parse_args(argv)

    if a.cmd == "check-sites":
        print(json.dumps(check_sites(), indent=2))
        return
    if a.cmd == "energinet":
        cap = None
        if a.capacity_json:
            with open(a.capacity_json) as f:
                cap = {k: {int(y): v for y, v in d.items()} for k, d in json.load(f).items()}
        ms = build_energinet(areas=a.areas, norm=a.norm, capacity_mw=cap,
                             years=tuple(a.years) if a.years else None,
                             exclude_munis=a.exclude_munis,
                             drop_commissioning=not a.keep_commissioning)
    else:
        ms = build_reanalysis(a.cmd, a.sites, a.settings,
                              years=tuple(a.years) if a.years else None)
    for m in ms:
        print(_summary(m))


if __name__ == "__main__":
    main()
