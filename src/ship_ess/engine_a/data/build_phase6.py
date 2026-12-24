"""Phase 6 sensitivity data (quantified limitations), setting H8, built from the cached hourly ERA5 series.

    PYTHONPATH=src python -m ship_ess.engine_a.data.build_phase6

Three conditions, each its own data root
data/v2/phase6/<cond>/era5/<site>_H8.{npz,json}, so every H8 script runs on it with --data-root unchanged:
  deck  S1, S5  deck-height turbine: 30 m speed from the 10 m speed with a power law, alpha = 0.11 (open sea),
                same generic power curve as H8.
  qm    S5      ERA5 100 m speed quantile-mapped to CERRA 100 m speed (fit on the ERA5 training block, 1994-2015,
                where both products exist; additive correction beyond the fitted range), same curve.
  half  S1, S5  H8 windows unchanged; the training split keeps only windows starting on or after 2005-01-01
                (the last 11 of 22 training years). Validation and test are unchanged.
  y5, y2 S1, S5 short records: as half, keeping only the last 5 (2011-2015) or 2 (2014-2015) training years.
"""
import json
import os

import numpy as np

from ship_ess.engine_a.data import build_v2 as B
from ship_ess.engine_a.data.sites import SITES

ALPHA = 0.11
DECK_M, REF_M = 30.0, 10.0
HALF_FROM = np.datetime64("2005-01-01")
Y5_FROM = np.datetime64("2011-01-01")      # short-record conditions (2026-12-21): last 5 and 2 training years
Y2_FROM = np.datetime64("2014-01-01")
N_Q = 1000
OUT = os.path.join(B.OUT_ROOT, "phase6")


def quantile_map(x, x_fit, y_fit, n_q=N_Q):
    """Empirical quantile mapping x -> y, fitted on (x_fit, y_fit) at n_q levels; additive beyond the range."""
    p = (np.arange(n_q) + 0.5) / n_q
    qx = np.nanquantile(x_fit, p)
    qy = np.nanquantile(y_fit, p)
    out = np.interp(x, qx, qy)
    lo, hi = x < qx[0], x > qx[-1]
    out[lo] = x[lo] + (qy[0] - qx[0])
    out[hi] = x[hi] + (qy[-1] - qx[-1])
    out[np.isnan(x)] = np.nan
    return np.maximum(out, 0.0)


def _hourly(product, sid):
    z = np.load(os.path.join(B.OUT_ROOT, product, f"{sid}_hourly.npz"))
    return {k: z[k] for k in z.files}


def _build(cond, sid, speed, time, extra):
    sp = B.SPLITS["era5"]
    blocks = {k: sp[k] for k in ("train", "val", "test")}
    cfg = B.SETTINGS["H8"]
    cf = B.speed_to_cf(speed)
    win = B.make_windows(cf, time, cfg["h"] * cfg["w"], cfg["stride"], cfg["h"], cfg["w"], blocks,
                         dt_hours=cfg["dt_hours"])
    base = json.load(open(os.path.join(B.OUT_ROOT, "era5", f"{sid}_H8.json")))
    meta = {k: base[k] for k in ("site", "product", "source", "endpoint", "years", "split_blocks", "site_check",
                                 "n_missing_hours", "power_curve", "licence")}
    meta["phase6"] = dict(condition=cond, **extra)
    return win, meta


def build(conds=("deck", "qm", "half", "y5", "y2")):
    out = []
    for sid in ("S1", "S5"):
        e = _hourly("era5", sid)
        if "deck" in conds:
            v = e["wind_speed_10m"].astype(float) * (DECK_M / REF_M) ** ALPHA
            win, meta = _build("deck", sid, v, e["time"],
                               dict(variable="wind_speed_10m", height_m=DECK_M, alpha=ALPHA))
            meta["variable"] = "wind_speed_10m scaled to 30 m"
            out.append(B._save("phase6/deck/era5", sid, "H8", win, meta))
        if "qm" in conds and sid == "S5":
            c = _hourly("cerra", sid)
            t0, t1 = np.datetime64(B.SPLITS["era5"]["train"][0]), np.datetime64(B.SPLITS["era5"]["train"][1])
            fe = (e["time"] >= t0) & (e["time"] < t1)
            fc = (c["time"] >= t0) & (c["time"] < t1)
            x = e["wind_speed_100m"].astype(float)
            v = quantile_map(x, x[fe], c["wind_speed_100m"].astype(float)[fc])
            win, meta = _build("qm", sid, v, e["time"],
                               dict(reference="CERRA wind_speed_100m (Open-Meteo)", fit=["1994-01-01", "2016-01-01"],
                                    n_quantiles=N_Q, mean_speed_before=float(np.nanmean(x)),
                                    mean_speed_after=float(np.nanmean(v)),
                                    q99_before=float(np.nanquantile(x, 0.99)), q99_after=float(np.nanquantile(v, 0.99))))
            meta["variable"] = "wind_speed_100m quantile-mapped to CERRA"
            out.append(B._save("phase6/qm/era5", sid, "H8", win, meta))
        for cond, start in (("half", HALF_FROM), ("y5", Y5_FROM), ("y2", Y2_FROM)):
            if cond not in conds:
                continue
            src = os.path.join(B.OUT_ROOT, "era5", f"{sid}_H8")
            z = dict(np.load(src + ".npz"))
            keep = z["t_start"][z["idx_train"]] >= start
            n0 = len(z["idx_train"])
            z["idx_train"] = z["idx_train"][keep]
            d = os.path.join(OUT, cond, "era5")
            os.makedirs(d, exist_ok=True)
            np.savez_compressed(os.path.join(d, f"{sid}_H8.npz"), **z)
            meta = json.load(open(src + ".json"))
            meta["phase6"] = dict(condition=cond, train_from=str(start), n_train_before=n0,
                                  n_train_after=int(keep.sum()))
            meta["counts"] = dict(meta["counts"], train=int(keep.sum()))
            meta["npz"] = os.path.relpath(os.path.join(d, f"{sid}_H8.npz"), B.ROOT)
            meta["code_rev"] = B._git_rev()
            with open(os.path.join(d, f"{sid}_H8.json"), "w") as f:
                json.dump(meta, f, indent=2)
            out.append(meta)
    return out


if __name__ == "__main__":
    for m in build():
        p6 = m["phase6"]
        print(m["site"]["id"] if isinstance(m["site"], dict) and "id" in m["site"] else m["site"], p6, m["counts"])
