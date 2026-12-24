"""Phase 1 data builders (data v2): offline tests with fake fetchers."""
import json

import numpy as np
import pytest

from ship_ess.engine_a.data import build_v2 as B
from ship_ess.engine_a.data import energinet as EN
from ship_ess.engine_a.data import openmeteo as OM
from ship_ess.engine_a.data.dataset import label_window
from ship_ess.engine_a.data.sites import SITES, check_site, on_grid


# ---------------------------------------------------------------- sites
def test_all_sites_on_era5_grid():
    assert len(SITES) == 8
    for s in SITES.values():
        assert on_grid(s.lat, s.lon), s.sid


def test_check_site_flags_land_and_large_snap():
    s = SITES["S1"]
    assert check_site(s, {"grid_lat": 25.0, "grid_lon": 58.0, "elevation": 0.0})["ok"]
    assert not check_site(s, {"grid_lat": 25.0, "grid_lon": 58.0, "elevation": 12.0})["ok"]
    assert not check_site(s, {"grid_lat": 25.3, "grid_lon": 58.0, "elevation": 0.0})["ok"]


# ---------------------------------------------------------------- Open-Meteo v2
def _fake_om(lat, lon, start, end, variables, model, drop=()):
    t0 = np.datetime64(f"{start}T00", "h")
    t1 = np.datetime64(f"{end}T23", "h")
    t = np.arange(t0, t1 + 1, dtype="datetime64[h]")
    k = np.arange(len(t))
    hourly = {"time": [str(x) for x in t]}
    for i, v in enumerate(variables):
        vals = (8 + 4 * np.sin(2 * np.pi * k / 24 + i) + (lat % 3)).round(3).tolist()
        for j in drop:
            vals[j] = None
        hourly[v] = vals
    return {"latitude": lat, "longitude": lon, "elevation": 0.0, "hourly": hourly}


def test_parse_hourly_keeps_gaps_as_nan():
    p = _fake_om(25, 58, "2020-01-01", "2020-01-02", ["wind_speed_100m"], "era5", drop=(5,))
    out = OM.parse_hourly(p, ["wind_speed_100m"], "2020-01-01", "2020-01-02")
    assert len(out["time"]) == 48
    assert np.isnan(out["wind_speed_100m"][5])
    assert out["n_missing"]["wind_speed_100m"] == 1


def test_parse_hourly_places_short_response_on_full_grid():
    p = _fake_om(25, 58, "2020-01-01", "2020-01-01", ["wind_speed_100m"], "era5")
    p["hourly"]["time"] = p["hourly"]["time"][:20]
    p["hourly"]["wind_speed_100m"] = p["hourly"]["wind_speed_100m"][:20]
    out = OM.parse_hourly(p, ["wind_speed_100m"], "2020-01-01", "2020-01-01")
    assert np.isnan(out["wind_speed_100m"][20:]).all()


def test_parse_hourly_rejects_out_of_range_times():
    p = _fake_om(25, 58, "2020-01-01", "2020-01-02", ["wind_speed_100m"], "era5")
    with pytest.raises(ValueError):
        OM.parse_hourly(p, ["wind_speed_100m"], "2020-01-02", "2020-01-02")


def test_fetch_hourly_v2_caches_per_year(tmp_path):
    calls = []

    def fake(*a):
        calls.append(a[2])
        return _fake_om(*a)

    out = OM.fetch_hourly_v2(25, 58, [2019, 2020], tmp_path, fetch_fn=fake)
    assert len(out["time"]) == (365 + 366) * 24
    assert np.all(np.diff(out["time"]).astype(int) == 1)
    out2 = OM.fetch_hourly_v2(25, 58, [2019, 2020], tmp_path, fetch_fn=fake)
    assert len(calls) == 2                       # second call fully cached
    np.testing.assert_array_equal(out["wind_speed_100m"], out2["wind_speed_100m"])
    assert out2["grid_lat"] == 25


def test_fetch_hourly_v2_needs_consecutive_years(tmp_path):
    with pytest.raises(ValueError):
        OM.fetch_hourly_v2(25, 58, [2019, 2021], tmp_path, fetch_fn=_fake_om)


# ---------------------------------------------------------------- windows
def test_speed_to_cf_keeps_nan():
    cf = B.speed_to_cf(np.array([np.nan, 0.0, 12.0, 30.0]))
    assert np.isnan(cf[0])
    np.testing.assert_allclose(cf[1:], [0.0, 1.0, 0.0])


def _hourly_series(years=(2018, 2019, 2020)):
    t = np.arange(np.datetime64(f"{years[0]}-01-01T00", "h"),
                  np.datetime64(f"{years[-1] + 1}-01-01T00", "h"), dtype="datetime64[h]")
    rng = np.random.default_rng(0)
    return t, np.clip(rng.random(len(t)), 0, 1)


def test_make_windows_blocks_are_disjoint_in_time():
    t, x = _hourly_series()
    blocks = {"train": ("2018-01-01", "2019-01-01"), "val": ("2019-01-01", "2020-01-01"),
              "test": ("2020-01-01", "2021-01-01")}
    w = B.make_windows(x, t, 192, 24, 8, 24, blocks)
    ts = w["t_start"]
    span = np.timedelta64(191 * 60, "m")
    for a, b in (("train", "val"), ("val", "test")):
        assert (ts[w[f"idx_{a}"]] + span).max() < ts[w[f"idx_{b}"]].min()
    # every window starts at 00 UTC, so rows of the fold are days
    assert np.all(ts.astype("datetime64[h]").astype(int) % 24 == 0)
    n = len(w["y"])
    assert sum(w["counts"][k]["n"] for k in ("train", "val", "test")) == n
    assert w["X"].shape == (n, 8, 24)
    # straddlers dropped: 7 per internal boundary for 8-day windows at 1-day stride
    assert w["dropped"]["outside_or_straddling"] == 7 * 2   # series ends at the test block end


def test_make_windows_drops_gaps_and_folds_in_order():
    t, x = _hourly_series((2020,))
    x = x.copy()
    x[100] = np.nan
    w = B.make_windows(x, t, 192, 24, 8, 24, {"train": ("2020-01-01", "2021-01-01")})
    assert w["dropped"]["gap"] == 5              # windows starting days 0..4 contain hour 100
    k = 10
    s = int((w["t_start"][k] - np.datetime64("2020-01-01T00:00")) / np.timedelta64(1, "h"))
    np.testing.assert_allclose(w["X"][k].ravel(), x[s:s + 192], rtol=1e-6)
    assert w["X"][k][1, 0] == pytest.approx(x[s + 24], rel=1e-6)     # row = day
    assert w["y_window"][k] == label_window(w["X"][k])
    blocks = [label_window(b) for b in w["X"][k].ravel().reshape(4, 48)]   # 48-h blocks
    assert w["y_blocks"][k].tolist() == blocks
    np.testing.assert_allclose(w["y"][k], np.bincount(blocks, minlength=5) / 4)


def test_interp_to_5min_matches_legacy_and_rejects_gaps():
    t, x = _hourly_series((2020,))
    x5, t5 = B.interp_to_5min(x[:48], t[:48])
    np.testing.assert_allclose(x5, OM.to_5min(x[:48]))
    assert (t5[1] - t5[0]) == np.timedelta64(5, "m")
    with pytest.raises(ValueError):
        B.interp_to_5min(np.array([0.1, np.nan, 0.2]), t[:3])


# ---------------------------------------------------------------- end-to-end
def test_build_reanalysis_end_to_end(tmp_path):
    ms = B.build_reanalysis("era5", ["S1"], ["H8", "I5"], fetch_fn=_fake_om,
                            out_root=tmp_path / "v2", cache_dir=tmp_path / "c",
                            years=(2018, 2020))
    assert [m["setting"] for m in ms] == ["H8", "I5"]
    m = ms[0]
    assert "Open-Meteo" in m["source"] and m["site_check"]["ok"]
    assert "--h 8 --w 24" in m["run_v2_args"]
    assert "--source-dt-hours 1" in ms[1]["run_v2_args"]
    z = np.load(tmp_path / "v2" / "era5" / "S1_H8.npz")
    assert z["X"].shape[1:] == (8, 24) and z["X"].dtype == np.float32
    for k in ("idx_train", "idx_val", "idx_test", "y", "t_start"):
        assert k in z.files
    saved = json.loads((tmp_path / "v2" / "era5" / "S1_H8.json").read_text())
    assert saved["counts"] == m["counts"]
    z5 = np.load(tmp_path / "v2" / "era5" / "S1_I5.npz")
    assert z5["X"].shape[1:] == (24, 24)


# ---------------------------------------------------------------- Energinet
def _fake_en(start, end, areas):
    t = np.arange(np.datetime64(start, "m"), np.datetime64(end, "m"), np.timedelta64(5, "m"))
    recs = []
    for i, ti in enumerate(t):
        for j, a in enumerate(areas):
            v = None if (i == 7 and a == "DK1") else 500.0 + 400 * np.sin(i / 50 + j)
            recs.append({"Minutes5UTC": str(ti) + ":00", "PriceArea": a, "OffshoreWindPower": v})
    return recs


def test_energinet_month_parse_and_cache(tmp_path):
    calls = []

    def fake(*a):
        calls.append(a)
        return _fake_en(*a)

    out = EN.fetch_energinet(2020, 2020, tmp_path, fetch_fn=fake, end_month=2)
    assert len(out["time"]) == (31 + 29) * 288
    assert np.all(np.diff(out["time"]) == np.timedelta64(5, "m"))
    assert np.isfinite(out["DK2"]).all()
    # padded request: the record at pad index 7 is the day before the month -> ignored
    assert np.isfinite(out["DK1"]).all()
    EN.fetch_energinet(2020, 2020, tmp_path, fetch_fn=fake, end_month=2)
    assert len(calls) == 2


def test_energinet_parse_marks_missing():
    grid = EN.month_grid(2020, 1)
    recs = [{"Minutes5UTC": "2020-01-01T00:05:00", "PriceArea": "DK1", "OffshoreWindPower": 3.0},
            {"Minutes5UTC": "2020-01-01T00:10:00", "PriceArea": "DK1", "OffshoreWindPower": None},
            {"Minutes5UTC": "2019-12-31T23:55:00", "PriceArea": "DK1", "OffshoreWindPower": 9.0}]
    out = EN.parse_records(recs, ("DK1",), grid)["DK1"]
    assert out[1] == 3.0 and np.isnan(out[0]) and np.isnan(out[2])


def test_energinet_normalize_per_year():
    t = np.arange(np.datetime64("2020-12-31T00:00"), np.datetime64("2021-01-02T00:00"),
                  np.timedelta64(5, "m"))
    mw = np.where(t < np.datetime64("2021-01-01T00:00"), 100.0, 200.0)
    mw[3] = np.nan
    cf, sc = EN.normalize(mw, t)
    assert sc == {2020: 100.0, 2021: 200.0}
    assert np.isnan(cf[3]) and np.nanmax(cf) == 1.0
    cf2, sc2 = EN.normalize(mw, t, method="capacity", capacity_mw={2020: 200, 2021: 400})
    assert np.nanmax(cf2) == 0.5
    with pytest.raises(ValueError):
        EN.normalize(mw, t, method="capacity", capacity_mw={2020: 200})


def test_build_energinet_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setitem(B.SPLITS, "energinet", {
        "years": (2020, 2020), "train": ("2020-01-01", "2020-01-20"),
        "val": ("2020-01-20", "2020-01-26"), "test": ("2020-01-26", "2020-02-01")})
    orig = EN.fetch_energinet
    monkeypatch.setattr(EN, "fetch_energinet",
                        lambda *a, **k: orig(*a, **{**k, "end_month": 1}))
    ms = B.build_energinet(fetch_fn=_fake_en, out_root=tmp_path / "v2", cache_dir=tmp_path / "c",
                           capacity_fetch_fn=lambda: [])     # no network in tests
    assert [m["site"]["sid"] for m in ms] == ["DK1", "DK2"]
    m = ms[0]
    assert m["setting"] == "M5" and m["normalization"]["method"] == "annual_q999"
    assert m["counts"]["train"]["n"] > 0 and m["counts"]["test"]["n"] > 0
    z = np.load(tmp_path / "v2" / "energinet" / "annual_q999" / "DK1_M5.npz")
    assert z["X"].shape[1:] == (24, 24)
    assert float(z["X"].max()) <= 1.0


# ---------------------------------------------------------------- capacity table
_CAP = [
    {"Month": "2016-01-01T00:00:00", "MunicipalityNo": "561", "OffshoreWindCapacity": 369.3, "NumberOffshoreWindGenerators": 171},
    {"Month": "2016-01-01T00:00:00", "MunicipalityNo": "390", "OffshoreWindCapacity": 604.8, "NumberOffshoreWindGenerators": 0},
    {"Month": "2016-01-01T00:00:00", "MunicipalityNo": "360", "OffshoreWindCapacity": 377.5, "NumberOffshoreWindGenerators": 173},
    {"Month": "2016-02-01T00:00:00", "MunicipalityNo": "561", "OffshoreWindCapacity": 776.0, "NumberOffshoreWindGenerators": 220},
    {"Month": "2016-02-01T00:00:00", "MunicipalityNo": "390", "OffshoreWindCapacity": 218.4, "NumberOffshoreWindGenerators": 26},
    {"Month": "2016-02-01T00:00:00", "MunicipalityNo": "360", "OffshoreWindCapacity": 377.5, "NumberOffshoreWindGenerators": 173},
    {"Month": "2016-02-01T00:00:00", "MunicipalityNo": "657", "OffshoreWindCapacity": 168.0, "NumberOffshoreWindGenerators": 20},
]


def test_muni_area_mapping():
    assert EN.muni_area(101) == "DK2" and EN.muni_area(400) == "DK2"
    assert EN.muni_area(561) == "DK1" and EN.muni_area(1) == "DK1"


def test_area_capacity_ignores_zero_turbine_rows_and_exclusions():
    tot, parts = EN.area_capacity_monthly(_CAP)
    assert tot["DK2"]["2016-01"] == 377.5                    # Kriegers Flak with 0 turbines ignored
    assert tot["DK2"]["2016-02"] == pytest.approx(377.5 + 218.4)
    assert tot["DK1"]["2016-02"] == pytest.approx(776.0 + 168.0)
    tot2, _ = EN.area_capacity_monthly(_CAP, exclude_munis=[657])
    assert tot2["DK1"]["2016-02"] == 776.0
    assert parts["DK1"]["2016-02"] == {561: 776.0, 657: 168.0}


def test_capacity_monthly_normalize_backfills_and_carries_forward():
    t = np.array(["2015-12-31T23:55", "2016-01-15T00:00", "2016-02-01T00:00", "2016-05-01T00:00"],
                 dtype="datetime64[m]")
    cap = {"2016-01": 400.0, "2016-02": 800.0}
    cf, info = EN.normalize(np.array([200.0, 200.0, 200.0, 1000.0]), t, method="capacity_monthly",
                            capacity_mw=cap)
    np.testing.assert_allclose(cf, [0.5, 0.5, 0.25, 1.0])
    assert info["backfilled_months"] == ["2015-12"]


def test_build_energinet_capacity_monthly(tmp_path, monkeypatch):
    monkeypatch.setitem(B.SPLITS, "energinet", {
        "years": (2020, 2020), "train": ("2020-01-01", "2020-01-20"),
        "val": ("2020-01-20", "2020-01-26"), "test": ("2020-01-26", "2020-02-01")})
    orig = EN.fetch_energinet
    monkeypatch.setattr(EN, "fetch_energinet", lambda *a, **k: orig(*a, **{**k, "end_month": 1}))
    cap = [dict(r, Month=r["Month"].replace("2016", "2020")) for r in _CAP]
    ms = B.build_energinet(norm="capacity_monthly", fetch_fn=_fake_en, capacity_fetch_fn=lambda: cap,
                           out_root=tmp_path / "v2", cache_dir=tmp_path / "c", exclude_munis=[657])
    m = {x["site"]["sid"]: x for x in ms}
    assert m["DK1"]["normalization"]["scale_mw_per_year"]["excluded_municipalities"] == [657]
    assert m["DK2"]["normalization"]["scale_mw_per_year"]["mw_by_month"]["2020-01"] == 377.5
    assert (tmp_path / "v2" / "energinet" / "capacity_monthly" / "DK1_M5.npz").exists()


# ------------------------------------------------------------------ Phase 1 fixes
def test_one_block_composition_is_one_hot_of_old_label():
    from ship_ess.engine_a.data.dataset import label_blocks, label_composition
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = np.clip(rng.random(576) * rng.random(), 0, 1)
        c = label_composition(label_blocks(p, 576))
        assert c.argmax() == label_window(p) and c.sum() == pytest.approx(1.0)


def test_make_windows_excludes_masked_samples():
    t = np.datetime64("2020-01-01T00:00") + np.arange(24 * 60) * np.timedelta64(1, "h")
    x = np.full(len(t), 0.5)
    excl = np.zeros(len(t), bool)
    excl[24 * 30] = True
    w = B.make_windows(x, t, 192, 24, 8, 24, {"train": ("2020-01-01", "2021-01-01")},
                       exclude=excl)
    assert w["dropped"]["excluded"] == 8 and w["dropped"]["gap"] == 0
    assert w["labels"]["blocks_per_window"] == 4


def test_commissioning_months_flags_booking_before_output():
    months = [f"2019-{m:02d}" for m in range(1, 9)]
    cap = {m: 1000.0 for m in months}
    cap.update({m: 1400.0 for m in months[2:]})                 # booked from 2019-03
    t = np.arange(np.datetime64("2019-01", "m"), np.datetime64("2019-09", "m"),
                  np.timedelta64(5, "m"))
    mon = t.astype("datetime64[M]").astype(str)
    peak = {m: 950.0 for m in months}
    peak.update({"2019-06": 1300.0, "2019-07": 1350.0, "2019-08": 1320.0})
    mw = np.array([peak[m] for m in mon]) * 0.5
    mw[np.unique(mon, return_index=True)[1]] = [peak[m] for m in months]
    assert EN.commissioning_months(t, mw, cap) == ["2019-03", "2019-04", "2019-05"]
    assert EN.commissioning_months(t, mw, {m: 1000.0 for m in months}) == []
