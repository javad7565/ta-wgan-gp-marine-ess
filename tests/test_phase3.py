import importlib.util
import json
import os

import pytest

spec = importlib.util.spec_from_file_location(
    "phase3", os.path.join(os.path.dirname(__file__), "..", "experiments", "phase3.py"))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def _write(root, mult, site, vid, metrics):
    p = P.record_path(os.path.join(root, "tune", f"m{mult:g}"), site, vid, P.TUNE_SEED)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump({"metrics": metrics}, open(p, "w"))


def test_job_counts_and_weights():
    tj = P.tune_jobs("/r")
    assert len(tj) == (11 * 4 + len(P.EXTRA_MULTS)) * 3
    assert {j["weight"] for j in tj if j["variant"] == "V1"} == {0.05, 0.15, 0.5, 1.5, 5.0}
    assert {round(j["weight"], 6) for j in tj if j["variant"] == "V7"} == {0.03, 0.1, 0.3, 1.0, 3.0}
    assert {j["weight"] for j in tj if j["variant"] == "V2"} == {0.05, 0.15, 0.5, 1.5}
    g = P.grid_jobs("/r", list(P.VARIANTS), range(5), {})
    assert len(g) == 14 * 8 * 5 and g[0]["seed"] == 0 and g[-1]["seed"] == 4
    assert all(j["eval_split"] == "test" for j in g) and all(j["eval_split"] == "val" for j in tj)
    assert P.TUNE_SEED not in range(5)


def test_select_weights(tmp_path):
    root = str(tmp_path)
    for vid in P.weighted_variants():
        for s in P.TUNE_SITES:
            for m in P.tune_mults(vid):
                # V7 best at the largest weight, everything else best at the default
                best = 3.0 if vid == "V7" else 1.0
                err = abs(P.np.log(m / best)) + 0.01
                _write(root, m, s, vid, {k: err for k in P.SELECT_METRICS})
    res = P.select_weights(root)
    assert res["V1"]["weight"] == pytest.approx(0.5) and not res["V1"]["edge"]
    assert set(res["V1"]["mean_rank"]) == {"0.1", "0.3", "1", "3", "10"}
    assert res["V7"]["weight"] == pytest.approx(3.0) and res["V7"]["edge"]   # top of 0.03..3
    assert res["V7"]["sites"] == list(P.TUNE_SITES)


def test_select_weights_missing_site_and_ties(tmp_path):
    root = str(tmp_path)
    for m in P.TUNE_MULTS:                      # only S1 complete; all weights tie
        _write(root, m, "S1", "V2", {k: 1.0 for k in P.SELECT_METRICS})
    res = P.select_weights(root)
    assert res["V2"]["sites"] == ["S1"] and res["V2"]["mult"] == 1.0   # tie -> default
    assert res["V3"]["mult"] == 1.0 and res["V3"]["sites"] == []


def test_cuda_blocking_sync_is_safe_without_gpu():
    from ship_ess.engine_a.repro import cuda_blocking_sync
    assert cuda_blocking_sync() in (True, False)


def test_extended_range_moves_edge_and_stale_grid_record(tmp_path):
    root = str(tmp_path)
    for s in P.TUNE_SITES:                      # V1 best at 3x within 0.1..10 -> no longer an edge pick
        for m in P.tune_mults("V1"):
            _write(root, m, s, "V1", {k: abs(P.np.log(m / 3.0)) + 0.01 for k in P.SELECT_METRICS})
    r = P.select_weights(root)["V1"]
    assert r["mult"] == 3.0 and not r["edge"]
    # a grid record written with another weight is not "done" and is reported as stale
    job = P.grid_jobs(root, ["V1"], [0], {"V1": 5.0}, sites=["S1"])[0]
    p = P.record_path(job["out"], "S1", "V1", 0)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump({"weight": 1.5}, open(p, "w"))
    assert not P.job_done(job) and P.stale_weight(job) == 1.5
    json.dump({"weight": 5.0}, open(p, "w"))
    assert P.job_done(job) and P.stale_weight(job) is None
    assert P.job_done(P.grid_jobs(root, ["V0"], [0], {}, sites=["S1"])[0]) is False
