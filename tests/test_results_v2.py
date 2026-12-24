import json
import os

import numpy as np
import pytest

from ship_ess.engine_a import results_v2 as R
from ship_ess.engine_a.stats import paired_dominance, pooled_log_ratio


def test_paired_dominance():
    assert paired_dominance([1, 1, 1], [2, 2, 2]) == 1.0
    assert paired_dominance([3, 1], [2, 2]) == 0.0
    assert paired_dominance([2, 2], [2, 2]) == 0.0


def test_pooled_log_ratio_scale_free_and_wins():
    rng = np.random.default_rng(0)
    b = np.exp(rng.normal(size=24)) * np.repeat([1, 100, 0.01], 8)    # three sites, very different scales
    a = 0.5 * b * np.exp(0.05 * rng.normal(size=24))
    g = np.repeat(["S1", "S2", "S3"], 8)
    r = pooled_log_ratio(a, b, groups=g)
    assert r["n"] == 24 and r["wins"] == 3 and r["sites"] == 3
    assert r["ratio"] == pytest.approx(0.5, rel=0.05)
    assert r["p"] < 1e-4 and r["dominance"] == 1.0
    r2 = pooled_log_ratio(a * 1000, b * 1000, groups=g)                 # invariant to the metric's unit
    assert r2["p"] == pytest.approx(r["p"]) and r2["ratio"] == pytest.approx(r["ratio"])


def test_pooled_log_ratio_drops_bad_pairs():
    r = pooled_log_ratio([1.0, np.nan, 0.0, 2.0], [2.0, 1.0, 1.0, 4.0])
    assert r["n"] == 2 and r["ratio"] == pytest.approx(0.5)
    assert np.isnan(pooled_log_ratio([1.0], [2.0])["p"])
    assert pooled_log_ratio([1.0, 2.0], [1.0, 2.0])["p"] == 1.0


def test_code_paper_map_is_bijective_and_ordered():
    assert len(R.CODE_TO_PAPER) == 11 and sorted(R.PAPER_TO_CODE) == sorted(R.PAPER_ORDER)
    assert R.CODE_TO_PAPER["V5"] == "V3" and R.CODE_TO_PAPER["V7"] == "V4" and R.CODE_TO_PAPER["V13"] == "V10"
    assert "V6" not in R.CODE_TO_PAPER and "V3" not in R.CODE_TO_PAPER   # dropped code variants


def _write(root, site, code, seed, metrics, extra=None, learned=None):
    d = os.path.join(root, "grid", site, "H8", code)
    os.makedirs(d, exist_ok=True)
    rec = {"model": code, "seed": seed, "weight": 1.0, "meta": {"site": site}, "env": {"device_name": "gpu"}}
    if metrics is not None:
        rec["metrics"] = metrics
    rec.update(extra or {})
    with open(os.path.join(d, f"seed{seed}.json"), "w") as f:
        json.dump(rec, f)
    if learned:
        with open(os.path.join(d, f"seed{seed}.learned.json"), "w") as f:
            json.dump(learned, f)


def test_load_tables_and_tests(tmp_path):
    root = str(tmp_path)
    for s_i, site in enumerate(["S1", "S2"]):
        for seed in range(3):
            base = 1.0 + s_i
            _write(root, site, "V0", seed, {"acf_err_48h": base, "psd_2-6h": base})
            _write(root, site, "V1", seed, {"acf_err_48h": base / 2, "psd_2-6h": base * 1.1},
                   learned={"disc_score": 0.1})
            _write(root, site, "V8", seed, {"acf_err_48h": base, "psd_2-6h": base / 4},
                   extra={"resumed_after_epochs": 50})
    _write(root, "S1", "V2", 0, None, extra={"claimed_by": "helper"})      # placeholder: skipped
    df = R.load_records(root)
    assert len(df) == 18 and set(df["variant"].astype(str)) == {"V0", "V1", "V5"}
    assert df[df["variant"] == "V5"]["resumed"].all() and df[df["variant"] == "V1"]["disc_score"].eq(0.1).all()
    assert R.completeness(df, ["S1", "S2"], [0, 1, 2], ["V0", "V1", "V2"]) == [f"V2 {s} s{k}" for s in ("S1", "S2") for k in range(3)]

    med, ranks = R.summary_table(df, ["acf_err_48h", "psd_2-6h"])
    assert list(med.index.astype(str)) == ["V0", "V1", "V5"]
    assert med.loc["V1", "acf_err_48h"] == pytest.approx(0.75) and ranks.loc["V1", "acf_err_48h"] == 1
    tex = R.subst_latex(med, ranks, {k: R.SUBST_COLUMNS[k] for k in ("acf_err_48h", "psd_2-6h")})
    assert r"0.375 (1)$^{\dagger}$" in tex                       # V5 (PSD loss) targets E_2-6h

    t = R.test_table(df, ["acf_err_48h", "psd_2-6h"])
    row = t[(t.variant == "V1") & (t.ref == "V0") & (t.metric == "acf_err_48h")].iloc[0]
    assert row["n"] == 6 and row["ratio"] == pytest.approx(0.5) and row["wins"] == 2
    assert not ((t.variant == "V0") & (t.ref == "V1")).any()
    assert (t["p_holm"] >= t["p"]).all()
    md = R.tests_markdown(t, {k: R.SUBST_COLUMNS[k] for k in ("acf_err_48h", "psd_2-6h")})
    assert "**vs V0**" in md and "**vs V1**" in md


def test_relative_to_v0(tmp_path):
    root = str(tmp_path)
    for site, base in (("S1", 100.0), ("S2", 500.0)):
        for seed in range(2):
            _write(root, site, "V0", seed, {"variogram_score": base})
            _write(root, site, "V1", seed, {"variogram_score": base * 0.99})
            _write(root, site, "V12", seed, {"variogram_score": base * 1.05})
    df = R.load_records(root)
    med, ranks = R.summary_table(df, ["variogram_score"])
    assert med.loc["V0", "variogram_score"] == pytest.approx(0.0)
    assert med.loc["V1", "variogram_score"] == pytest.approx(-1.0)
    assert med.loc["V9", "variogram_score"] == pytest.approx(5.0) and ranks.loc["V1", "variogram_score"] == 1
    tex = R.subst_latex(med, ranks, {"variogram_score": R.SUBST_COLUMNS["variogram_score"]})
    assert "$-$1.00 (1)" in tex and "+5.00 (3)" in tex and "V0 \\fwgan & 0 (2)" in tex
