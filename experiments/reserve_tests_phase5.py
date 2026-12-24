"""Paired tests on the reserve and firming-storage errors of Phase 5 (decisions D1 and D2).

Reads the per-run decision CSVs and writes tables/phase5_reserve_tests.md. CPU only, no new runs:
    python experiments/reserve_tests_phase5.py
Added on 2026-12-22, after the analysis plan: exploratory, without Holm correction.
"""
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

TAB = Path(__file__).resolve().parents[1] / "results" / "tables"
COLS = {"d2_relerr_1h": "R1", "d2_relerr_3h": "R3", "d1_relerr_phi0.5": "Ereq95"}
# code ID -> paper name (see engine_a/results_v2.py)
NAMES = {"V0": "F-WGAN (V0)", "V1": "WGAN-SD (V1)", "V2": "TCN (V2)", "B1_hist": "History (B1a)"}
PAIRS = [("V1", "V0"), ("V2", "V0"), ("B1_hist", "V0"), ("V1", "B1_hist")]


def main() -> None:
    d = pd.concat([pd.read_csv(TAB / "phase5_runs.csv"), pd.read_csv(TAB / "phase5_runs_b1hist.csv")])
    # D1 and D2 do not depend on the load or the penetration level, so the mean over cases is the run value
    s = d.groupby(["model", "site", "seed"])[list(COLS)].mean().rename(columns=COLS) * 100
    e = s.abs()
    out = ["# Reserve and firming-storage errors (Phase 5)", "",
           "Exploratory tests added on 2026-12-22 (not in the analysis plan, no Holm correction). Wilcoxon signed-rank on the",
           "difference of absolute relative errors, paired over (site, seed), n = 24.", "",
           "| model | ref | decision | median diff (pp) | p | sites lower |", "|---|---|---|---|---|---|"]
    for a, b in PAIRS:
        for c in COLS.values():
            x, y = e.loc[a][c].align(e.loc[b][c], join="inner")
            assert len(x) == 24, (a, b, len(x))
            wins = int((x.groupby("site").median() < y.groupby("site").median()).sum())
            out.append(f"| {NAMES[a]} | {NAMES[b]} | {c} | {(x - y).median():+.2f} | {wilcoxon(x - y).pvalue:.4f} | {wins}/8 |")
    out += ["", "Median over sites of the per-site mean absolute error (%):", "",
            "| model | " + " | ".join(COLS.values()) + " |", "|---|---|---|---|"]
    med = e.groupby(["model", "site"]).mean().groupby("model").median()
    out += [f"| {n} | " + " | ".join(f"{med.loc[m, c]:.1f}" for c in COLS.values()) + " |" for m, n in NAMES.items()]
    for c in COLS.values():
        t = s[c].groupby(["site", "model"]).mean().unstack()[list(NAMES)]
        out += ["", f"Signed error of {c} by site (%, mean over seeds; negative = too small):", "",
                "| site | " + " | ".join(NAMES.values()) + " |", "|---|---|---|---|---|"]
        out += [f"| {i} | " + " | ".join(f"{v:+.1f}" for v in r) + " |" for i, r in zip(t.index, t.values)]
    (TAB / "phase5_reserve_tests.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
