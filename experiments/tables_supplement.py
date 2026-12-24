"""Supplement tables from the stored test results (no new runs, CPU only).

Reads results/tables/{phase2,phase3,phase4}_tests.csv, phase5_tests.md, phase5_reserve_tests.md and phase5_corr.tex,
and writes
  supp_tests_phase2.tex  all diagnosis tests (Holm within family and over all tests)
  supp_tests_phase3.tex  substitution tests against V0 and V1
  supp_tests_phase4.tex  every baseline against WGAN-SD
  supp_tests_phase5.tex  regret and reserve/firming tests
  phase5_corr_main.tex   the six rows of tab:corr kept in the main text
    python experiments/tables_supplement.py
"""
import re
from pathlib import Path

import pandas as pd

TAB = Path(__file__).resolve().parents[1] / "results" / "tables"

METRIC = {
    "seam_ratio": r"$\rho_{\mathrm{seam}}$", "fold_harmonic_err": "fold-harmonic error", "psd_2-6h": r"$E_{2\text{--}6\,\mathrm{h}}$",
    "psd_<2h": r"$E_{<2\,\mathrm{h}}$", "psd_6-12h": r"$E_{6\text{--}12\,\mathrm{h}}$", "psd_12-24h": r"$E_{12\text{--}24\,\mathrm{h}}$",
    "psd_24-48h": r"$E_{24\text{--}48\,\mathrm{h}}$", "psd_>48h": r"$E_{>48\,\mathrm{h}}$", "lull_w1_h": "lull $W_1$",
    "acf_err_48h": "ACF error", "ramp_w1_1h": "ramp $W_1$ 1 h", "w1": "marginal $W_1$", "variogram_score": "variogram score",
    "disc_score": "disc. score", "vs": "variogram score", "disc": "disc. score", "acf": "ACF error", "psd": r"$E_{2\text{--}6\,\mathrm{h}}$",
    "ramp": "ramp $W_1$ 1 h", "lull": "lull $W_1$",
}
DEC = {"R1": "$R_1$", "R3": "$R_3$", "Ereq95": r"$E^{\mathrm{req}}_{95}$"}
MODEL = {"V0": r"F-WGAN", "B1_hist": "B1a history", "B1_sb": "B1b block bootstrap", "B2_copula": "B2 copula",
         "B3_ar": "B3 seasonal AR", "V1": "WGAN-SD"}


def sg(x: float) -> str:
    return f"{x:+.2f}".replace("-", "$-$")


def p(x: float) -> str:
    x = float(x)
    if x < 1e-3:
        return r"$<$0.001"
    return f"{x:.3f}"


def esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("<", r"$<$").replace(">", r"$>$")


def longtable(cols: str, head: str, rows: list[str]) -> str:
    return "\n".join([r"\begin{longtable}{@{}" + cols + "@{}}", r"\toprule", head + r"\\", r"\midrule", r"\endhead",
                      r"\bottomrule", r"\endfoot"] + rows + [r"\end{longtable}"]) + "\n"


def phase2() -> None:
    d = pd.read_csv(TAB / "phase2_tests.csv")
    d["comparison"] = d["comparison"].str.replace("V14", "1-D").str.replace(" (code V12)", "", regex=False)
    rows = [f"{esc(r.family)} & {esc(r.comparison)} & {METRIC.get(r.metric, esc(r.metric))} & {r.n} & {r.ratio:.2f} & "
            f"{sg(r.cliff)} & {p(r.p)} & {p(r.p_holm)} & {p(r.p_holm_all)} & {r.wins}\\\\" for r in d.itertuples()]
    head = r"Family & Comparison & Metric & $n$ & Ratio & $\delta$ & $p$ & Holm (family) & Holm (all) & Site wins"
    (TAB / "supp_tests_phase2.tex").write_text(longtable("lllrrrrrrl", head, rows))


def phase3() -> None:
    d = pd.read_csv(TAB / "phase3_tests.csv")
    rows = []
    for ref, g in d.groupby("ref", sort=True):
        rows.append(r"\multicolumn{8}{@{}l}{\emph{Against " + ("\\fwgan\\ (V0)" if ref == "V0" else "\\ours\\ (V1)") + r"}}\\")
        for r in g.itertuples():
            t = r"$^{\dagger}$" if str(r.targeted) == "True" else ""
            rows.append(f"{r.variant} & {METRIC.get(r.metric, esc(r.metric))}{t} & {r.n} & {r.ratio:.2f} & {sg(r.dominance)} & "
                        f"{p(r.p)} & {p(r.p_holm)} & {r.wins}/{r.sites}\\\\")
    head = r"Variant & Metric & $n$ & Ratio & $\delta$ & $p$ & Holm & Site wins"
    (TAB / "supp_tests_phase3.tex").write_text(longtable("llrrrrrl", head, rows))


def phase4() -> None:
    d = pd.read_csv(TAB / "phase4_tests.csv")
    rows = [f"{MODEL.get(r.model, esc(r.model))} & {METRIC.get(r.metric, esc(r.metric))} & {r.n} & {r.ratio:.2f} & "
            f"{sg(r.dominance)} & {p(r.p)} & {p(r.p_holm)} & {r.wins}/{r.sites}\\\\" for r in d.itertuples()]
    head = r"Model & Metric & $n$ & Ratio & $\delta$ & $p$ & Holm & Site wins"
    (TAB / "supp_tests_phase4.tex").write_text(longtable("llrrrrrl", head, rows))


def md_tables(path: Path) -> list[list[list[str]]]:
    out, cur = [], []
    for line in path.read_text().splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(re.fullmatch(r"-+", c) for c in cells):
                cur.append(cells)
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def phase5() -> None:
    reg = md_tables(TAB / "phase5_tests.md")[0]
    res = md_tables(TAB / "phase5_reserve_tests.md")[0]
    name = lambda s: MODEL.get(s, esc(s))  # noqa: E731
    rows = [r"\multicolumn{6}{@{}l}{\emph{Sizing regret, first fuel curve (mean over the nine operating cases per run)}}\\"]
    rows += [f"{name(m)} & {name(ref)} & regret & {d.replace("-", "$-$")} & {p(pv)} & {w}\\\\" for m, ref, n, d, pv, w in reg[1:]]
    rows += [r"\addlinespace", r"\multicolumn{6}{@{}l}{\emph{Reserve and firming storage (exploratory, added after the analysis plan, no Holm correction)}}\\"]
    rows += [f"{esc(m)} & {esc(ref)} & {DEC.get(dec, esc(dec))} & {d.replace("-", "$-$")} & {p(pv)} & {w}\\\\" for m, ref, dec, d, pv, w in res[1:]]
    head = r"Model & Reference & Decision & Median difference (pp) & $p$ & Sites lower"
    (TAB / "supp_tests_phase5.tex").write_text(longtable("lllrrl", head, rows))


def corr_main() -> None:
    keep = ("Ramp", "Lull", r"$E_{2\text{--}6", "Marginal", "Capacity-factor", "Coverage")
    lines = (TAB / "phase5_corr.tex").read_text().splitlines()
    out = [ln for ln in lines if not ("&" in ln and "Intrinsic metric" not in ln) or ln.startswith(keep)]
    (TAB / "phase5_corr_main.tex").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    phase2(), phase3(), phase4(), phase5(), corr_main()
