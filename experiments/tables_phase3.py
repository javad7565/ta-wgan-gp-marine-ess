"""Phase 3 results: substitution table, tests and completeness report from the run records.

    python experiments/tables_phase3.py --root <phase3 out> [--out results/tables]

Reads <root>/grid/*/H8/*/seed*.json (+ seed*.learned.json sidecars from learned_metrics.py) and writes
  phase3_subst.tex        body of Table tab:subst (median over sites of per-site seed means, rank),
  phase3_tests.md         pooled log-ratio tests vs V0 and vs V1 (Holm within each reference), win counts,
  phase3_friedman.json    Friedman / Nemenyi mean ranks per metric,
  phase3_runs.csv         every run, paper and code IDs, all scalar metrics,
  phase3_status.md        completeness (missing runs), resumed runs, GPUs.
The tables are partial until all 264 runs are in; phase3_status.md says how partial.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ship_ess.engine_a.results_v2 import (PAPER_ORDER, SUBST_COLUMNS, completeness, friedman_ranks,  # noqa: E402
                                          load_records, subst_latex, summary_table, test_table, tests_markdown)

SITES = [f"S{i}" for i in range(1, 9)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    df = load_records(a.root)
    if not len(df):
        sys.exit(f"no finished records under {a.root}")
    seeds = list(range(a.seeds))
    df = df[df["seed"].isin(seeds)]
    missing = completeness(df, SITES, seeds)
    total = len(PAPER_ORDER) * len(SITES) * len(seeds)

    med, ranks = summary_table(df)
    with open(os.path.join(a.out, "phase3_subst.tex"), "w") as f:
        if missing:
            f.write(f"% PARTIAL: {total - len(missing)} of {total} runs\n")
        f.write(subst_latex(med, ranks))

    t = test_table(df)
    with open(os.path.join(a.out, "phase3_tests.md"), "w") as f:
        f.write(f"# Phase 3 tests ({total - len(missing)} of {total} runs)\n\n"
                "Pooled over (site, seed) pairs present for both models: Wilcoxon on log(model/ref), Holm within each "
                "reference (family vs V0, family vs V1). Wins = sites where the model's seed median is lower.\n")
        f.write(tests_markdown(t))
    t.to_csv(os.path.join(a.out, "phase3_tests.csv"), index=False)

    fr = {m: friedman_ranks(df, m, PAPER_ORDER) for m in SUBST_COLUMNS if m in df.columns}
    with open(os.path.join(a.out, "phase3_friedman.json"), "w") as f:
        json.dump(fr, f, indent=1)

    df.drop(columns=["path"]).sort_values(["variant", "site", "seed"]).to_csv(
        os.path.join(a.out, "phase3_runs.csv"), index=False)

    per_v = df.groupby("variant", observed=False).size()
    with open(os.path.join(a.out, "phase3_status.md"), "w") as f:
        f.write(f"# Phase 3 status: {total - len(missing)} of {total} runs\n\n")
        f.write("| variant | runs | resumed |\n|---|---|---|\n")
        for v in PAPER_ORDER:
            f.write(f"| {v} | {per_v.get(v, 0)} | {int(df[df['variant'] == v]['resumed'].sum())} |\n")
        f.write(f"\nGPUs: {df['gpu'].value_counts().to_dict()}\n")
        f.write(f"\nLearned metrics present: {int(df['disc_score'].notna().sum()) if 'disc_score' in df else 0} runs\n")
        f.write("\nMissing:\n" + ("\n".join(f"- {m}" for m in missing) if missing else "none") + "\n")
    print(f"{total - len(missing)} of {total} runs; wrote {a.out}/phase3_*")


if __name__ == "__main__":
    main()
