#!/usr/bin/env bash
# Rebuild every table and figure from the archived runs (CPU only). Writes into results/.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=${WORKERS:-8}; PY=${PYTHON:-python}; T=results/tables
# diagnosis (Results I) and substitution study (Results II)
$PY experiments/tables_phase2.py --root runs/phase2 --g1d-root runs/exp25 --phase3-root runs/phase3 &
$PY experiments/tables_phase3.py --root runs/phase3 &
$PY experiments/psd_bias_phase3.py --npz-root runs/phase3/grid &
$PY experiments/tables_phase4.py --phase3-root runs/phase3 --phase4-root runs/phase4 &
$PY experiments/ifs_crossproduct.py --npz-root runs/phase3/grid --npz-root runs/phase4/grid &
for j in $(jobs -p); do wait "$j"; done
# decisions (Results IV): main fuel curve, historical windows, second fuel curve
$PY experiments/phase5_decisions.py --npz-root runs/phase3/grid --npz-root runs/phase4/grid --workers "$W" \
    --models V0 V1 V2 V5 V7 V8 V9 V10 V11 V12 V13 B1_sb B2_copula B3_ar
$PY experiments/phase5_decisions.py --npz-root runs/phase4/grid --models B1_hist --csv phase5_runs_b1hist.csv --workers "$W"
$PY experiments/phase5_decisions.py --npz-root runs/phase3/grid --npz-root runs/phase4/grid --workers "$W" \
    --models V0 V1 B1_hist B1_sb B2_copula B3_ar --fuel 0.033 0.273 --csv phase5_runs_fuel2.csv --params-json phase5_params_fuel2.json
$PY experiments/tables_phase5.py --csv $T/phase5_runs.csv --csv $T/phase5_runs_b1hist.csv --records runs/phase3 --records runs/phase4
$PY experiments/reserve_tests_phase5.py
$PY experiments/tables_phase6.py --gan-root runs/phase6 --b1-root runs/phase6_b1 --workers "$W"
$PY experiments/tables_supplement.py
$PY experiments/figs_paper.py --gan-root runs/phase3/grid
$PY experiments/figs_compare.py --gan-root runs/phase3/grid --b1-root runs/phase4/grid
