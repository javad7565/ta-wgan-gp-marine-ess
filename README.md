# Temporal fidelity of generative wind-power scenarios (WGAN-SD)

Code, processed data and results for the manuscript

> Javad Azarakhsh, Mahmoud Oukati Sadegh, Abdolhossein Mohammadrahimi,
> *Temporal fidelity of generative wind-power scenarios for planning marine microgrids under uncertainty*, 2026.

Many wind-scenario GANs fold a time series into an image and judge it with a two-dimensional discriminator. This repository
diagnoses what that layout misses, compares ten signals (seven candidates and three controls) that could repair it, and measures the effect
on reserve and storage decisions of a marine microgrid. The folded baseline is called **F-WGAN** and the version with an added
one-dimensional sequence discriminator **WGAN-SD**.

## What is where

| Path | Content |
|---|---|
| `src/ship_ess/engine_a/` | models, training, baselines, metrics, decision model, data builders |
| `experiments/` | experiment drivers and the scripts that write every table and figure |
| `results/tables/`, `results/figs/` | per-run results, statistical tests, LaTeX tables and figures of the paper and its supplement |
| `data/v2/**/*.json` | manifests: coordinates, years, splits, power curve, licence |
| `tests/` | unit tests |
| `reproduce.sh` | rebuilds all tables and figures from the archived runs |

The processed arrays and the generated samples (about 0.9 GB) are attached to the release
[v2.0.0](https://github.com/javad7565/ta-wgan-gp-marine-ess/releases/tag/v2.0.0) as four zip files. Unpack them in the repository root, so that `data/v2/` and `runs/` are filled.

## Variant names

The run folders use code IDs. The paper numbers the variants without gaps:

| Paper | V0 (F-WGAN) | V1 (WGAN-SD) | V2 | V3 | V4 | V5 | V6 | V7 | V8 | V9 | V10 | 1-D generator |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Code | V0 | V1 | V2 | V5 | V7 | V8 | V9 | V10 | V11 | V12 | V13 | V14 |

Code IDs V3 (GRU), V4 (Transformer) and V6 are implemented but were not trained on the grid, to bound GPU time. Baselines: `B1_hist` (B1a, historical
windows), `B1_sb` (B1b, block bootstrap), `B2_copula`, `B3_ar`. DDPM and TimeGAN code is included but not used in the paper.

## Install

Python 3.12.

```bash
pip install -r requirements.txt
pip install -e .
pytest
```

## Reproduce the tables and figures (CPU)

```bash
bash reproduce.sh            # needs the data archive; about 1 h with WORKERS=12 (default 8 processes)
git diff --stat results/     # compare with the published files
```

## Train again (GPU)

```bash
python -m ship_ess.engine_a.data.build_v2 --help      # rebuild the data from Open-Meteo and Energinet
python experiments/phase3.py drive --root runs_new/phase3 --seeds 3 --variants V0 V1 V2 V5 V7 V8 V9 V10 V11 V12 V13
python experiments/phase2.py --help                   # diagnosis, sensitivity and short-record runs
python experiments/phase4_cpu.py --out runs_new/phase4
```

The published runs used PyTorch 2.5.1 (CUDA 12.4) on an RTX 3090 and an RTX 4090. Results differ slightly between GPU models; every record
states its device. Some runs were resumed from a checkpoint after a power cut and carry `resumed_after_epochs`.

## Data sources and licences

See [`data/README.md`](data/README.md). The code is under the MIT License; the data keep the terms of their sources.
