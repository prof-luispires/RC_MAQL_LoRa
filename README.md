# RC-MAQL-LoRa

**Resilient Cooperative Multi-Agent Q-Learning for Adaptive Gateway Selection and Fingerprint Localization in LoRaWAN Networks**

Luis Miguel Pires and Vitor Fialho.

This repository contains the reproducibility package for the manuscript prepared for *Applied Sciences*. The research question is not a new location regressor: it is cooperative, sequential acquisition of distributed receiver evidence for a common frozen estimator, under a modeled application-byte budget. The implementation uses centralized feasible joint-action selection and additive local tables, not decentralized execution. The original paper's experiment manifests and filenames are retained for traceability.

## Quick start (Ubuntu; CPU)

Requirements: Python 3.10+ and pip, NumPy/pandas/SciPy/scikit-learn/matplotlib (see requirements.txt). The supplied results were produced with the exact dependency versions recorded in the historical manifests. Different library versions can alter fitted estimators; the archived learned-policy replay avoids retraining.

1. Obtain the original input from https://doi.org/10.5281/zenodo.1193563 and place it in `data/lorawan_dataset_antwerp.csv`. See [data/README.md](data/README.md). The original dataset is not redistributed.
2. Run:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
sha256sum data/lorawan_dataset_antwerp.csv
```

All 33 unit tests passed in the preparation environment. A test of observational tracing checks that controller behavior remains unchanged.

### Reproduce the new policy-behavior analysis without training

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/conditional_replay.py \
  artifacts/nominal_controller_replay.zip --output results/conditional_replay
python src/manuscript_figures.py --output results/manuscript_figures
```

The snapshot archive contains unchanged trained Q-tables and guard calibration for the five temporal/spatial seeds, and the original nominal per-row acquisition counts, bytes, rounds and proposal counts for the four audited policies. It does not contain original RSSI values, GPS positions or reference errors. The replay verifies 795,540 record–seed–policy outputs against the original predictions. It builds states from the original CSV and frozen partitions, uses dummy errors only because greedy acquisition decisions do not depend on them, and checks all counts before reporting diagnostics. Controller-only batch-one times vary with machine load. The frozen MLP weights were not serialized with these results; this replay is not a full end-to-end inference benchmark. The published timing file remains the original measured diagnostic.

### Regenerate the main scientific campaigns (optional)

These commands retrain the frozen estimator and all tabular agents with five seeds; only use empty output directories. With 20 CPU cores, the launcher uses 5 processes and at most 4 numerical threads per process. They take substantially longer than the archived table replay.

```bash
# Dataset audit and complete-fingerprint benchmark
python src/main.py --data data/lorawan_dataset_antwerp.csv --output results/fingerprints \
 --workers 20 --seeds 42 123 321 777 999 --trees 80 --epochs 30 --bootstrap 500

# Partial-fingerprint estimator and heuristic benchmark
MODE=partial WORKERS=20 bash run_ubuntu.sh --protocols temporal spatial \
 --seeds 42 123 321 777 999 --epochs 30 --bootstrap 1000 \
 --budgets 0 1 2 3 6 --faults nominal drop30 top_gateway --save-predictions \
 --output results/partial

# Main robustness benchmark: temporal/spatial
WORKERS=20 JOBS=5 bash run_ubuntu.sh --stage all --protocols temporal spatial \
 --seeds 42 123 321 777 999 --epochs 30 --rl-epochs 12 --bootstrap 1000 \
 --budgets 1 2 3 6 --byte-cap 48 --focus \
 --faults nominal drop30 top_gateway group_outage drop50 bias_minus6 bias_plus6 noise6 compound \
 --save-predictions --prediction-compact --output results/V07_ROBUST

# Directional hold-outs within Antwerp
WORKERS=20 JOBS=5 bash run_ubuntu.sh --stage all --protocols east west \
 --seeds 42 123 321 777 999 --epochs 30 --rl-epochs 12 --bootstrap 1000 \
 --budgets 1 2 3 6 --byte-cap 48 --focus \
 --faults nominal group_outage drop50 bias_minus6 noise6 compound \
 --save-predictions --prediction-compact --output results/V07_GEOGRAPHIC

# Matched cardinality, all four protocols
WORKERS=20 JOBS=5 bash run_ubuntu.sh --stage all --protocols temporal spatial east west \
 --seeds 42 123 321 777 999 --epochs 30 --rl-epochs 12 --bootstrap 1000 \
 --budgets 1 2 3 6 --fixed-length --focus \
 --faults nominal group_outage drop50 compound --save-predictions --prediction-compact \
 --output results/V07_FIXED

# Structural and guard ablations, 48-byte cap
for DOMAIN in TS GEO; do
  if [ "$DOMAIN" = TS ]; then PROTOCOLS="temporal spatial"; else PROTOCOLS="east west"; fi
  WORKERS=20 JOBS=5 bash run_ubuntu.sh --stage all --protocols $PROTOCOLS \
   --seeds 42 123 321 777 999 --epochs 30 --rl-epochs 12 --bootstrap 1000 \
   --budgets 1 2 3 6 --byte-cap 48 --focus --ablations \
   --faults nominal group_outage drop50 compound --save-predictions --prediction-compact \
   --output "results/V08_ABLATIONS_$DOMAIN"
done

# Structural and guard ablations, matched cardinality
WORKERS=20 JOBS=5 bash run_ubuntu.sh --stage all --protocols temporal spatial \
 --seeds 42 123 321 777 999 --epochs 30 --rl-epochs 12 --bootstrap 1000 \
 --budgets 1 2 3 6 --fixed-length --focus --ablations --faults nominal compound \
 --save-predictions --prediction-compact --output results/V08_ABLATIONS_FIXED
```

The original experiment names are retained in the commands because they identify archived inputs and outputs. Historical audit/estimator and intermediate architecture manifests can be found in the corresponding reference directories. To reproduce full paired statistics, zip each generated campaign folder separately. For example, from the repository root:

```bash
mkdir -p local_archives
for name in V07_ROBUST V07_GEOGRAPHIC V07_FIXED V08_ABLATIONS_TS V08_ABLATIONS_GEO V08_ABLATIONS_FIXED; do
  (cd results && zip -rq "../local_archives/$name.zip" "$name")
done
OPENBLAS_NUM_THREADS=1 python src/stats_v08.py \
 local_archives/V07_ROBUST.zip local_archives/V07_GEOGRAPHIC.zip local_archives/V07_FIXED.zip \
 --output results/robustness_statistics
OPENBLAS_NUM_THREADS=1 python src/stats_v08.py \
 local_archives/V08_ABLATIONS_TS.zip local_archives/V08_ABLATIONS_GEO.zip local_archives/V08_ABLATIONS_FIXED.zip \
 --output results/ablation_statistics
```

The robustness benchmark has 6,670 metric records and 276 paired error contrasts; the ablation suite has 4,400 records and 640 error contrasts. The 2,900 common records are repeat observations, not independent evidence. Seed averages within records precede block resampling and sign randomization, with Holm correction per contrast family. The objective contrasts are secondary, adjusted independently.

## Repository layout

- `src/`: audit, estimation, acquisition and joint TD updates, validation guard, statistical analysis, figure generation and frozen-controller replay.
- `tests/`: 33 unit tests.
- `reference_splits/`: fixed cleaned-row indices, split membership and spatial-block IDs. Directional splits are regenerated deterministically.
- `reference_v02/`, `reference_partial/`, `reference_v03_v04/`, `reference_v05/`, `reference_v06/`: archived evidence and configurations.
- `reference_v07_complete/`, `reference_v08_complete/`: aggregate metrics, paired block sums, inference, audit and manifests. These suffice for reading and regenerating the published summaries; raw row-level error predictions are retained with the original experiment archives, not redistributed here.
- `reference_diagnostics/`: verified stopping and timing diagnostics.
- `artifacts/`: original trained temporal/spatial policy snapshots and minimal nominal replay outputs.
- `data/`: source-data retrieval instructions (data file ignored by Git).

## Evidence and interpretation

At the 48-byte modeled cap and two-query limit, compact VDN reduces nominal explicit-VDN error by 19.96% temporally and 20.05% spatially. Joint VDN improves coordinated IQL in all 16 adaptive ablation cells (9 significant; mean reduction 83.91 m). Frozen mirrored tables preserve fixed-cardinality mean accuracy and remove 18.31 modeled bytes on average. Direct forwarding dominates the selective methods at the measured sparse operating point under the specified ledger. The analytical payload boundary is a design sensitivity, not a physical-network measurement. Timing is controller only.

## Citation, authorship and license

See CITATION.cff and the associated manuscript. Repository URL: https://github.com/prof-luispires/RC_MAQL_LoRa

The authors should confirm the code license before making the repository public. No license was assigned by the preparation process. Input data remain subject to the original source's terms. No author contribution or funding declarations beyond those approved by the authors are inferred.
