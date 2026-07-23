# Hyperball May Not Be a Free Lunch

This repository contains the paper source, the exact NanoGPT training programs,
released scalar data, and plotting code for the experiments in **Hyperball May
Not Be a Free Lunch**.

The repository has two reproduction levels:

- **Figure reproduction** needs only Python and the released CSV files. It does
  not require GPUs, checkpoints, TensorBoard event files, or FineWeb10B.
- **Training reproduction** reruns the controlled MuonWD/MuonH experiments on
  the GPT-2-tokenized FineWeb10B stream used by the NanoGPT Track-3 benchmark.

## Experiment map

| Paper panels | Experiment | Training entry point | Released-data plotter |
| --- | --- | --- | --- |
| Fig. 1a-b | Four-source effective-LR reduction | `experiments/effective_lr/run.sh linear {muonwd,muonh}` | `analysis/effective_lr/plot_source_reduction_curves.py` |
| Fig. 2a-d | Constant and constant-then-decay effective LR | `experiments/effective_lr/run.sh {constant,power12} {muonwd,muonh}` | `analysis/alignment/plot_nominal_effective_lr.py` |
| Fig. 3a-d | Bidirectional layerwise LR alignment | `experiments/alignment/run_pipeline.sh` | `analysis/alignment/plot_hyperball_conversion.py` and `plot_alignment_lr_factor.py` |
| Fig. 4a-b | MuonWD, MuonH, MuonH-Z, MuonH-Ours | `experiments/schedules/run.sh {record_muonwd,record_muonh,muonh_z,muonh_ours}` | `analysis/schedules/plot_paper_figures.py` |
| Fig. 4c-d | Muon, MuonH, quadratic and super-exponential schedules | `experiments/schedules/run.sh {official_muon,official_muonh,quadratic,superexp}` | `analysis/schedules/plot_paper_figures.py` |

The exact hyperparameters, seeds, horizons, hardware assumptions, and expected
outputs are listed in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Recreate every paper figure

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-analysis.txt
bash scripts/reproduce_figures.sh
```

The command writes reproducible figures inside the three `analysis/*/figures`
directories. The LaTeX source uses the released PDFs under `Figure/`.

## Prepare FineWeb10B

Training expects the standard Track-3 binary shards under `data/fineweb10B`.
Download the validation shard and all 103 training shards with:

```bash
pip install -r requirements-training.txt
python data/cached_fineweb10B.py 103
```

Each trainer consumes the deterministic binary token stream directly. The
dataset itself is intentionally not stored in Git.

## Run the experiments

Examples:

```bash
# Effective-LR decomposition pair, 16 GPUs in the paper.
bash experiments/effective_lr/run.sh linear muonwd
bash experiments/effective_lr/run.sh linear muonh

# Full 3,250-step bidirectional alignment pipeline, 8 GPUs.
bash experiments/alignment/run_pipeline.sh

# Paper schedule comparisons.
bash experiments/schedules/run.sh record_muonwd
bash experiments/schedules/run.sh record_muonh
bash experiments/schedules/run.sh muonh_z
bash experiments/schedules/run.sh muonh_ours
```

All launchers understand the standard distributed variables `NNODES`,
`NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`, and `GPUS_PER_NODE`. They also accept
the equivalent SiFlow `PET_*` variables. Set `REPRO_DRY_RUN=1` to inspect the
resolved `torchrun` command without requiring GPUs or data:

```bash
REPRO_DRY_RUN=1 bash experiments/effective_lr/run.sh linear muonwd
REPRO_DRY_RUN=1 bash experiments/schedules/run.sh muonh_ours
```

Runtime TensorBoard events and checkpoints are written below `outputs/`, which
is ignored by Git.

## Re-export plotting data after training

The released CSVs make figure reproduction immediate. To rebuild those CSVs
from newly generated TensorBoard logs, run:

```bash
python analysis/effective_lr/tools/export_linear_decomposition.py
python analysis/alignment/tools/export_constant_lr.py
python analysis/alignment/tools/export_identical_lr.py
python analysis/alignment/tools/export_from_tensorboard.py --section alignment
python analysis/alignment/tools/derive_alignment_lr_factor.py
python analysis/schedules/export_from_tensorboard.py
bash scripts/reproduce_figures.sh
```

All exporters default to the repository-relative locations created by the
launchers.

## Provenance

The trainers descend from the simplified optimization track in
[KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt).
The repository preserves the source snapshots actually used for the paper,
including the MuonH implementation associated with upstream PR #343 and the
schedule comparison associated with PR #345. Released CSVs retain the original
run-selection and event provenance.

## Repository layout

```text
Figure/                 PDFs embedded by the paper
analysis/               CSV-only plotting and export packages
data/                   FineWeb10B downloader; downloaded shards are ignored
docs/                   exact experiment and artifact mapping
experiments/
  effective_lr/         constant, power-1.2, and linear-decomposition runs
  alignment/            reference runs, target export, and aligned candidates
  schedules/            baseline and alternative MuonH schedules
sections/               paper body and abstract
scripts/                one-command figure reproduction and smoke checks
```

The upstream NanoGPT-derived code remains under the upstream license in
[LICENSE](LICENSE).
