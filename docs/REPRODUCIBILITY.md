# Reproducibility guide

## Hardware and software

The released runs used NVIDIA H200 GPUs, Python 3.10, PyTorch
`2.10.0+cu128`, CUDA 12.8, and TensorBoard 2.20. The model and global batch are
kept fixed across paired comparisons. The effective-LR and schedule runs use a
global batch of 524,288 tokens.

The paper uses two hardware layouts:

- 8 GPUs on one node for the original Track-3 profiles and alignment runs.
- 16 GPUs on two 8-GPU nodes for the strict same-LR, linear-decomposition,
  MuonH-Z, and MuonH-Ours runs.

Different compatible GPU layouts can reproduce the algorithms, but timing is
not expected to match.

## Experiment 1: effective learning rate

All arms use seed 0 and 3,040 optimizer steps.

| Protocol | Matrix schedule | MuonWD | MuonH | Validation |
| --- | --- | --- | --- | --- |
| `constant` | constant `0.025` | WD `0.0125` | Hyperball, WD `0` | disabled |
| `power12` | identical `min(0.025, 3.3169534699576625e-6 * (3105-step)^1.2)` | WD `0.0125` | Hyperball, WD `0` | every 125 steps |
| `linear` | `0.18` on step 1 to exactly `0` on step 3,040 | WD `0.0125` | Hyperball, WD `0` | disabled |

The auxiliary AdamW groups, data order, initialization, and momentum are held
fixed within every pair. The `linear` protocol emits the raw `eta`, `alpha`,
weight norm, update norm, and parameter-update cosine used by the four-source
decomposition.

## Experiment 2: layerwise alignment

The alignment experiment contains four 3,250-step, seed-0 runs:

1. MuonWD reference: matrix LR `0.025`, matrix WD `0.05`, cooldown fraction
   `0.7`.
2. MuonH reference: matrix LR `0.018`, no matrix WD, full-horizon linear
   cooldown.
3. MuonH aligned to the MuonWD reference with 20 BF16-aware refinement steps.
4. MuonWD aligned to the MuonH reference with the closed-form inverse LR.

Every step records targets and realized angles for 72 matrices. Released target
tables are included under `experiments/alignment/targets/steps3250` so either
candidate can be rerun without first regenerating the references. The full
pipeline regenerates both references and both target tables before running the
candidates.

## Experiment 3: pretraining schedules

The first comparison uses:

| Mode | Seed | GPUs | Schedule |
| --- | ---: | ---: | --- |
| `record_muonwd` | 0 | 8 | accepted Track-3 MuonWD profile |
| `record_muonh` | 0 | 8 | accepted Track-3 MuonH profile, LR `0.018` |
| `muonh_z` | 1 | 16 | warmup 100, peak `0.03`, power `0.5`, floor `1e-5` |
| `muonh_ours` | 1 | 16 | warmup 100, hold 100, peak `0.03`, power `0.4`, floor `1e-5` |

The second comparison uses seed 0 and 8 GPUs:

| Mode | Schedule |
| --- | --- |
| `official_muon` | official Muon profile |
| `official_muonh` | official MuonH profile |
| `quadratic` | warmup 200 to `0.04`, then quadratic decay to zero at step 3,200 |
| `superexp` | `0.018` to `0.03` warmup, super-exponential middle phase, linear decay to zero at step 3,200 |

All schedule runs finish at step 3,250. Validation is every 125 steps for the
official comparison and every 25 steps for MuonH-Z/MuonH-Ours.

## Released data

The plotting code reads released CSVs, not TensorBoard. This is intentional:
figure reproduction remains lightweight and deterministic, while training
reproduction remains independently auditable through the included trainers.
CSV rows from preempted runs were deduplicated by retaining the latest
wall-time value for each `(tag, step)`.
