# Run inventory and selection

This note records why the packaged figures use 12 particular runs even though
the workspace contains many more MuonH/MuonWD/Hyperball experiments.
Source-run directory names in this release are anonymous aliases; when
re-exporting from private TensorBoard logs, place the runs under these names.

## Strict same-nominal-LR figure

Selected:

- `tb_logs/muonwd_muonh_identical_lr_power12_16gpu/muonwd-identical-lr0025-power1p2-seed0-steps3040`
- `tb_logs/muonwd_muonh_identical_lr_power12_16gpu/muonh-identical-lr0025-power1p2-seed0-steps3040`

These are the final controlled 16-GPU pair created specifically to remove the
old 0.025-vs-0.030 LR-cap confound. Both use seed 0, world size 16, the same
nonzero initialization, data order, 3040-step horizon, 524,288-token global
batch, and an exactly identical power-1.2 nominal matrix-LR sequence. They
differ only in the MuonWD versus MuonH matrix optimizer behavior. Both expose
complete every-step `angular`, `u_fro_norm`, and `eta_eff_phi` measurements.

The older shared-power runs below remain useful for the broader scheduler
comparison, but they are not used for the strict nominal/effective-LR pair
because their MuonH LR cap is 0.030 rather than 0.025.

## Effective-LR figure

Selected:

- `tb_logs/muon3_efflr_alignstep_native_v2/{muon,muonwd,muonh}-seed0-steps5000`
- `tb_logs/muon3_efflr_power12_8gpu/{muon,muonwd,muonh}-seed0-steps3040`

These are the six targets referenced by
`tb_logs/muon3_efflr_six8_compare/{nonpower,powercool}`. All six have the same
8-GPU topology and 524,288-token global batch, and contain every-step live
`angular`, `u_fro_norm`, and `eta_eff_phi` metrics.

Not selected:

- `muon3_efflr_compare`, `muon3_efflr_alignstep_native`, and the smoke roots are
  superseded setup/logger iterations. `alignstep_native_v2` is the completed,
  retry-deduplicated final native-schedule source.
- `muon3_efflr_power12_16gpu` is a different topology and contains many
  preemption/retry fragments. Comparing it against an 8-GPU native run would
  change both schedule and local-batch topology. The later `six8_compare`
  aggregate explicitly points at the completed 8-GPU reruns used here.
- The large `muonh_*_16gpu_3250` scheduler sweep was deliberately configured,
  per the earlier experiment request, to log only loss and LR. It can compare
  downstream scheduler quality but cannot show the **measured** angular
  effective LR or `eta_eff_phi` requested for this supplement.
- The 10B/43B, nGPT, record-best, and five-way-combined roots change model,
  token horizon, objective, or experiment purpose and are not a controlled
  scheduler-only comparison for this figure.

## Bidirectional-conversion figure

Selected:

- `steps3250/reference_muonwd-seed0-steps3250`
- `steps3250/reference_muonh-seed0-steps3250`
- `steps3250/muonh_matches_muonwd-seed0-steps3250-qaware20`
- `steps3250/muonwd_matches_muonh-seed0-steps3250-closedform`

These are the only full-horizon, controlled reference/candidate quartet with
one solved LR for every `(step, matrix)` and realised-angle verification for all
`3250 x 72` points in both directions.

Not selected:

- `steps100` and `layerwise_alignment_fourway_100` are validation/smoke runs.
- `hyperball_compare*` contains useful Adam/AdamH/Muon/MuonH baselines and
  geometry diagnostics, but it does not perform the per-step, per-matrix
  target-angle inversion that establishes mutual conversion.
- Direct MuonWD-vs-MuonH and aligned five-way plots demonstrate trajectory
  differences, but the full layerwise-alignment quartet is the stricter source:
  it logs the target, solved LR, realised angle, signed/absolute residual, and
  both target/candidate loss trajectories in one controlled experiment.

`data/provenance.csv` is the machine-readable inventory of the 10 selected
runs. It confirms all expected steps, world size 8, event-file counts, source
paths, and raw event byte counts.
