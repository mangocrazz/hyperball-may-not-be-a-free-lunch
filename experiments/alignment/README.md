# Bidirectional layerwise LR alignment

The experiment first records the per-step angular displacement of 72 matrices
for MuonWD and MuonH references. It then solves a matrix-specific learning rate
that makes the other optimizer follow the target angular step:

- `muonh_matches_muonwd` uses 20 BF16-aware refinement iterations.
- `muonwd_matches_muonh` uses the closed-form inverse including LR-coupled
  decoupled weight decay.

Run the complete reference/export/candidate chain:

```bash
bash run_pipeline.sh
```

Released 3,250-step target tables are included in `targets/steps3250`. This
allows a candidate to be rerun directly:

```bash
ALIGNMENT_TRAIN_STEPS=3250 \
ALIGNMENT_QUANTIZATION_AWARE=1 \
ALIGNMENT_REFINEMENT_ITERATIONS=20 \
ALIGNMENT_RUN_SUFFIX=qaware20 \
bash run.sh muonh_matches_muonwd
```
