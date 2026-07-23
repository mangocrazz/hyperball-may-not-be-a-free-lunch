# Pretraining schedule experiments

The launcher exposes the eight runs used in the paper:

```bash
bash run.sh record_muonwd
bash run.sh record_muonh
bash run.sh muonh_z
bash run.sh muonh_ours
bash run.sh official_muon
bash run.sh official_muonh
bash run.sh quadratic
bash run.sh superexp
```

`record_muonwd`, `record_muonh`, `official_muon`, `official_muonh`,
`quadratic`, and `superexp` use one 8-GPU node. `muonh_z` and `muonh_ours`
use two 8-GPU nodes and preserve the 524,288-token global batch.

The `generated/` programs are the immutable source snapshots used by the
completed experiments. The schedule adapters transform those snapshots in
memory so the exact base model, optimizer, and data path stay fixed.
