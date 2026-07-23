# Effective-LR experiments

`run.sh` exposes the three controlled protocols used by the paper:

```bash
bash run.sh constant muonwd
bash run.sh constant muonh
bash run.sh power12 muonwd
bash run.sh power12 muonh
bash run.sh linear muonwd
bash run.sh linear muonh
```

The trainer is the exact source snapshot used by the completed runs.
`tb_metrics.py` measures per-step angular displacement and source geometry;
`checkpointing.py` provides atomic distributed resume.
