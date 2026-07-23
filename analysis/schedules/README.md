# Schedule figures

`plot_paper_figures.py` reads the released CSVs in `data/` and recreates the
four schedule panels used by the paper:

```bash
python plot_paper_figures.py
```

The script never accesses TensorBoard or checkpoints. The CSVs preserve the
real measured validation losses and learning rates.

After rerunning all eight schedule modes, recreate the released CSVs directly
from the new repository's event files with:

```bash
python export_from_tensorboard.py
python plot_paper_figures.py
```

By default the exporter reads `../../outputs/schedules/<mode>/tensorboard`.
Use `--outputs-root` when the launchers were given a custom `OUTPUT_ROOT`.
