# Linear-LR effective-learning-rate figures

This directory is a portable plotting package. The `data/` CSV files are the
only inputs required by the plotting scripts; they are deliberately separate
from the TensorBoard event logs.

The paired runs use the same shared nonzero initialization and auxiliary
schedule. Their matrix learning rate is:

```text
eta(step) = 0.18 * (1 - (step - 1) / (3040 - 1)), step = 1,...,3040
```

so the first logged update is 0.18 and the final logged update is exactly zero.

## Re-export from TensorBoard

After both tasks finish, from the repository root run:

```bash
python analysis/effective_lr/tools/export_linear_decomposition.py
```

## Recreate the figures from CSV only

```bash
python analysis/effective_lr/plot_effective_lr_linear.py
python analysis/effective_lr/plot_decomposition.py --optimizer muonwd
python analysis/effective_lr/plot_decomposition.py --optimizer muonh
python analysis/effective_lr/plot_decomposition_recommended.py --optimizer muonwd
python analysis/effective_lr/plot_decomposition_recommended.py --optimizer muonh
python analysis/effective_lr/plot_absolute_term_curves.py --optimizer muonwd --quantity cumulative --log-y
python analysis/effective_lr/plot_absolute_term_curves.py --optimizer muonh --quantity cumulative --log-y
python analysis/effective_lr/plot_source_contribution_curves.py --optimizer muonwd --log-y
python analysis/effective_lr/plot_source_contribution_curves.py --optimizer muonh --log-y
python analysis/effective_lr/plot_source_reduction_curves.py --optimizer muonwd
python analysis/effective_lr/plot_source_reduction_curves.py --optimizer muonh
```

The effective-LR command writes norm and angular effective-LR figures. The
stacked-decomposition and recommended-decomposition commands write the
corresponding C1-C4 views per optimizer; the export command also saves the
finite-difference/cumulative-term CSVs.

The supplied four-term formula assumes constant eta and alpha. In this
experiment eta is intentionally scheduled to zero, so the plot also shows
`sum(C1..C4) + log(eta / eta0)` as a dotted comparison curve. A red dash-dot
curve additionally includes the denominator's finite-difference schedule and
alpha corrections; it is the reconstruction that should track the black curve.
The black curve is computed directly from the definition of `eta_eff`; its
final zero-LR point is mathematically undefined in log space and is therefore
masked.

The `*_recommended` figures use two panels: the upper panel removes the
nominal schedule to expose geometry contributions, while the lower panel shows
the schedule and the full effective-LR decay separately. They also include an
early-step inset and place the legend outside the data region.

The `absolute_terms_*_cumulative_*` figures show one curve per requested term,
using `|C_i|` on the y-axis. The `*_instantaneous_*` variants use `|T_i|` for
per-step influence. Both linear and log-y versions are exported; the log-y
version makes small terms visible when one term dominates.

The `source_contributions_*` figures use the requested four source groups:
external LR schedule (including its eta/alpha denominator corrections),
parameter-update angle (`T1+T4`), parameter norm (`T2`), and update norm (`T3`).
The companion CSV retains signed group contributions and their reconstruction
error relative to the direct effective-LR curve.

The `source_contributions_*_reduction` figures convert each signed cumulative
log-effect `L_j` into an equivalent isolated effective-LR reduction
`100 * (1 - exp(L_j))%`. This puts all four sources on an intuitive percentage
scale; the plotted y-axis is the compact symbol `R_j (%)`. The percentages are
counterfactual per-source effects and therefore do not add; the corresponding
multiplicative effective-LR factors do.
