# oscillation_intervention

Halve the learning rate for a step (or `hold` steps) at a chosen step of
edge-of-stability GD and watch the sharpness oscillation respond. One folder per
task, as in `master_eq`, but no scouts. Each notebook holds its config (the
master_eq schema, with an `intervention` block in place of `simulate`), trains to
99% of the edge (cached in `train_chkpt`), then calls
`eos_decay.interventions.intervene`.

Steps count as in master_eq's `simulate`: GD to the first S >= 2/lr is step 0, then
GD in the same precision. With the same system settings as a master_eq notebook,
the vanilla run is that notebook's GD and epoch `e` is step `e` of its figures.
Runs save to `<task>/runs/<experiment>_lr<lr>/` and `analyze.ipynb` opens the last one.

| task | notebook | network (preset) | data | lr | steps | drops |
|---|---|---|---|---|---|---|
| chebyshev | `mlp_tanh` | `mlp/chebyshev_tanh` | chebyshev-3-20 | 0.05 | 2000 | one, at `epochs` |
| cifar10 | `mlp_gelu_mse` | `mlp/cifar_gelu` | 4-class 1000 | 2/200 | 4000 | one, at `epochs` |
| cifar10 | `cnn_mse` | `cnn/cifar` | 4-class 1000 | 2/400 | 3000 | one, at `epochs` |
| cifar10 | `mlp_gelu_mse_sweep` | `mlp/cifar_gelu` | 4-class 1000 | 2/400 | 2000 | a sweep of `epochs` |

`analyze.ipynb` saves `RUN_DIR/intervention.pdf`. `cifar10/figure_mlp_gelu_mse`
draws the paper's two-panel figure (sharpness and eigenvector oscillation amplitude,
from before the edge through the drop) to `RUN_DIR/intervention_figure.pdf`.
