# demo

Scout-style notebooks: GD on one setup, with loss and sharpness over training as
two separate figures. They run from this folder and save to
`runs/<experiment>/lr<lr>_steps<max_steps>_post<post_edge_steps>/` (trace.npz,
config.yaml, summary.json, loss.png, sharpness.png).

Each run stops at `max_steps`, or `post_edge_steps` steps after the first measured
lambda_1 >= 2/lr, whichever comes first. Full-batch GD, so one step is one epoch.
The edge is detected only on measured steps, up to one `measure_every` late.

| notebook | network (preset) | data | loss |
|---|---|---|---|
| `cifar10_mlp_gelu` | MLP 200-200, GELU (`mlp/cifar_gelu`) | 4-class 1000 | MSE |
| `chebyshev_mlp_gelu` | MLP 50, GELU, init x0.3 (`mlp/chebyshev_gelu`) | chebyshev-3-20 | MSE |
| `deep_linear` | deep linear 5x5, 3 hidden layers, N(0, 0.05^2) init (`deep_linear/5x5_3h`) | `linear`: X = I_5, M with singular values 5, 2, 1, 0.5, 0.25 | MSE |

Deep linear: the sharpness at a balanced fit of the top mode is about
(2/25) * 4 * 5^1.5 = 3.58, so the edge needs lr > ~0.56.

`eos_demo_figure` draws the paper's three-panel figure (lambda_1, lambda_2 and
2/eta) from saved runs, set in its `PANELS`: CIFAR-10 at lr 0.01333, deep linear
at lr 1.25 with `post_edge_steps` 100, chebyshev at lr 0.35 cut at epoch 1800.
Saved to `figures/eos_demo_<orientation>.pdf` and `.png`.
