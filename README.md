# eos-decay

Why sharpness oscillations decay at the edge of stability: train a network to
the edge with full-batch GD, then compare true GD against the third-order Taylor
master equation and its ablations.

```
pip install -e .
```

## Layout

```
src/eos_decay/
  architectures/     network builders, one module each (ARCHITECTURES registry)
    mlp.py, cnn.py, vit.py, lstm.py, transformer.py,
    _layers.py (activations, double-differentiable LayerNorm)
  tasks/             datasets, one module each (TASKS registry); build_bundle(cfg) -> net, theta0, L, meta
    chebyshev.py, cifar10.py (incl. binary cats vs dogs), sorting.py
  loss.py            model + data + loss -> functions of flat theta; L.point(theta, compute_dtype) builds
                     its graphs once and shares them across HVPs, eigensolves and exact third-order terms
  eigsolve.py        Lanczos top-k eigensolver
  train.py           train(): full-batch GD, sharpness cadence (staged), k eigenvalues, stop by steps or fraction of 2/lr
  projection.py      the stable manifold M = {S = 2/lr, u.grad L = 0}: projection, coefficients alpha / beta / delta^2
  gather.py          Phase B: the master equation and its ablations (Scheme, PRESETS), per-part
                     float32 / float64 settings (Precision, default all float32), the
                     reference walk on M that evolves GD and every scheme in lockstep, and
                     simulate(): GD from just below the edge to S >= 2/lr, then gather
  io.py              save/load train_chkpt and taylor_exp (TaylorExp accessors)
  analysis.py        numerics on the empirical run: peaks, exponential fits, conserved g, peak-decay theory
  simplified.py      reduced (x, y) models, Prony inversion of the nabla_S decay curve, theoretical alpha
  plots.py           make_figures(run_dir) -> curated figures/; make_supplement(run_dir) -> supplement/ +
                     supplement.html; quick looks for the experiment notebooks
experiments/
  master_eq/                  one folder per task (chebyshev, cifar10, sorting), each with
                              analyze.ipynb, detailed experiment notebooks and scouts/;
                              see experiments/master_eq/README.md for the full table
```

A run dir holds everything for one experiment:

```
<run_dir>/train_chkpt/   config.yaml, theta.pt, trace.npz
<run_dir>/taylor_exp/    data.npz, curves.npz, meta.json
<run_dir>/figures/       the curated figure series (6x4 PNGs)
<run_dir>/supplement/    supplement figures (wide diagnostics)
<run_dir>/supplement.html  the supplement with interactive panels, self-contained
```

Runs are saved under `runs/` in the working directory, i.e. next to the notebook that
made them; every save records its run dir in `runs/last_run.txt` there, and
`load_taylor_exp()`, `make_figures()` and `make_supplement()` with no run dir use it.

`eigsolve` and `projection` are carried over unchanged. `gather` is the old
`schemes` and `gather` with the all-orders along-u scheme removed and `simulate`
added.

## Pipeline

```python
from eos_decay.tasks import build_bundle
from eos_decay.train import train, staged
from eos_decay.gather import simulate, ALL_SCHEMES

net, theta0, L, meta = build_bundle(cfg)
trace = train(L, theta0, lr, 10000, stop_frac=0.99,
              measure_every=staged(lr, fracs=(0.9,), sizes=(10, 1)), k=2)
out = simulate(L, lr, trace.theta, trace.u, schemes=ALL_SCHEMES, steps=1800)
```

`train` stops at `steps`, or earlier at the first measured `S >= stop_frac * 2/lr`.
`staged(lr, fracs, sizes)` measures every `sizes[i]` steps until the sharpening
rate predicts crossing `fracs[i] * 2/lr`, then tightens to `sizes[i + 1]`.

## Schemes

| name | change from `master_eq` |
|---|---|
| `master_eq` | transport H v, self-stabilization (x² − δ²)∇S⊥/2, along-u cubic ½x²(∇S·u)u, coupling x·y·u |
| `no_along_u` | drop the along-u cubic (EOS-main's predicted dynamics) |
| `null_space_gradS` | transport by `S x u` only (`H grad S = 0`) |
| `const_coeffs` | `delta^2` frozen at the seed step |
| `master_eq_no_rot_eig` / `_nablaS` / `_eignablaS` | `master_eq`'s deviation read in a frame with `u` / `grad S` / both frozen |

A new scheme is one `Scheme(...)` in `gather.PRESETS`; a new task one module in `tasks/` plus
an entry in `TASKS`; a new architecture one module in `architectures/` plus an
entry in `ARCHITECTURES`.
