"""
Learning-rate drops at chosen steps of edge-of-stability GD.

    out = intervene(L, lr, theta, u, epochs=[200], steps=4000, precision=precision)

Steps are counted as in gather.simulate, so step e here is step e of a taylor_exp:
GD from the checkpoint (theta, u) up to the first S >= 2/lr in precision.approach,
which is step 0, then GD measured in precision.gd and moved by precision.grad
gradients, with theta stored in precision.state. The vanilla run therefore takes the
same steps as the taylor_exp's GD.

A branch at epoch e follows the vanilla run up to step e, takes lr * factor on steps
e .. e + hold - 1, and then lr again up to `steps`. The vanilla run is trained in
segments ending at each epoch, so nothing before a drop is recomputed; every branch
is stored full length (the vanilla prefix plus the branch).
"""

import numpy as np

from eos_decay.gather import Precision
from eos_decay.projection import model_point
from eos_decay.train import train

KEYS = ("loss", "S", "lr", "x")


def _gd(L, lr, theta, u, steps, prec, factor=1.0, hold=0):
    """`steps` GD steps from theta, measuring S every step. The first `hold` steps
    use lr * factor. Returns (arrays, theta, u); x = dtheta . u is the step's
    along-u component (the eigenvector oscillation)."""
    rec = {k: np.empty(steps) for k in KEYS}
    for t in range(steps):
        p = model_point(L, theta, u, need_grad_S=False, compute_dtype=prec.gd,
                        grad_dtype=prec.grad)
        u = p.u
        eta = lr * factor if t < hold else lr
        dtheta = -eta * p.grad
        rec["loss"][t], rec["S"][t], rec["lr"][t] = p.loss, p.S, eta
        rec["x"][t] = (dtheta @ u).item()
        theta = p.theta + dtheta
    return rec, theta, u


def _concat(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in KEYS}


def intervene(L, lr, theta, u=None, epochs=(), steps=2000, *, factor=0.5, hold=1,
              precision=None, max_approach_steps=10000, verbose=False):
    """The vanilla run and one branch per epoch in `epochs`. Returns dict(vanilla,
    branches {epoch: arrays}, lr, steps, epochs, factor, hold, approach_steps,
    precision); each arrays dict holds loss, S, lr, x per step."""
    prec = Precision.of(precision)
    epochs = sorted(int(e) for e in epochs)
    assert all(0 <= e < steps for e in epochs), f"epochs must lie in [0, {steps})"
    approach = train(L, theta.to(prec.approach), lr, max_approach_steps, stop_frac=1.0,
                     u=None if u is None else u.to(prec.approach))
    if not approach.reached:
        raise RuntimeError(f"S did not reach 2/lr within {max_approach_steps} steps")
    if verbose:
        print(f"[intervene] S = {approach.S[-1]:.4f} >= 2/lr = {2 / lr:.4f} "
              f"after {len(approach.step) - 1} steps")

    theta = approach.theta.to(prec.seed).to(prec.state)
    u = approach.u.to(prec.state)
    parts, branches, t = [], {}, 0
    for stop in epochs + [steps]:
        seg, theta, u = _gd(L, lr, theta, u, stop - t, prec)
        parts.append(seg)
        t = stop
        if stop == steps:
            break
        branch, _, _ = _gd(L, lr, theta, u, steps - stop, prec, factor, hold)
        branches[stop] = _concat(parts + [branch])
        if verbose:
            print(f"[intervene] branch at step {stop} done")

    return dict(vanilla=_concat(parts), branches=branches, lr=lr, steps=steps,
                epochs=epochs, factor=factor, hold=hold,
                approach_steps=len(approach.step) - 1, precision=prec.names())
