"""
Full-batch gradient descent with sharpness measured on a cadence.

    trace = train(L, theta0, lr, steps=5000)                           # fixed length
    trace = train(L, theta0, lr, steps=20000, stop_frac=0.99,          # to 99% of 2/lr,
                  measure_every=staged(lr, fracs=(0.9,), sizes=(10, 1)), k=2)

`steps` is the budget; `stop_frac` also stops at the first measured
S >= stop_frac * 2/lr, and `post_edge_steps` stops that many steps after the first
measured S >= 2/lr (whichever comes first). `measure_every` is an int or a cadence from `staged`,
which measures rarely far from the edge and often near it.
"""

from dataclasses import dataclass
import time
from math import inf

import numpy as np
import torch


@dataclass
class Trace:
    """Per-step record of a `train` call, indexed by GD step. S and eigs (the top-k
    eigenvalues, eigs[:, 0] = S) are NaN on unmeasured steps. x = dtheta . u is the
    step's component along the last measured u."""
    step: np.ndarray
    loss: np.ndarray
    S: np.ndarray
    eigs: np.ndarray
    x: np.ndarray
    theta: torch.Tensor      # parameters at the end
    u: torch.Tensor          # last measured top eigenvector
    reached: bool            # stopped because S reached stop_frac * 2/lr
    diverged: bool           # stopped on a non-finite loss

    def sharpness(self):
        """(measured steps, (m, k) eigenvalues)."""
        m = np.isfinite(self.S)
        return self.step[m], self.eigs[m]

    def arrays(self):
        return {k: getattr(self, k) for k in ("step", "loss", "S", "eigs", "x")}


def staged(lr, fracs=(0.9,), sizes=(50, 10)):
    """A measurement cadence: every sizes[0] steps until the current sharpening rate
    predicts the next measurement would pass fracs[0] * 2/lr, then every sizes[1]
    steps, and so on. Stateful, so build a new one for each `train` call."""
    assert len(sizes) == len(fracs) + 1
    targets = [f * 2.0 / lr for f in fracs] + [inf]
    stage = 0

    def cadence(S, prev_S, interval):
        nonlocal stage
        if prev_S is not None:
            rate = (S - prev_S) / interval
            while stage < len(fracs) and S + rate * interval >= targets[stage]:
                stage += 1
        return sizes[stage]
    return cadence


def _measure(L, theta, k, u):
    """Top-k eigenpairs, loss and gradient at theta. The Point (and its graph) is
    freed on return."""
    P = L.point(theta)
    vals, vecs = P.spectrum(k, u)
    return vals, vecs, P.loss, P.grad


def train(L, theta, lr, steps, *, stop_frac=None, post_edge_steps=None, measure_every=1,
          k=1, u=None, verbose=False, report_every=None):
    """Full-batch GD for at most `steps` steps.

    stop_frac     : stop at the first measured S >= stop_frac * 2/lr, without taking
                    that step.
    post_edge_steps : run this many steps past the first measured S >= 2/lr, then
                    stop (still capped by `steps`). The edge is only seen on measured
                    steps, so it is detected up to one measurement interval late.
    measure_every : an int, or a cadence (S, prev_S, interval) -> interval such as
                    `staged`. Step 0 is always measured.
    k             : number of top Hessian eigenvalues to measure.
    u             : warm start (and sign reference) for the first eigensolve.
    verbose       : print every measurement.
    report_every  : print a progress line every this many steps.
    """
    n = int(steps)
    stop_S = inf if stop_frac is None else stop_frac * 2.0 / lr
    loss_r, S_r, x_r = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    eigs = np.full((n, k), np.nan)
    S = prev_S = None
    interval = measure_every if isinstance(measure_every, int) else 1
    next_measure = 0
    stop_at = inf               # set when the edge is first measured (post_edge_steps)
    rows = 0                    # number of steps recorded
    reached = diverged = False
    t0 = time.time()

    for step in range(n):
        if step >= stop_at:
            break
        measured = step >= next_measure
        if measured:
            try:
                vals, vecs, loss, g = _measure(L, theta, k, u)
            except RuntimeError:                        # eigensolve on a blown-up loss
                diverged = True
                break
            u, S = vecs[:, 0], float(vals[0])
            eigs[step], S_r[step] = vals.cpu().numpy(), S
            if verbose:
                print(f"step {step:6d}  L={float(loss):.4e}  eigs="
                      + " ".join(f"{e:.4f}" for e in eigs[step]))
        else:
            loss, g = L.value_and_grad(theta)
        loss_r[step] = float(loss)
        rows = step + 1

        if measured and S >= stop_S:
            reached = True
            break
        if measured and post_edge_steps is not None and stop_at == inf and S >= 2.0 / lr:
            stop_at = step + int(post_edge_steps)
        if not np.isfinite(loss_r[step]):
            diverged = True
            break
        if measured:
            if not isinstance(measure_every, int):
                interval = measure_every(S, prev_S, interval)
            prev_S, next_measure = S, step + interval

        dtheta = -lr * g
        x_r[step] = float(dtheta @ u)
        theta = theta + dtheta
        if report_every and (step + 1) % report_every == 0:
            print(f"  step {step + 1:6d}/{n}  loss {loss_r[step]:.4g}  S {S:.4g} "
                  f"(2/lr = {2 / lr:.2f})  measuring every {interval}  "
                  f"{time.time() - t0:.0f}s elapsed", flush=True)

    return Trace(step=np.arange(rows), loss=loss_r[:rows], S=S_r[:rows], eigs=eigs[:rows],
                 x=x_r[:rows], theta=theta, u=u, reached=reached, diverged=diverged)
