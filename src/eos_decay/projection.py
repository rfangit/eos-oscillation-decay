"""
The stable manifold

    M = { theta : S(theta) = 2/lr  and  u . grad L(theta) = 0 }

and the operations on it: measuring a point, projecting onto M, advancing the
reference (a GD step, then back onto M), the manifold coefficients (alpha, beta,
delta^2) and the readout of a deviation v in oscillation coordinates (x, y).

Every function that measures a point takes the same optional settings, passed
through as **measure:
    compute_dtype : precision of the eigensolve, HVPs and grad S (default theta's)
    grad_dtype    : precision of the loss and gradient (default compute_dtype)
    eig_restarts  : extra Lanczos passes allowed if one does not converge
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ModelPoint:
    theta: torch.Tensor
    loss: float
    grad: torch.Tensor
    S: float                 # sharpness: the top Hessian eigenvalue
    u: torch.Tensor          # its eigenvector, sign-matched to the previous point's
    grad_S: torch.Tensor     # nabla S (None if not requested)
    point: object = None     # the loss.Point, kept only when keep_graph=True


def model_point(L, theta, ref_u=None, need_grad_S=True, keep_graph=False,
                compute_dtype=None, grad_dtype=None, eig_restarts=2) -> ModelPoint:
    """Measure theta. keep_graph keeps the loss.Point, whose graphs later HVPs and
    third derivatives at theta can reuse."""
    P = L.point(theta, compute_dtype, grad_dtype)
    vals, vecs = P.spectrum(1, ref_u, restarts=eig_restarts)
    u = vecs[:, 0]
    grad_S = P.third(u, [u])[0] if need_grad_S else None
    return ModelPoint(theta, P.loss, P.grad, float(vals[0]), u, grad_S,
                      P if keep_graph else None)


# ---------------------------------------------------------------------------
# manifold coefficients and readout
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ManifoldParams:
    u: torch.Tensor
    gradS_perp: torch.Tensor    # grad S with its u-component removed
    alpha: float                # -grad L . gradS_perp: progressive sharpening
    beta: float                 # ||gradS_perp||^2
    delta2: float               # 2 alpha / beta: the equilibrium x^2


def manifold_params(pt: ModelPoint) -> ManifoldParams:
    gradS_perp = pt.grad_S - pt.u * (pt.u @ pt.grad_S)
    alpha = -(pt.grad @ gradS_perp).item()
    beta = (gradS_perp @ gradS_perp).item()
    return ManifoldParams(pt.u, gradS_perp, alpha, beta, 2.0 * alpha / beta)


def readout(v, mp: ManifoldParams):
    """(x, y) = (u . v, gradS_perp . v): oscillation amplitude and sharpness offset."""
    return (mp.u @ v).item(), (mp.gradS_perp @ v).item()


# ---------------------------------------------------------------------------
# projection onto M
# ---------------------------------------------------------------------------

def project_once(L, pt: ModelPoint, lr, keep_graph=False, **measure) -> ModelPoint:
    """One Newton step toward M, then re-measure. Both corrections are computed at
    pt: move along gradS_perp to set S = 2/lr, and along u to set u . grad L = 0
    (the slope of u . grad L along u is u^T H u = S)."""
    mp = manifold_params(pt)
    fix_S = -(pt.S - 2.0 / lr) / mp.beta * mp.gradS_perp
    fix_grad = -(pt.u @ pt.grad) / pt.S * pt.u
    return model_point(L, pt.theta + fix_S + fix_grad, ref_u=pt.u, keep_graph=keep_graph,
                       **measure)


def off_manifold(pt: ModelPoint, lr):
    """How far pt is from M, relative to the oscillation it will carry. Off M,
    the readout y is shifted by |S - 2/lr| and x by |u . grad L| / S; their natural
    scales are sqrt(alpha) and delta = sqrt(2 alpha / beta)."""
    mp = manifold_params(pt)
    alpha = abs(mp.alpha)
    y_shift = abs(pt.S - 2.0 / lr) / alpha ** 0.5
    x_shift = abs((pt.u @ pt.grad).item()) / pt.S / (2.0 * alpha / mp.beta) ** 0.5
    return max(y_shift, x_shift)


def project(L, pt: ModelPoint, lr, max_steps=3, tol=None, keep_graph=False, **measure):
    """Newton steps onto M: at least one, at most max_steps, stopping early once
    off_manifold <= tol (tol None: always max_steps). Returns (point, steps taken)."""
    for steps in range(1, max_steps + 1):
        pt = project_once(L, pt, lr, keep_graph=keep_graph, **measure)
        if tol is not None and off_manifold(pt, lr) <= tol:
            break
    return pt, steps


def constrained_step(L, pt: ModelPoint, lr, max_proj_steps=3, proj_tol=None,
                     keep_graph=False, **measure):
    """Advance the reference: a GD step from pt, then project back onto M.
    Returns (point, projection steps taken)."""
    stepped = model_point(L, pt.theta - lr * pt.grad, ref_u=pt.u, **measure)
    return project(L, stepped, lr, max_proj_steps, proj_tol, keep_graph, **measure)
