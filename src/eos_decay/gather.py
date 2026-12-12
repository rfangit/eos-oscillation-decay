"""
Phase B: the master equation and its ablations, run alongside true gradient
descent from the edge of stability.

    out = simulate(L, lr, theta, u, schemes=ALL_SCHEMES, steps=1800)

simulate continues GD from a checkpoint until S >= 2/lr, then calls gather, which

  1. projects that onset onto the stable manifold M (projection.py) and takes the
     deviation v0 = theta_onset - theta_ref, whose u-component is the initial
     oscillation x0;
  2. walks the reference theta_ref along M (a GD step, then back onto M) while true
     GD runs from the onset;
  3. evolves one predicted deviation v per scheme with the master equation

        v <- v - lr * [ H v                                   transport
                        + (x^2 - delta^2) / 2 * gradS_perp      self-stabilization
                        + x^2 / 2 * (grad S . u) * u            along-u cubic
                        + x * y * u ]                           coupling

     with x = u . v, y = gradS_perp . v, delta^2 = 2 alpha / beta, everything taken
     at the current reference point;
  4. records GD's and every scheme's (x, y) and sharpness S = 2/lr + y + (grad S . u) x.

Each part's floating-point precision is set by a Precision (float64 by default only
where it is cheap: the one-off initial projection and the stored parameter vectors).
"""

import time
from dataclasses import dataclass, fields

import numpy as np
import torch

from eos_decay.projection import (model_point, project, constrained_step,
                                  manifold_params, readout)
from eos_decay.train import train


# ---------------------------------------------------------------------------
# precision
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Precision:
    """dtype of each part of a run. Network passes (gradients, HVPs, eigensolves,
    grad S) are slow in float64 on consumer GPUs; vector arithmetic is not.

    approach : GD from the checkpoint up to S >= 2/lr
    seed     : the initial projection onto M (once per run)
    state    : the stored vectors theta_gd, theta_ref and the scheme deviations
    gd       : eigensolve at theta_gd each step
    ref      : eigensolves and grad S along the reference walk
    grad     : the loss gradients that move theta_gd and theta_ref
               (Damian et al. use float64 here, float32 elsewhere)
    schemes  : the schemes' H v, the lambda_2 check and the grad S probe
    """
    approach: torch.dtype = torch.float32
    seed: torch.dtype = torch.float64
    state: torch.dtype = torch.float64
    gd: torch.dtype = torch.float32
    ref: torch.dtype = torch.float32
    grad: torch.dtype = torch.float32
    schemes: torch.dtype = torch.float32

    @classmethod
    def of(cls, spec=None):
        """A Precision from a Precision or a dict of field -> dtype or name
        ("float64"); fields left out keep their defaults."""
        if isinstance(spec, cls):
            return spec
        return cls(**{k: getattr(torch, v) if isinstance(v, str) else v
                      for k, v in (spec or {}).items()})

    def names(self):
        return {f.name: str(getattr(self, f.name)).replace("torch.", "") for f in fields(self)}


# ---------------------------------------------------------------------------
# schemes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Scheme:
    """One prediction. Evolved schemes switch terms of the master equation off:

        transport     : "full" (H v) or "top_eig" (S x u, i.e. H grad S = 0)
        along_u       : keep the along-u cubic
        stabilize     : keep the self-stabilization term
        freeze_delta2 : "onset" holds delta^2 at its value when the schemes start

    A readout-only scheme evolves nothing: it reads the deviation of `base_name` in
    a frame where u ("eig"), grad S ("nablaS") or both ("eignablaS") are held at
    their values when the schemes start, i.e. without the frame's rotation.
    """
    name: str
    transport: str = "full"
    along_u: bool = True
    stabilize: bool = True
    freeze_delta2: str = None
    readout_freeze: str = None
    base_name: str = None


PRESETS = {
    "master_eq":        Scheme("master_eq"),
    "no_along_u":       Scheme("no_along_u", along_u=False),
    "null_space_gradS": Scheme("null_space_gradS", transport="top_eig"),
    "const_coeffs":     Scheme("const_coeffs", freeze_delta2="onset"),
    "master_eq_no_rot_eig":
        Scheme("master_eq_no_rot_eig", readout_freeze="eig", base_name="master_eq"),
    "master_eq_no_rot_nablaS":
        Scheme("master_eq_no_rot_nablaS", readout_freeze="nablaS", base_name="master_eq"),
    "master_eq_no_rot_eignablaS":
        Scheme("master_eq_no_rot_eignablaS", readout_freeze="eignablaS", base_name="master_eq"),
}

ALL_SCHEMES = list(PRESETS)


def resolve_schemes(schemes):
    """Names or Scheme objects -> (evolved, readout_only), in the given order."""
    parsed = [s if isinstance(s, Scheme) else PRESETS[s] for s in schemes]
    evolved = [s for s in parsed if s.readout_freeze is None]
    readout_only = [s for s in parsed if s.readout_freeze is not None]
    evolved_names = {s.name for s in evolved}
    for s in readout_only:
        if s.base_name not in evolved_names:
            raise ValueError(f"{s.name} reads {s.base_name}'s deviation; add {s.base_name}")
    return evolved, readout_only


def scheme_steps(schemes, vs, ref, point, mp, lr, delta2_held):
    """One master-equation step for every evolved scheme: {name: v} -> {name: next v}.
    All the H v come from `point` (a loss.Point at the reference) in one batched pass."""
    u, gradS_perp = mp.u, mp.gradS_perp
    gradS_u = (ref.grad_S @ u).item()
    full = [s.name for s in schemes if s.transport == "full"]
    Hv = dict(zip(full, point.hvps([vs[name] for name in full])))

    next_vs = {}
    for s in schemes:
        v = vs[s.name]
        x, y = u @ v, gradS_perp @ v
        delta2 = mp.delta2 if delta2_held[s.name] is None else delta2_held[s.name]

        force = x * y * u
        if s.along_u:
            force = force + 0.5 * x * x * gradS_u * u
        if s.stabilize:
            force = force + 0.5 * (x * x - delta2) * gradS_perp
        if s.transport == "full":
            force = force + Hv[s.name]
        elif s.transport == "top_eig":
            force = force + ref.S * x * u
        else:
            raise ValueError(f"transport: {s.transport!r}")
        next_vs[s.name] = v - lr * force
    return next_vs


def frozen_readout(s, v, mp, ref, frozen_u, frozen_gradS):
    """(x, y, grad S . u) for a readout-only scheme: v read with u and/or grad S held
    at their values from when the schemes started."""
    u = frozen_u if s.readout_freeze in ("eig", "eignablaS") else mp.u
    gradS = frozen_gradS if s.readout_freeze in ("nablaS", "eignablaS") else ref.grad_S
    gradS_perp = gradS - u * (u @ gradS)
    return (u @ v).item(), (gradS_perp @ v).item(), (gradS @ u).item()


# ---------------------------------------------------------------------------
# gather
# ---------------------------------------------------------------------------

SEED_PROJ_STEPS = 6         # at most this many Newton steps for the initial projection;
SEED_PROJ_TOL = 1e-12       # it stops once converged (float64 needs about 3-4)
SEED_EIG_RESTARTS = 20      # the initial eigensolves run to convergence


def gather(L, lr, schemes, theta, u=None, steps=2000, max_proj_steps=3, proj_tol=1e-3,
           probe_every=200, probe_curve_steps=60, initial_x=None, precision=None,
           gap_every=50, stop_gap=None, verbose=False):
    """Walk the reference from the onset theta (S >= 2/lr; u its top eigenvector, used
    as a warm start), running true GD and every scheme. Returns a dict of per-step
    arrays plus run metadata.

    max_proj_steps, proj_tol : Newton projections per reference step: at least one,
        at most max_proj_steps, stopping once projection.off_manifold <= proj_tol.
    initial_x   : None starts the schemes at step 0 from v0. A number keeps them on
        GD's coordinates until |x_gd| >= initial_x, then starts them from GD's
        deviation at that step.
    probe_every : take the grad S decay curve every this many steps (None: never);
        the reduced models in simplified.py are fit to it.
    precision   : Precision, or a dict of its fields.
    gap_every   : measure lambda_2 at the reference every this many steps (None: never).
    stop_gap    : stop once lambda_2 >= stop_gap / lr (Damian et al. use 1.9), keeping
        to the regime with a single unstable eigenvalue. None: run every step.
    """
    schemes, readout_only = resolve_schemes(schemes)
    prec = Precision.of(precision)
    thresh = 2.0 / lr
    # The schemes' H v can reuse the reference point's graph if they share its dtype.
    shared = prec.schemes == prec.ref
    measure_gd = dict(compute_dtype=prec.gd, grad_dtype=prec.grad)
    measure_ref = dict(compute_dtype=prec.ref, grad_dtype=prec.grad)
    measure_seed = dict(compute_dtype=prec.seed, eig_restarts=SEED_EIG_RESTARTS)

    # 1. Initial projection, done entirely in prec.seed (theta included, so neither
    #    the projection nor the difference v0 is rounded), then cast for the walk.
    onset = model_point(L, theta.to(prec.seed), None if u is None else u.to(prec.seed),
                        **measure_seed)
    seed_ref, _ = project(L, onset, lr, SEED_PROJ_STEPS, tol=SEED_PROJ_TOL, **measure_seed)
    v0 = onset.theta - seed_ref.theta
    x0 = (seed_ref.u @ v0).item()
    v0 = v0.to(prec.state)
    ref = model_point(L, seed_ref.theta.to(prec.state), seed_ref.u.to(prec.state),
                      keep_graph=shared, **measure_ref)
    u_start, gradS_start = ref.u.clone(), ref.grad_S.clone()

    # GD starts at the onset itself, so theta_gd - theta_ref = v0 at step 0.
    gd = onset.theta.to(prec.state)
    gd_u = ref.u

    started = initial_x is None
    seed_step = 0 if started else -1
    scheme_v = {s.name: v0.clone() for s in schemes} if started else {}
    delta2_held = {s.name: None for s in schemes}
    frozen_u = frozen_gradS = None

    records, decay_curves = [], {}
    t0 = time.time()
    for i in range(steps):
        mp = manifold_params(ref)
        gradS_u = (ref.u @ ref.grad_S).item()

        # True GD at this step, read against the reference frame.
        gd_pt = model_point(L, gd, gd_u, need_grad_S=False, **measure_gd)
        gd_u = gd_pt.u
        x_gd, y_gd = readout(gd_pt.theta - ref.theta, mp)

        # The next reference point, and a Point at this one for the schemes.
        ref_next, n_proj = constrained_step(L, ref, lr, max_proj_steps, proj_tol,
                                            keep_graph=shared, **measure_ref)
        point = ref.point if shared else L.point(ref.theta, prec.schemes)
        lambda2 = (point.spectrum(2, ref.u)[0][1].item()
                   if gap_every and i % gap_every == 0 else np.nan)

        # Start the schemes once GD's oscillation is large enough (initial_x given).
        if not started and abs(x_gd) >= initial_x:
            scheme_v = {s.name: (gd_pt.theta - ref.theta).clone() for s in schemes}
            started, seed_step = True, i
            if verbose:
                print(f"  [gather] schemes start at step {i}: |x_gd| = {abs(x_gd):.3e}")
        if started and i == seed_step:
            frozen_u, frozen_gradS = ref.u.clone(), ref.grad_S.clone()
            for s in schemes:
                if s.freeze_delta2 == "onset":
                    delta2_held[s.name] = mp.delta2

        # Each scheme's (x, y, grad S . u) at this step. Before they start, schemes
        # report GD's coordinates.
        if started:
            readouts = {s.name: (*readout(scheme_v[s.name], mp), gradS_u) for s in schemes}
            readouts.update({s.name: frozen_readout(s, scheme_v[s.base_name], mp, ref,
                                                    frozen_u, frozen_gradS)
                             for s in readout_only})
            scheme_v = scheme_steps(schemes, scheme_v, ref, point, mp, lr, delta2_held)
        else:
            readouts = {s.name: (x_gd, y_gd, gradS_u) for s in schemes + readout_only}

        rec = {
            "x_gd": x_gd, "y_gd": y_gd, "S_gd": gd_pt.S, "loss_gd": gd_pt.loss,
            "S_gd_pred": thresh + y_gd + gradS_u * x_gd,
            "alpha": mp.alpha, "beta": mp.beta, "delta2": mp.delta2,
            "loss_ref": ref.loss, "u_dot_gradS": gradS_u,
            "u_overlap": (ref.u @ ref_next.u).item(), "n_proj": n_proj, "lambda2": lambda2,
            "u_cos": abs((u_start @ ref.u).item()),
            "gradS_cos": _abs_cos(ref.grad_S, gradS_start),
            "u_drift_cos": abs((gd_pt.u @ frozen_u).item()) if frozen_u is not None else np.nan,
        }
        for name, (x, y, c) in readouts.items():
            rec[f"x_{name}"], rec[f"y_{name}"], rec[f"S_{name}"] = x, y, thresh + y + c * x
        records.append(rec)

        if probe_every and i % probe_every == 0:
            decay_curves[i] = _gradS_decay_curve(ref, point, lr, probe_curve_steps)

        if stop_gap and lambda2 >= stop_gap / lr:
            if verbose:
                print(f"  [gather] stopped at step {i}: lambda_2 = {lambda2:.4f} >= "
                      f"{stop_gap:g}/lr = {stop_gap / lr:.4f}")
            break

        gd = gd_pt.theta - lr * gd_pt.grad
        ref = ref_next
        if verbose and i % max(1, steps // 10) == 0:
            elapsed = time.time() - t0
            print(f"  [gather] {i}/{steps}  alpha={mp.alpha:.4f} beta={mp.beta:.4f}  "
                  f"projections {n_proj}  {elapsed:.0f}s elapsed, "
                  f"~{elapsed / (i + 1) * (steps - i - 1):.0f}s left", flush=True)

    out = {key: np.array([r[key] for r in records]) for key in records[0]}
    out.update(lr=lr, steps=len(records), steps_requested=steps, x0_seed=x0,
               scheme_names=[s.name for s in schemes + readout_only],
               initial_x=np.nan if initial_x is None else initial_x,
               seed_step=seed_step, probe_every=probe_every,
               decay_curves=decay_curves, precision=prec.names())
    return out


def _abs_cos(a, b):
    na, nb = a.norm(), b.norm()
    return np.nan if na == 0 or nb == 0 else abs((a @ b / (na * nb)).item())


def _gradS_decay_curve(ref, point, lr, n_steps):
    """a_k = ||[P (I - lr H)]^k gradS_perp||^2 for k = 0..n_steps, P removing u."""
    u = ref.u
    vec = ref.grad_S - u * (u @ ref.grad_S)
    curve = np.empty(n_steps + 1)
    for k in range(n_steps + 1):
        curve[k] = (vec @ vec).item()
        if k < n_steps:
            vec = vec - u * (u @ vec)
            vec = vec - lr * point.hvp(vec)
    return curve


# ---------------------------------------------------------------------------
# simulate
# ---------------------------------------------------------------------------

def simulate(L, lr, theta, u=None, schemes=ALL_SCHEMES, steps=2000, *,
             max_approach_steps=10000, max_proj_steps=3, proj_tol=1e-3, initial_x=None,
             probe_every=200, probe_curve_steps=60, precision=None, gap_every=50,
             stop_gap=None, verbose=False):
    """GD from a checkpoint (theta, u) until S >= 2/lr, measuring S every step, then
    gather from there. Returns gather's dict plus `approach_steps`."""
    prec = Precision.of(precision)
    approach = train(L, theta.to(prec.approach), lr, max_approach_steps, stop_frac=1.0,
                     u=None if u is None else u.to(prec.approach))
    if not approach.reached:
        raise RuntimeError(f"S did not reach 2/lr within {max_approach_steps} steps")
    if verbose:
        print(f"[simulate] S = {approach.S[-1]:.4f} >= 2/lr = {2 / lr:.4f} "
              f"after {len(approach.step) - 1} steps")
    out = gather(L, lr, schemes, approach.theta, approach.u, steps=steps,
                 max_proj_steps=max_proj_steps, proj_tol=proj_tol,
                 probe_every=probe_every, probe_curve_steps=probe_curve_steps,
                 initial_x=initial_x, precision=prec, gap_every=gap_every,
                 stop_gap=stop_gap, verbose=verbose)
    out["approach_steps"] = len(approach.step) - 1
    return out
