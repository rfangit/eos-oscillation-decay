"""
Simplified (reduced) models of the EOS oscillation, and the nabla_S spectral
inversion that feeds them.

Each model is a scalar (x, y) map seeded from a TaylorExp's empirical (x, y) at
a chosen (scheme, epoch) and evolved forward; it returns a ReducedRun carrying
the same x, y, S, g a scheme has, so it plots like one (plots.py).

    z = beta x^2 / (2 alpha),  S = 2/eta + y + c x  (c = grad_S.u),
    g = h(z) + y^2/alpha,      h(z) = z - log z - 1

The five approximations: (1) continuous time, (2) constant alpha, beta,
(3) H nabla_S = 0, (4) no along-u term, (5) no frame rotation. The fully
simplified model makes all five (the ODE X' = XY, Y' = alpha - beta X^2/2);
the base map drops (1):
    x_{t+1} = -x_t (1 + eta y_t)
    y_{t+1} =  y_t + eta (alpha - beta x_t^2 / 2)

Each further relaxation changes one piece:
    (2) empirical coeffs -> alpha_t, beta_t read per step from the run
    (4) along-u          -> x-update gains -1/2 eta c_t x_t^2
    (5) rotation         -> x-update scaled by r_t = <u_t, u_{t+1}>
    (3) nabla_S decay    -> y splits into modes y_i with contraction
                            (1 - eta lambda_i) and drive weight p_i
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, nnls

from eos_decay.analysis import conserved_g, first_subthreshold_crossing, alpha_gd_from_sharpness


# ===========================================================================
# nabla_S spectral inversion (Prony)
# ===========================================================================
# The decay curve a_k = ||[P^perp (I - eta H)]^k nabla_S^perp||^2 is a sum of
# decaying exponentials, a_k = sum_j w_j rho_j^k with rho_j = (1 - eta lambda_j)^2
# and w_j >= 0 (P^perp commutes with H since u is an eigenvector). Prony recovers
# the bases rho_j as roots of a polynomial whose coefficients solve a Hankel
# least-squares system; with rho fixed, w is one NNLS solve; a bounded nonlinear
# least squares then polishes both.
# lambda_j = (1 - sqrt(rho_j)) / eta (taking eta lambda_j < 1),  p_j = w_j / sum_i w_i.

@dataclass
class NablaSFit:
    """lambdas (ascending), p (normalized weights), w (raw weights, sum ~ a_0),
    rho (bases), recon (fitted curve), rel_resid = ||recon - a|| / ||a||. Fewer
    than m_requested modes means unphysical roots were dropped."""
    lambdas: np.ndarray
    p: np.ndarray
    w: np.ndarray
    rho: np.ndarray
    recon: np.ndarray
    rel_resid: float
    m_requested: int


def nablaS_invert(a, eta, m, polish=True):
    """Invert a decay curve a_k (k = 0..K, K >= 2m) into at most m modes."""
    a = np.asarray(a, float)
    if len(a) < 2 * m + 1:
        raise ValueError(f"curve too short ({len(a)} pts) for m={m}; need >= {2 * m + 1}")
    rho = _prony_bases(a, m)
    rho = np.sort(rho[(rho > 0) & (rho < 1.0)])[::-1]
    if len(rho) == 0:
        raise ValueError("Prony found no physical bases; try smaller m")
    w = _nnls_weights(a, rho)
    rho, w = rho[w > 0], w[w > 0]
    if polish and len(rho) > 0:
        rho, w = _polish(a, rho, w)
    order = np.argsort((1.0 - np.sqrt(rho)) / eta)
    rho, w = rho[order], w[order]
    recon = _eval_expsum(rho, w, len(a))
    return NablaSFit(lambdas=(1.0 - np.sqrt(rho)) / eta, p=w / w.sum(), w=w, rho=rho,
                     recon=recon, rel_resid=float(np.linalg.norm(recon - a) / np.linalg.norm(a)),
                     m_requested=m)


def _prony_bases(a, m):
    L = len(a) - m
    hankel = np.array([[a[i + j] for j in range(m)] for i in range(L)])
    c, *_ = np.linalg.lstsq(hankel, -a[m:m + L], rcond=None)
    roots = np.roots(np.concatenate([[1.0], c[::-1]]))
    return roots[np.isreal(roots)].real


def _nnls_weights(a, rho):
    return nnls(np.vander(rho, len(a), increasing=True).T, a)[0]


def _polish(a, rho, w):
    k, n = np.arange(len(a)), len(rho)

    def resid(params):
        return (params[n:][None, :] * params[:n][None, :] ** k[:, None]).sum(1) - a

    bounds = (np.zeros(2 * n), np.concatenate([np.ones(n), np.full(n, np.inf)]))
    try:
        sol = least_squares(resid, np.concatenate([rho, w]), bounds=bounds, method="trf")
    except ValueError:
        return rho, w
    r, ww = sol.x[:n], sol.x[n:]
    return r[ww > 0], ww[ww > 0]


def _eval_expsum(rho, w, K1):
    return (w[None, :] * rho[None, :] ** np.arange(K1)[:, None]).sum(1)


# ===========================================================================
# Reduced runs
# ===========================================================================

@dataclass
class ReducedRun:
    """A reduced-model trajectory; index t is global step epoch + t."""
    name: str
    epoch: int
    lr: float
    x: np.ndarray
    y: np.ndarray
    S: np.ndarray
    g: np.ndarray
    step: np.ndarray
    modes: dict = field(default_factory=dict)

    @property
    def thresh(self):
        return 2.0 / self.lr


def _coeffs(run, epoch, empirical_coeffs):
    """(alpha_of, beta_of): per-global-step lookups.
    False -> held at their epoch values; True -> the run's per-step arrays;
    (alpha_arr, beta_arr) -> those arrays (clamped at the end), None entries
    held at the epoch value."""
    alpha0, beta0 = float(run.alpha[epoch]), float(run.beta[epoch])
    if empirical_coeffs is True:
        return (lambda g: run.alpha[g]), (lambda g: run.beta[g])
    if empirical_coeffs is False:
        empirical_coeffs = (None, None)

    def lookup(arr, const):
        if arr is None:
            return lambda g: const
        arr = np.asarray(arr, float)
        return lambda g: arr[min(g, len(arr) - 1)]
    return lookup(empirical_coeffs[0], alpha0), lookup(empirical_coeffs[1], beta0)


def _package(run, name, epoch, xs, ys, alpha_of, beta_of, modes=None, period2=True):
    """S and g on the scheme convention, g with the coefficients the model used.
    period2=False for the ODE, whose x is a magnitude envelope (S = 2/eta + y)."""
    step = epoch + np.arange(len(xs))
    gstep = np.clip(step, 0, len(run.u_dot_gradS) - 1)
    S = run.thresh + ys + (run.u_dot_gradS[gstep] * xs if period2 else 0.0)
    a = np.array([alpha_of(g) for g in gstep])
    b = np.array([beta_of(g) for g in gstep])
    return ReducedRun(name=name, epoch=epoch, lr=run.lr, x=xs, y=ys, S=S,
                      g=conserved_g(a, b, xs, ys), step=step, modes=modes or {})


def _x_update(run, x, y, g, along_u, rotation):
    x_new = -x * (1.0 + run.lr * y)
    if along_u:
        x_new = x_new - 0.5 * run.lr * run.u_dot_gradS[g] * x * x
    if rotation:
        x_new = run.u_overlap[g] * x_new
    return x_new


def _simulate(run, epoch, steps, scheme="gd", *, empirical_coeffs=False,
              along_u=False, rotation=False, name="reduced"):
    """The discrete base map with the chosen relaxations."""
    x, y = float(run.x(scheme)[epoch]), float(run.y(scheme)[epoch])
    alpha_of, beta_of = _coeffs(run, epoch, empirical_coeffs)
    n = len(run.alpha)
    xs, ys = np.empty(steps + 1), np.empty(steps + 1)
    xs[0], ys[0] = x, y
    for t in range(steps):
        g = min(epoch + t, n - 1)
        x, y = (_x_update(run, x, y, g, along_u, rotation),
                y + run.lr * (alpha_of(g) - beta_of(g) * x * x / 2.0))
        xs[t + 1], ys[t + 1] = x, y
    return _package(run, name, epoch, xs, ys, alpha_of, beta_of)


def simulate_fully_simplified(run, epoch, steps, scheme="gd", continuous=True):
    """All five approximations. continuous=True: the ODE X' = XY,
    Y' = alpha - beta X^2/2 over eta*steps of time (g conserved; X is the
    magnitude envelope). continuous=False: the discrete map."""
    if not continuous:
        return _simulate(run, epoch, steps, scheme, name="fully_simplified_discrete")
    x0, y0 = float(run.x(scheme)[epoch]), float(run.y(scheme)[epoch])
    alpha, beta = float(run.alpha[epoch]), float(run.beta[epoch])
    eta = run.lr
    sol = solve_ivp(lambda _t, s: [s[0] * s[1], alpha - beta * s[0] ** 2 / 2.0],
                    (0.0, eta * steps), [abs(x0), y0], t_eval=eta * np.arange(steps + 1),
                    method="RK45", rtol=1e-8, atol=1e-10)
    return _package(run, "fully_simplified_ode", epoch, sol.y[0], sol.y[1],
                    lambda g: alpha, lambda g: beta, period2=False)


def simulate_discrete(run, epoch, steps, scheme="gd"):
    return _simulate(run, epoch, steps, scheme, name="discrete")


def simulate_empirical_coeffs(run, epoch, steps, scheme="gd"):
    return _simulate(run, epoch, steps, scheme, empirical_coeffs=True, name="empirical_coeffs")


def simulate_along_u(run, epoch, steps, scheme="gd", empirical_coeffs=False):
    return _simulate(run, epoch, steps, scheme, along_u=True,
                     empirical_coeffs=empirical_coeffs, name="along_u")


def simulate_rotation(run, epoch, steps, scheme="gd", empirical_coeffs=False):
    return _simulate(run, epoch, steps, scheme, rotation=True,
                     empirical_coeffs=empirical_coeffs, name="rotation")


# ===========================================================================
# nabla_S-decay models (H nabla_S != 0)
# ===========================================================================

def _split_modes(y0, lambdas, p, eta, seed_mode, t_elapsed):
    """Distribute the seed offset y0 over modes.
    "p"      : y_i = p_i y0 (the onset limit).
    "linear" : the saturating-drive distribution t_elapsed steps after onset,
               y_i proportional to (p_i / lambda_i)(1 - (1 - eta lambda_i)^t),
               with the lambda -> 0 limit p_i eta t."""
    if seed_mode == "p":
        return p * y0
    x = eta * lambdas
    small = np.abs(x) < 1e-12
    weight = np.where(small, p * eta * t_elapsed,
                      p * (1.0 - (1.0 - x) ** t_elapsed) / np.where(small, 1.0, lambdas))
    s = weight.sum()
    return (weight / s if s > 0 else p) * y0


def simulate_nablaS(run, epoch, steps, lambdas, p, scheme="gd", empirical_coeffs=False,
                    along_u=False, rotation=False, seed_mode="p", onset_step=0,
                    freeze_alpha=None, name="nablaS"):
    """Multi-mode model:
        x_{t+1}   = -x_t (1 + eta y_t)            [+ along-u / rotation]
        y_{i,t+1} = (1 - eta lambda_i) y_{i,t} + eta p_i (alpha - beta x_t^2 / 2)
        y_t       = sum_i y_{i,t}
    seed_mode / onset_step: see _split_modes (t_elapsed = epoch - onset_step).
    freeze_alpha: hold alpha at its current value once the model's own y reaches its
    first "peak" (the first oscillation's sharpness maximum) or first downward
    "crossing" of 0 (S back below 2/eta); None never holds it. modes["alpha"] is the
    alpha used, modes["alpha_freeze_step"] the global step it was held from."""
    lambdas = np.asarray(lambdas, float)
    p = np.asarray(p, float) / np.sum(p)
    x, y0 = float(run.x(scheme)[epoch]), float(run.y(scheme)[epoch])
    alpha_of, beta_of = _coeffs(run, epoch, empirical_coeffs)
    n = len(run.alpha)
    xs, ys, alphas = np.empty(steps + 1), np.empty(steps + 1), np.empty(steps + 1)
    yi = np.empty((steps + 1, len(lambdas)))
    ymodes = _split_modes(y0, lambdas, p, run.lr, seed_mode, max(epoch - onset_step, 0))
    xs[0], yi[0], ys[0] = x, ymodes, ymodes.sum()
    frozen, freeze_step, rising = None, None, False
    for t in range(steps):
        g = min(epoch + t, n - 1)
        alphas[t] = alpha_of(g) if frozen is None else frozen
        drive = alphas[t] - beta_of(g) * x * x / 2.0
        x = _x_update(run, x, ymodes.sum(), g, along_u, rotation)
        ymodes = (1.0 - run.lr * lambdas) * ymodes + run.lr * p * drive
        xs[t + 1], yi[t + 1], ys[t + 1] = x, ymodes, ymodes.sum()
        if freeze_alpha and frozen is None:
            turned = ys[t + 1] < ys[t] if freeze_alpha == "peak" else ys[t + 1] < 0 <= ys[t]
            if rising and turned:
                frozen, freeze_step = alphas[t], epoch + t
            rising = rising or ys[t + 1] > ys[t]
    alphas[steps] = alpha_of(min(epoch + steps, n - 1)) if frozen is None else frozen
    return _package(run, name, epoch, xs, ys, lambda g: alphas[g - epoch], beta_of,
                    modes={"y_i": yi, "lambdas": lambdas, "p": p, "alpha": alphas,
                           "alpha_freeze_step": freeze_step})


def simulate_nablaS_from_curve(run, epoch, steps, m, scheme="gd", probe_step=None, **kw):
    """Invert the decay curve at probe_step (default: nearest epoch) into m modes
    and run simulate_nablaS. Returns (ReducedRun, NablaSFit)."""
    if probe_step is None:
        probe_step = min(run.decay_curves, key=lambda s: abs(s - epoch))
    fit = nablaS_invert(np.asarray(run.decay_curves[probe_step], float), run.lr, m)
    red = simulate_nablaS(run, epoch, steps, fit.lambdas, fit.p, scheme=scheme,
                          name=f"nablaS_m{len(fit.lambdas)}", **kw)
    return red, fit


# ===========================================================================
# Theoretical alpha
# ===========================================================================
# The drive keeping sharpness on a straight line is alpha_t = alpha_gd +
# sum_i lambda_i y_{i,t}, the modes evolving under the reduced update with x = 0:
# alpha_t from the nabla_S spectrum plus one onset rate, no per-step measurement.

def simulate_alpha(lambdas, p, alpha0, eta, steps):
    """alpha_t = alpha0 + sum_i lambda_i y_i,  y_{i,t+1} = (1 - eta lambda_i) y_i
    + eta p_i alpha_t, from y_i = 0. Returns alpha_0..alpha_{steps-1}."""
    lam = np.asarray(lambdas, float)
    p = np.asarray(p, float) / np.sum(p)
    yi, alpha = np.zeros(len(lam)), np.empty(steps)
    for t in range(steps):
        alpha[t] = alpha0 + float(lam @ yi)
        yi = (1.0 - eta * lam) * yi + eta * p * alpha[t]
    return alpha


def theoretical_alpha(run, lambdas, p, onset_step=0, alpha0=None, steps=None, freeze_traj="gd"):
    """The theoretical drive on the run's step axis. base: simulate_alpha from
    onset_step, alpha0 defaulting to the slope of GD's slow sharpness
    (alpha_gd_from_sharpness). variant: base held constant from the first
    downward crossing of 2/eta. Returns dict(step, base, variant, freeze_step, alpha0)."""
    steps = run.steps - onset_step if steps is None else steps
    if alpha0 is None:
        alpha0 = alpha_gd_from_sharpness(run, freeze_traj, start=onset_step)
    base = simulate_alpha(lambdas, p, alpha0, run.lr, steps)
    fz = first_subthreshold_crossing(run, freeze_traj, start=onset_step)
    variant = base.copy()
    if fz is not None and onset_step <= fz < onset_step + steps:
        variant[fz - onset_step:] = base[fz - onset_step]
    return dict(step=onset_step + np.arange(steps), base=base, variant=variant,
                freeze_step=fz, alpha0=alpha0)
