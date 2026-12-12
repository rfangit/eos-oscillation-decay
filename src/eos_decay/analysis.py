"""
Numerics over a TaylorExp: the empirical side of the analysis (plots.py draws it).

The observable sharpness is S = 2/eta + y + (grad_S . u) x, where x flips sign
every step; so the slow turning points of the oscillation live in y, which is
period-2-free, and are detected there.

  find_extrema, peaks_y, fit_exponential      slow turning points + exponential fit
  conserved_g, g_of                           g = h(z) + y^2/alpha, z = beta x^2/(2 alpha)
  theoretical_peak_decay                      quadratic-approximation peak decay rate
  first_subthreshold_crossing,
  alpha_gd_from_sharpness                     anchors for the theoretical alpha
  reconstruction_error, reconstruction_table  a reduced model vs the empirical sharpness
  edge_summary                                when a train Trace reached 2/lr, and how cleanly
  osc_amplitude                               envelope of a period-2 signal (interventions)
"""

import numpy as np


def find_extrema(sig, kind="max", start=0, min_separation=1, prominence=0.0):
    """Indices i >= start of local maxima (kind="max") or minima of sig, keeping
    those at least `prominence` above the lower adjacent valley, then thinned so
    no two are closer than min_separation (the taller is kept)."""
    s = np.asarray(sig, float) * (1 if kind == "max" else -1)
    n = len(s)
    cand = [i for i in range(max(start, 1), n - 1) if s[i - 1] < s[i] >= s[i + 1]]
    if prominence > 0:
        kept = []
        for j, i in enumerate(cand):
            lo = cand[j - 1] if j > 0 else start
            hi = cand[j + 1] if j + 1 < len(cand) else n - 1
            if s[i] - min(s[lo:i + 1].min(), s[i:hi + 1].min()) >= prominence:
                kept.append(i)
        cand = kept
    if min_separation > 1 and cand:
        thinned = [cand[0]]
        for i in cand[1:]:
            if i - thinned[-1] >= min_separation:
                thinned.append(i)
            elif s[i] > s[thinned[-1]]:
                thinned[-1] = i
        cand = thinned
    return np.array(cand, int)


def peaks_y(run, traj="gd", which="max", **kw):
    """Turning points of y (period-2-free) from the seed step on: (idx, y[idx]).
    which is "max", "min" or "both"; kwargs go to find_extrema."""
    y = run.y(traj)
    kw.setdefault("start", run.seed_step)
    if which == "both":
        idx = np.sort(np.concatenate([find_extrema(y, "max", **kw),
                                      find_extrema(y, "min", **kw)]))
    else:
        idx = find_extrema(y, which, **kw)
    return idx, y[idx]


def fit_exponential(idx, vals):
    """Least-squares |vals| ~ A exp(-rate idx) through log|vals|. Returns
    dict(A, rate, tau, r2, idx, fit); rate is NaN with fewer than two points."""
    idx = np.asarray(idx, float)
    mag = np.abs(np.asarray(vals, float))
    ok = np.isfinite(mag) & (mag > 0) & np.isfinite(idx)
    xi, yi = idx[ok], np.log(mag[ok])
    if len(xi) < 2:
        return dict(A=np.nan, rate=np.nan, tau=np.nan, r2=np.nan,
                    idx=xi, fit=np.full(len(xi), np.nan))
    slope, intercept = np.polyfit(xi, yi, 1)
    yhat = slope * xi + intercept
    ss_tot = np.sum((yi - yi.mean()) ** 2)
    r2 = 1.0 - np.sum((yi - yhat) ** 2) / ss_tot if ss_tot > 0 else np.nan
    return dict(A=float(np.exp(intercept)), rate=float(-slope),
                tau=float(-1.0 / slope) if slope != 0 else np.inf,
                r2=float(r2), idx=xi, fit=np.exp(yhat))


def h_of_z(z):
    """h(z) = z - log z - 1 (NaN for z <= 0)."""
    z = np.asarray(z, float)
    out = np.full_like(z, np.nan)
    pos = z > 0
    out[pos] = z[pos] - np.log(z[pos]) - 1.0
    return out


def conserved_g(alpha, beta, x, y):
    """g = h(z) + y^2/alpha, z = beta x^2 / (2 alpha), elementwise. Conserved by
    the continuous null-space flow; dissipated once H nabla_S != 0."""
    alpha, beta, x, y = (np.asarray(a, float) for a in (alpha, beta, x, y))
    return h_of_z(beta * x ** 2 / (2.0 * alpha)) + y ** 2 / alpha


def g_of(run, traj="gd"):
    """g along a trajectory's (x, y), with the reference's alpha, beta."""
    return conserved_g(run.alpha, run.beta, run.x(traj), run.y(traj))


def theoretical_peak_decay(run, lambdas, p, seed_step=None):
    """Quadratic-approximation peak decay from a nabla_S mode decomposition:

        lambda_avg = 2 alpha_bar sum_i p_i lambda_i / (lambda_i^2 + 2 alpha_bar),

    g decays at eta lambda_avg per step and |y| ~ sqrt(g) at half that. alpha_bar
    is the mean alpha from seed_step (default run.seed_step). Returns dict(
    lambda_avg, g_rate, peak_rate, tau, alpha_bar, alpha_range, sum_p_lambda,
    long_osc_bound); the last two are its fast- and long-oscillation limits,
    each an upper bound on lambda_avg."""
    lam, p = np.asarray(lambdas, float), np.asarray(p, float)
    seed_step = run.seed_step if seed_step is None else seed_step
    alpha_win = np.asarray(run.alpha[seed_step:], float)
    alpha_bar = float(np.mean(alpha_win))
    lambda_avg = float(2.0 * alpha_bar * np.sum(p * lam / (lam ** 2 + 2.0 * alpha_bar)))
    peak_rate = 0.5 * run.lr * lambda_avg
    return dict(lambda_avg=lambda_avg, g_rate=run.lr * lambda_avg, peak_rate=peak_rate,
                tau=1.0 / peak_rate if peak_rate else np.inf, alpha_bar=alpha_bar,
                alpha_range=(float(alpha_win.min()), float(alpha_win.max())),
                sum_p_lambda=float(np.sum(p * lam)),
                long_osc_bound=float(2.0 * alpha_bar * np.sum(p / lam)))


def first_subthreshold_crossing(run, traj="gd", start=0):
    """First step t >= max(start, 1) with S[t] < 2/eta <= S[t-1], or None."""
    below = np.asarray(run.S(traj), float) < run.thresh
    for t in range(max(start, 1), len(below)):
        if below[t] and not below[t - 1]:
            return t
    return None


def alpha_gd_from_sharpness(run, traj="gd", start=0, n_fit=5):
    """Onset sharpening rate: slope of the slow sharpness 2/eta + y over the
    first n_fit steps from `start`, divided by eta."""
    stop = min(run.steps, start + n_fit)
    slope = np.polyfit(np.arange(start, stop, dtype=float),
                       run.thresh + run.y(traj)[start:stop], 1)[0]
    return float(slope / run.lr)


def _items(reduced_runs):
    """{label: ReducedRun} or [ReducedRun] -> [(label, ReducedRun)]."""
    if isinstance(reduced_runs, dict):
        return list(reduced_runs.items())
    return [(r.name, r) for r in reduced_runs]


def reconstruction_error(run, reduced, target="gd", metric="rmse"):
    """RMSE (or MAE) of a ReducedRun's S against the target's over its window."""
    idx = np.arange(int(reduced.step[0]), min(int(reduced.step[-1]), run.steps - 1) + 1)
    d = reduced.S[:len(idx)] - run.S(target)[idx]
    return float(np.mean(np.abs(d))) if metric == "mae" else float(np.sqrt(np.mean(d ** 2)))


def reconstruction_table(run, reduced_runs, target="gd"):
    """[(label, rmse, mae)] sorted best-first."""
    rows = [(lab, reconstruction_error(run, red, target, "rmse"),
             reconstruction_error(run, red, target, "mae"))
            for lab, red in _items(reduced_runs)]
    return sorted(rows, key=lambda r: r[1])


def edge_summary(trace, lr, gap=1.9):
    """For a train Trace with k >= 2: the first measured step with lambda_1 >= 2/lr
    (None if never), the fraction of later measurements with lambda_2 < gap/lr (one
    unstable eigenvalue, as Damian et al. require), and the final loss."""
    step, eigs = trace.sharpness()
    edge = eigs[:, 0] >= 2.0 / lr
    onset = int(step[edge.argmax()]) if edge.any() else None
    single = float((eigs[edge.argmax():, 1] < gap / lr).mean()) if edge.any() else None
    return dict(lr=lr, onset=onset, single_unstable=single, final_loss=float(trace.loss[-1]),
                diverged=trace.diverged)


def osc_amplitude(x):
    """Slow envelope A_t of a period-2 signal such as the step's along-u component
    x_t = dtheta_t . u_t: consecutive samples differ by about 2 A_t, so
    A_t = |x_t - x_{t-1}| / 2 (A_0 repeats A_1)."""
    x = np.asarray(x, float)
    a = np.empty_like(x)
    a[1:] = 0.5 * np.abs(np.diff(x))
    a[0] = a[1]
    return a
