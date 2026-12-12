"""
Two eigenvalues at the edge of stability: train to the edge, keep running GD while
measuring the top two Hessian eigenvalues every step, and once both have reached
2/eta probe the 2x2 edge block and its third derivatives; then test the
two-eigenvalue model against the measurements.

    out = run(L, theta0, lr, steps=30000, both_steps=3000, probe_every=100)
    res = analyze(out, Ks=(0, 1, 2, 4))
    print(report(res))
    sim = simplified.simulate_two_mode(out, seed_probe(out, res), steps)   # the reduced model
    print(two_mode_summary(out, sim))

Model. u1, u2 are the top two eigenvectors, x_j,t = (-1)^t a_j + m_j, and
T_ijk = nabla^3 L(u_i, u_j, u_k), with c_j = T_jjj, gamma1 = T112, gamma2 = T122.

    Q  = (eta/4) [2 a1 a2 (g1^2 + g2^2) + g1 (c1 + g2) a1^2 + g2 (c2 + g1) a2^2]
    P1 <H11> - 2/eta = (a2/a1) Q,    <H22> - 2/eta = (a1/a2) Q
    P2 (<H11> - 2/eta) / (<H22> - 2/eta) = <a2^2> / <a1^2>
    P3 <(S1 + S2)/2> - 2/eta = (a1^2 + a2^2) / (2 a1 a2) Q
    P4 (H2(theta_t) - H2(theta_t+1)) / 2 = E,   E_ij = sum_k T_ijk a_k
    P5 <lambda_max> = (lambda_max(Hbar + E) + lambda_max(Hbar - E)) / 2,
       Hbar = diag(<H11>, <H22>)

Window averages use <a_i a_j>: a1^2 -> <a1^2>, a1 a2 -> <a1 a2>, and the ratio
a2/a1 -> sign(<a1 a2>) sqrt(<a2^2>/<a1^2>), so P1's two predictions divide to P2's.
The coefficients are averaged over the window's probes.

Step t of `track` is counted from the end of the approach (global step
approach_steps + t). A two-step average at index t is the mean over steps t, t+1.
A probe at step t uses the pair (t, t+1), so it sits at two-step index t.

topk_summary / format_topk work on a plain `train` record of the top-k eigenvalues
(no probes): how many of them are at EOS, and whether the average of the top m sits
above 2/eta.
"""

import time

import numpy as np
import torch

from eos_decay.analysis import find_extrema
from eos_decay.gather import Precision
from eos_decay.train import train, staged


# ===========================================================================
# Measurement
# ===========================================================================

def _block(L, theta, U):
    """The 2x2 block u_i^T H(theta) u_j."""
    HU = torch.stack(L.point(theta).hvps([U[:, 0], U[:, 1]]), dim=1)
    return (U.T @ HU).cpu().numpy()


def _third_fd(L, mid, U, eps):
    """T[i, j, k] = u_i^T [H(mid + eps u_k) - H(mid - eps u_k)] u_j / (2 eps)."""
    return np.stack([(_block(L, mid + eps * U[:, k], U) - _block(L, mid - eps * U[:, k], U))
                     / (2 * eps) for k in range(2)], axis=-1)


def _block_gradients(P, U):
    """At the Point P: T[i, j, k] = nabla^3 L(u_i, u_j, u_k) by autograd, and the
    drive, coupling and curvature of the slow block offsets. With G_kl = grad H_kl =
    nabla^3 L(u_k, u_l, .) for kl = 11, 12, 22 and G_perp its part outside span(U):
    alpha_kl = -grad L . G_perp_kl, beta_kl,mn = G_perp_kl . G_perp_mn and
    GHG_kl,mn = G_perp_kl . H G_perp_mn."""
    g = [P.third(U[:, i], [U[:, 0], U[:, 1]]) for i in range(2)]      # g[i][j] = grad H_ij
    T = np.stack([(U.T @ torch.stack(g[i], dim=1)).T.cpu().numpy() for i in range(2)])
    G = torch.stack([g[0][0], g[0][1], g[1][1]], dim=1)
    G = G - U @ (U.T @ G)
    HG = torch.stack(P.hvps([G[:, i] for i in range(3)]), dim=1)
    return (T, (-(P.grad @ G)).cpu().numpy(), (G.T @ G).cpu().numpy(),
            (G.T @ HG).cpu().numpy())


def _probe(L, theta_t, theta_next, U_ref, eps, dtype):
    """Everything measured at the pair (t, t+1), in dtype. U_ref (n, 2) is the
    previous probe's eigenvectors (sign reference and warm start). Returns (record, U)."""
    th0, th1, ref = theta_t.to(dtype), theta_next.to(dtype), U_ref.to(dtype)
    mid = (th0 + th1) / 2
    P = L.point(mid)
    vals, U = P.spectrum(2, ref)
    T_ad, alpha, beta, GHG = _block_gradients(P, U)
    rec = dict(
        a=(0.5 * U.T @ (th0 - th1)).cpu().numpy(),             # signed amplitudes
        mid_vals=vals.cpu().numpy(),                           # eigenvalues at the midpoint
        rot=(ref.T @ U).cpu().numpy(),                         # u_prev,i . u_j
        H2=np.stack([_block(L, th0, U), _block(L, th1, U)]),   # [s, i, j], s = t, t+1
        T_fd=np.stack([_third_fd(L, mid, U, e) for e in eps]), # [eps, i, j, k]
        T_ad=T_ad,                                             # [i, j, k]
        alpha=alpha,                                           # [kl], kl = 11, 12, 22
        beta=beta,                                             # [kl, mn]
        GHG=GHG,                                               # [kl, mn]
    )
    return rec, U


def track(L, theta, lr, steps, *, both_steps=3000, tol=0.05, dense_frac=0.95, measure_every=50,
          probe_every=100, eps=(1e-4, 1e-3, 1e-2), probe_dtype="float64", precision=None,
          u=None, report_every=None):
    """GD from theta for at most `steps` steps, measuring the top two eigenvalues.

    dense_frac    : eigenvalues every step while the last two-step-averaged lambda_1
                    is >= dense_frac * 2/lr;
    measure_every : otherwise at both steps of the pair (t, t+1) whenever
                    t % measure_every == 0. Every probe pair is measured too.
    both_steps, tol : probing starts at the first two-step-averaged lambda_2 >= 2/lr;
                    the run stops both_steps after that, or after the last later
                    lambda_2 < (1 - tol) 2/lr (as analyze's arrival).
    probe_every   : probe the pair (t, t+1) every this many steps from then on.
    eps           : finite-difference steps for the third derivatives.
    probe_dtype   : dtype of the probes (midpoint eigensolve, H2 blocks, T).
    precision     : gather.Precision (or dict): state, gd (eigensolves), grad.
    u             : warm start for the first eigensolve.
    """
    prec = Precision.of(precision)
    probe_dtype = getattr(torch, probe_dtype) if isinstance(probe_dtype, str) else probe_dtype
    thresh = 2.0 / lr
    theta = theta.to(prec.state)
    U = None if u is None else u.to(prec.state)
    lam, loss = np.full((steps, 2), np.nan), np.full(steps, np.nan)
    probes, U_probe = [], None
    probe_start, stop_at, rows, diverged, dense = None, steps, 0, False, False
    t0 = time.time()

    for t in range(steps):
        if t >= stop_at:
            break
        probing = probe_start is not None
        measured = dense or t % measure_every < 2 or (probing and t % probe_every < 2)
        P = L.point(theta, prec.gd, prec.grad)
        try:
            if measured:
                vals, U = P.spectrum(2, U)
                lam[t] = vals.cpu().numpy()
            loss[t] = P.loss
        except RuntimeError:                                # eigensolve on a blown-up loss
            diverged = True
            break
        rows = t + 1
        if not np.isfinite(loss[t]):
            diverged = True
            break
        l1, l2 = lam[t - 1:t + 1].mean(0) if t > 0 else (np.nan, np.nan)   # NaN compares False
        if measured and np.isfinite(l1):
            dense = l1 >= dense_frac * thresh
        if not probing and l2 >= thresh:
            probe_start, stop_at = t + 1, min(steps, t + 1 + both_steps)
        elif probing and l2 < (1 - tol) * thresh:
            stop_at = min(steps, t + 1 + both_steps)

        dtheta = -lr * P.grad
        if probing and t % probe_every == 0:
            rec, U_probe = _probe(L, theta, theta + dtheta, U if U_probe is None else U_probe,
                                  eps, probe_dtype)
            probes.append({"step": t, **rec})
        theta = theta + dtheta
        if report_every and (t + 1) % report_every == 0:
            print(f"  step {t + 1:6d}  loss {loss[t]:.4g}  lambda {lam[t - 1:t + 1].mean(0)} "
                  f"(2/lr = {thresh:.2f})  {len(probes)} probes  {time.time() - t0:.0f}s",
                  flush=True)

    out = dict(step=np.arange(rows), lam=lam[:rows], loss=loss[:rows], lr=lr,
               eps=np.asarray(eps, float), probe_start=probe_start, diverged=diverged, tol=tol,
               dense_frac=dense_frac, measure_every=measure_every, probe_every=probe_every,
               both_steps=both_steps,
               probe_dtype=str(probe_dtype).replace("torch.", ""))
    for key in ("step", "a", "mid_vals", "rot", "H2", "T_fd", "T_ad", "alpha", "beta", "GHG"):
        out[f"p_{key}"] = np.array([p[key] for p in probes])
    return out


def run(L, theta, lr, steps, *, approach_steps=30000, approach_frac=0.95, approach_every=None,
        precision=None, **track_kw):
    """GD from theta to the first measured lambda_1 >= approach_frac * 2/lr (top two
    eigenvalues on a staged cadence, in precision.approach), then `track` from there.
    Returns track's dict plus the approach's step, eigs, loss and length."""
    prec = Precision.of(precision)
    approach = train(L, theta.to(prec.approach), lr, approach_steps, stop_frac=approach_frac,
                     measure_every=approach_every or staged(lr, fracs=(0.9,), sizes=(100, 10)),
                     k=2)
    if not approach.reached:
        raise RuntimeError(f"lambda_1 did not reach {approach_frac} * 2/lr within "
                           f"{approach_steps} steps")
    out = track(L, approach.theta, lr, steps, precision=prec, u=approach.u, **track_kw)
    out.update(approach_steps=len(approach.step) - 1, approach_step=approach.step,
               approach_eigs=approach.eigs, approach_loss=approach.loss,
               precision=prec.names())
    return out


# ===========================================================================
# Windows
# ===========================================================================

def two_step(v):
    """Mean over consecutive steps (NaN where either is unmeasured)."""
    v = np.asarray(v, float)
    return 0.5 * (v[:-1] + v[1:])


def arrival(avg, thresh, tol):
    """First index where avg >= thresh and avg stays >= (1 - tol) thresh from there to
    the end, or None."""
    ok = np.isfinite(avg)
    below = np.flatnonzero(ok & (avg < (1 - tol) * thresh))
    start = below[-1] + 1 if len(below) else 0
    hits = np.flatnonzero(ok & (avg >= thresh) & (np.arange(len(avg)) >= start))
    return int(hits[0]) if len(hits) else None


def cycle_starts(avg, start, end, min_separation, prominence):
    """[start] followed by the slow troughs of avg in (start, end): window K starts at
    entry K, i.e. after dropping K oscillation cycles. Unmeasured steps are filled
    by interpolation."""
    idx = np.arange(len(avg))
    ok = np.isfinite(avg)
    filled = np.interp(idx, idx[ok], avg[ok])[:end]
    troughs = find_extrema(filled, "min", start=start + 1, min_separation=min_separation,
                           prominence=prominence)
    return [start] + troughs.tolist()


def _step_stats(avg, a, b, thresh):
    """Two-step-averaged offsets from 2/eta over [a, b): (lambda1 + lambda2)/2,
    lambda_max = lambda1, lambda2."""
    s = avg[a:b]
    s = s[np.isfinite(s).all(1)]
    if len(s) == 0:
        return dict(n_steps=0, mean=np.nan, lmax=np.nan, l2=np.nan)
    return dict(n_steps=len(s), mean=float(s.mean() - thresh), lmax=float(s[:, 0].mean() - thresh),
                l2=float(s[:, 1].mean() - thresh))


# ===========================================================================
# Probes and predictions
# ===========================================================================

def probe_quantities(out, eps_index=None, gap_tol=1e-3):
    """Per-probe arrays from track's output, with T from the finite differences at
    eps[eps_index] (default the middle eps). gamma1 and gamma2 each appear twice in
    T (T112 = T121, T122 = T221) and are their means.

    Gauge: probes far apart share no eigenvector signs (the eigenvectors rotate
    within the edge subspace), so each u_j is flipped to make c_j = T_jjj >= 0,
    i.e. lambda_j grows along +u_j. Window averages of a and T are taken in this
    gauge; sign(a1 a2) is the relative phase with respect to it.

    flag marks probes with midpoint gap lambda1 - lambda2 < gap_tol * 2/eta.
    overlap (min_j |u_prev,j . u_j|) is kept for information."""
    eps = out["eps"]
    ie = len(eps) // 2 if eps_index is None else eps_index
    sg = np.sign(out["p_T_fd"][:, ie, [0, 1], [0, 1], [0, 1]])          # sign of c_j
    sg[sg == 0] = 1
    s3 = sg[:, :, None, None] * sg[:, None, :, None] * sg[:, None, None, :]
    T, Tad, a = out["p_T_fd"][:, ie] * s3, out["p_T_ad"] * s3, out["p_a"] * sg
    Tfd = out["p_T_fd"] * s3[:, None]
    H2 = out["p_H2"] * (sg[:, :, None] * sg[:, None, :])[:, None]
    c1, c2 = T[:, 0, 0, 0], T[:, 1, 1, 1]
    g1 = 0.5 * (T[:, 0, 0, 1] + T[:, 0, 1, 0])
    g2 = 0.5 * (T[:, 0, 1, 1] + T[:, 1, 1, 0])
    a1, a2 = a[:, 0], a[:, 1]
    E_pred = np.empty((len(a), 2, 2))
    E_pred[:, 0, 0] = c1 * a1 + g1 * a2
    E_pred[:, 0, 1] = E_pred[:, 1, 0] = g1 * a1 + g2 * a2
    E_pred[:, 1, 1] = g2 * a1 + c2 * a2
    mv = out["p_mid_vals"]
    overlap = np.abs(out["p_rot"][:, [0, 1], [0, 1]]).min(axis=1)
    scale = np.abs(T).max(axis=(1, 2, 3))
    return dict(
        step=out["p_step"], a=a, c1=c1, c2=c2, g1=g1, g2=g2,
        H=0.5 * (H2[:, 0] + H2[:, 1])[:, [0, 1], [0, 1]],     # two-step diag (H11, H22)
        E_meas=0.5 * (H2[:, 0] - H2[:, 1]), E_pred=E_pred,
        gap=mv[:, 0] - mv[:, 1], overlap=overlap,
        flag=mv[:, 0] - mv[:, 1] < gap_tol * 2.0 / out["lr"],
        # consistency checks, each relative
        g1_pair=np.abs(T[:, 0, 0, 1] - T[:, 0, 1, 0]) / np.abs(g1),
        g2_pair=np.abs(T[:, 0, 1, 1] - T[:, 1, 1, 0]) / np.abs(g2),
        eps_spread=np.abs(Tfd - T[:, None]).max(axis=(2, 3, 4)) / scale[:, None],
        fd_vs_ad=np.abs(Tfd - Tad[:, None]).max(axis=(2, 3, 4)) / scale[:, None],
        eps=eps, eps_index=ie,
    )


def predict(pq, sel, lr, step_stats):
    """P1-P5 and the diagnostics over the probes `sel` (boolean mask), against the
    window's per-step two-step averages step_stats. Returns (rows, diag): rows are
    (name, measured, predicted, is_offset); None if fewer than two probes."""
    if sel.sum() < 2:
        return None
    thresh = 2.0 / lr
    a = pq["a"][sel]
    A11, A22, A12 = np.mean(a[:, 0] ** 2), np.mean(a[:, 1] ** 2), np.mean(a[:, 0] * a[:, 1])
    c1, c2, g1, g2 = (float(pq[k][sel].mean()) for k in ("c1", "c2", "g1", "g2"))
    Q = lr / 4 * (2 * A12 * (g1 ** 2 + g2 ** 2) + g1 * (c1 + g2) * A11 + g2 * (c2 + g1) * A22)
    rho = np.sign(A12) * np.sqrt(A22 / A11)                    # a2 / a1
    Hm = pq["H"][sel].mean(0)
    H = Hm - thresh
    Hbar = np.diag(Hm)

    def p5(E):
        return float(np.mean([0.5 * (np.linalg.eigvalsh(Hbar + e)[-1]
                                     + np.linalg.eigvalsh(Hbar - e)[-1]) for e in E]) - thresh)

    p3 = (A11 + A22) / (2 * A12) * Q
    rows = [
        ("P1 <H11> - 2/eta", H[0], rho * Q, True),
        ("P1 <H22> - 2/eta", H[1], Q / rho, True),
        ("P2 (<H11>-2/eta)/(<H22>-2/eta)", H[0] / H[1], A22 / A11, False),
        ("P3 <(l1+l2)/2> - 2/eta", step_stats["mean"], p3, True),
        ("P3 <(H11+H22)/2> - 2/eta (probes)", H.mean(), p3, True),
        ("P5 <lmax> - 2/eta, E measured", step_stats["lmax"], p5(pq["E_meas"][sel]), True),
        ("P5 <lmax> - 2/eta, E from T", step_stats["lmax"], p5(pq["E_pred"][sel]), True),
    ]
    Em, Ep = pq["E_meas"][sel], pq["E_pred"][sel]
    ratio = np.abs(a[:, 1] / a[:, 0])
    phase = np.sign(A12)
    rms1, rms2 = np.sqrt(A11), np.sqrt(A22)
    diag = dict(
        n_probes=int(sel.sum()), Q=Q, A11=A11, A22=A22, A12=A12, c1=c1, c2=c2, g1=g1, g2=g2,
        c1_over_g1=abs(c1 / g1), c2_over_g2=abs(c2 / g2),
        c1a1_over_g1a2=abs(c1 * rms1 / (g1 * rms2)), c2a2_over_g2a1=abs(c2 * rms2 / (g2 * rms1)),
        cond_lhs=abs(c1 * g1 + c2 * g2), cond_rhs=g1 ** 2 + g2 ** 2,
        phase=phase, phase_frac=float(np.mean(np.sign(a[:, 0] * a[:, 1]) == phase)),
        ratio_mean=float(ratio.mean()), ratio_cv=float(ratio.std() / ratio.mean()),
        amp_ratio=min(rms1, rms2) / max(rms1, rms2),
        P4_rel_err=float(np.median(np.linalg.norm(Ep - Em, axis=(1, 2))
                                   / np.linalg.norm(Em, axis=(1, 2)))),
        P4_slope=float((Ep * Em).sum() / (Em * Em).sum()),     # least squares E_pred = s E_meas
        g1_pair=float(np.median(pq["g1_pair"][sel])), g2_pair=float(np.median(pq["g2_pair"][sel])),
        eps_spread=np.median(pq["eps_spread"][sel], axis=0), fd_vs_ad=np.median(pq["fd_vs_ad"][sel], axis=0),
    )
    return rows, diag


def analyze(out, Ks=(0, 1, 2, 4), tol=0.05, min_separation=10, prominence=2e-3, osc_ratio=0.1,
            eps_index=None, gap_tol=1e-3):
    """Arrivals, windows and predictions for one `track`/`run` output.

    tol           : an eigenvalue is at EOS from the first two-step average >= 2/eta
                    after which it never drops below (1 - tol) 2/eta.
    min_separation, prominence : trough detection for the oscillation cycles
                    (prominence in units of 2/eta).
    osc_ratio     : both modes count as oscillating if rms|a_min| / rms|a_max| >= this.
    eps_index, gap_tol : see probe_quantities (flagged probes are excluded).

    Windows: "one" = [T1, T2) (lambda_1 at EOS, lambda_2 not yet), "both" = [T2, end),
    and for each K the window after dropping K cycles (troughs of lambda_1 resp.
    lambda_2 after the arrival)."""
    lr = float(out["lr"])
    thresh = 2.0 / lr
    avg = two_step(out["lam"])
    T1, T2 = arrival(avg[:, 0], thresh, tol), arrival(avg[:, 1], thresh, tol)
    end = len(avg)
    pq = probe_quantities(out, eps_index, gap_tol) if len(out["p_step"]) else None
    prom = prominence * thresh
    windows, cycles = {}, {}
    spans = {"one": (T1, T2 if T2 is not None else end, 0), "both": (T2, end, 1)}
    for name, (a, b, j) in spans.items():
        if a is None:
            continue
        cycles[name] = cycle_starts(avg[:, j], a, b, min_separation, prom)
        windows[name] = {}
        for K in Ks:
            if K >= len(cycles[name]):
                windows[name][K] = None
                continue
            w = dict(start=cycles[name][K], end=b)
            w.update(_step_stats(avg, w["start"], b, thresh))
            if name == "both" and pq is not None:
                sel = (pq["step"] >= w["start"]) & (pq["step"] < b) & ~pq["flag"]
                w["predict"] = predict(pq, sel, lr, w)
            windows[name][K] = w
    both0 = windows.get("both", {}).get(Ks[0])
    pred0 = both0.get("predict") if both0 else None
    return dict(lr=lr, thresh=thresh, T1=T1, T2=T2, end=end, avg=avg, probes=pq, Ks=list(Ks),
                windows=windows, cycles=cycles, approach_steps=out.get("approach_steps", 0),
                diverged=bool(out["diverged"]),
                both_oscillate=bool(pred0 and pred0[1]["amp_ratio"] >= osc_ratio),
                gap_flag=avg[:, 0] - avg[:, 1] < gap_tol * thresh)


# ===========================================================================
# Two-mode simulation against the run (simplified.simulate_two_mode)
# ===========================================================================

def seed_probe(out, res, K=1, after=0.0):
    """Index of the first probe in the both-at-EOS window after dropping K cycles,
    plus a fraction `after` of the rest of the window; None without one."""
    w = res["windows"].get("both", {}).get(K)
    if w is None:
        return None
    start = w["start"] + after * (w["end"] - w["start"])
    idx = np.flatnonzero(out["p_step"] >= start)
    return int(idx[0]) if len(idx) else None


def two_mode_summary(out, sim):
    """Two-step-averaged offsets from 2/eta over the simulation's span, measured and
    simulated: (lambda1 + lambda2)/2, lambda_max, lambda2."""
    th = 2.0 / float(out["lr"])
    avg, s2 = two_step(out["lam"]), two_step(sim["lam"])
    a = int(sim["step"][0])
    n = min(len(s2), len(avg) - a)
    meas, s2 = avg[a:a + n], s2[:n]
    ok = np.isfinite(meas).all(1)
    row = dict(seed_step=a, steps=n, follow=sim["follow"], decay=sim["decay"])
    for name, m, sm in (("mean", meas.mean(1), s2.mean(1)), ("lmax", meas[:, 0], s2[:, 0]),
                        ("l2", meas[:, 1], s2[:, 1])):
        row[f"meas_{name}"], row[f"sim_{name}"] = float(m[ok].mean() - th), float(sm.mean() - th)
    return row


def _variant(sim):
    return ("follow" if sim["follow"] else "frozen") + (", decay" if sim["decay"] else "")


def format_two_mode(rows):
    """A two_mode_summary row per line."""
    head = f"{'seed':>6s} {'steps':>6s} {'model':>14s} " + " ".join(
        f"{k:>11s}" for k in ("meas mean", "sim mean", "meas lmax", "sim lmax", "meas l2", "sim l2"))
    return "\n".join([head] + [
        f"{r['seed_step']:6d} {r['steps']:6d} {_variant(r):>14s} "
        + " ".join(f"{r[k]:+11.4g}" for k in ("meas_mean", "sim_mean", "meas_lmax", "sim_lmax",
                                               "meas_l2", "sim_l2")) for r in rows])


# ===========================================================================
# Report
# ===========================================================================

def report(res):
    """The analysis as text: arrivals, per-window step means, and per K the P1-P5
    table and diagnostics of the both-at-EOS window."""
    th, off = res["thresh"], res["approach_steps"]
    glob = lambda t: "never" if t is None else f"{t} (global {t + off})"
    lines = [f"lr {res['lr']:g}, 2/eta = {th:.4f}",
             f"lambda_1 at EOS from step {glob(res['T1'])}, lambda_2 from {glob(res['T2'])}, "
             f"run ends at {res['end']}" + (" (diverged)" if res["diverged"] else "")]
    pq = res["probes"]
    if pq is not None:
        lines.append(f"{len(pq['step'])} probes, {int(pq['flag'].sum())} flagged (near-degenerate); "
                     f"median eigenvector overlap with the previous probe {np.median(pq['overlap']):.2f}")
    lines.append(f"both modes oscillate visibly: {res['both_oscillate']}")
    for name, label in (("one", "one at EOS"), ("both", "both at EOS")):
        if name not in res["windows"]:
            lines.append(f"\n[{label}] no window")
            continue
        lines.append(f"\n[{label}] two-step-averaged offsets from 2/eta (absolute; relative in brackets)")
        for K, w in res["windows"][name].items():
            if w is None:
                lines.append(f"  K={K}: fewer than {K} cycles")
                continue
            lines.append(f"  K={K}: steps [{w['start']}, {w['end']}) n={w['n_steps']}  "
                         f"(l1+l2)/2: {w['mean']:+.4g} [{w['mean'] / th:+.2e}]  "
                         f"lmax: {w['lmax']:+.4g} [{w['lmax'] / th:+.2e}]  "
                         f"l2: {w['l2']:+.4g} [{w['l2'] / th:+.2e}]")
    for K, w in res["windows"].get("both", {}).items():
        if w is None or w.get("predict") is None:
            continue
        rows, d = w["predict"]
        lines += [f"\n[both at EOS, K={K}] {d['n_probes']} probes",
                  f"  {'':38s}{'measured':>12s}{'predicted':>12s}{'pred/meas':>11s}"]
        lines += [f"  {n:38s}{m:12.4g}{p:12.4g}{p / m:11.3g}" for n, m, p, _ in rows]
        lines += [
            f"  P4: median |E_pred - E_meas| / |E_meas| = {d['P4_rel_err']:.3g}, "
            f"slope E_pred ~ s E_meas: s = {d['P4_slope']:.3g}",
            f"  c1 = {d['c1']:.4g}, c2 = {d['c2']:.4g}, gamma1 = {d['g1']:.4g}, gamma2 = {d['g2']:.4g}, "
            f"Q = {d['Q']:.4g}",
            f"  |c1|/|g1| = {d['c1_over_g1']:.3g}, |c2|/|g2| = {d['c2_over_g2']:.3g};  "
            f"|c1 a1|/|g1 a2| = {d['c1a1_over_g1a2']:.3g}, |c2 a2|/|g2 a1| = {d['c2a2_over_g2a1']:.3g}",
            f"  |c1 g1 + c2 g2| = {d['cond_lhs']:.4g} vs g1^2 + g2^2 = {d['cond_rhs']:.4g}  "
            f"(sufficient condition {'holds' if d['cond_lhs'] < d['cond_rhs'] else 'fails'})",
            f"  phase sign(a1 a2) (gauge c_j > 0) = {d['phase']:+.0f} on {d['phase_frac']:.0%} of probes;  "
            f"|a2/a1| mean {d['ratio_mean']:.3g}, CV {d['ratio_cv']:.2f};  "
            f"rms amplitude ratio {d['amp_ratio']:.3g}",
            f"  T checks: gamma pairs rel. diff {d['g1_pair']:.2e}, {d['g2_pair']:.2e};  "
            f"eps ({', '.join(f'{e:g}' for e in pq['eps'])}): spread vs eps = {pq['eps'][pq['eps_index']]:g} "
            f"{np.array2string(d['eps_spread'], precision=1)}, FD vs autograd "
            f"{np.array2string(d['fd_vs_ad'], precision=1)}",
        ]
    return "\n".join(lines)


# ===========================================================================
# Top-k eigenvalues only (a plain train record, no probes)
# ===========================================================================

def topk_summary(eigs, lr, tol=0.05, burn=500, block=200):
    """From a train record's eigs (steps, k), NaN where unmeasured: per eigenvalue its
    arrival at EOS (as `arrival`) and the fraction of the window its two-step average
    is >= (1 - tol) 2/eta; per m = 1..k the window mean of the top-m average
    (lambda_1 + ... + lambda_m)/m minus 2/eta, its standard error over blocks of
    `block` steps, and the fraction of blocks whose mean is positive. The window runs
    from `burn` steps after lambda_1's arrival to the end."""
    th = 2.0 / lr
    avg = two_step(eigs)
    k = avg.shape[1]
    arrivals = [arrival(avg[:, j], th, tol) for j in range(k)]
    start = (arrivals[0] or 0) + burn
    idx = start + np.flatnonzero(np.isfinite(avg[start:]).all(1))
    w = avg[idx]
    off = np.cumsum(w, axis=1) / np.arange(1, k + 1) - th            # top-m average offsets
    blocks = idx // block
    bmeans = np.array([off[blocks == b].mean(0) for b in np.unique(blocks)])
    return dict(lr=lr, thresh=th, k=k, arrivals=arrivals, start=start, end=len(avg),
                n=len(idx), idx=idx, off=off, block=block, block_step=np.unique(blocks) * block,
                block_means=bmeans, mean=off.mean(0),
                se=bmeans.std(0, ddof=1) / np.sqrt(len(bmeans)) if len(bmeans) > 1 else np.full(k, np.nan),
                frac_pos=(bmeans > 0).mean(0), near_eos=(w >= (1 - tol) * th).mean(0))


def format_topk(summ):
    """topk_summary as text, one line per m."""
    th = summ["thresh"]
    lines = [f"lr {summ['lr']:g}, 2/eta = {th:.4f}; window [{summ['start']}, {summ['end']}), "
             f"{summ['n']} measured pairs, blocks of {summ['block']} steps",
             f"{'m':>3s} {'lambda_m arrives':>17s} {'lambda_m near EOS':>18s} "
             f"{'top-m avg - 2/eta':>18s} {'(relative)':>11s} {'+- se':>9s} {'blocks > 0':>11s}"]
    for m in range(summ["k"]):
        a = summ["arrivals"][m]
        lines.append(f"{m + 1:3d} {'never' if a is None else a:>17} {summ['near_eos'][m]:18.0%} "
                     f"{summ['mean'][m]:+18.4g} {summ['mean'][m] / th:+11.2e} {summ['se'][m]:9.2g} "
                     f"{summ['frac_pos'][m]:11.0%}")
    return "\n".join(lines)
