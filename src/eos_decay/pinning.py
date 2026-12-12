"""
Pinning test for two eigenvalues at the edge of stability: GD tracked as in
multi_eigen.track, with a probe at three consecutive steps (t, t+1, t+2) every
probe_every steps once both eigenvalues are at EOS.

    out = run(L, theta0, lr, steps=8000, both_steps=4000, probe_every=50)
    res = analyze(out, Ks=(0, 1, 2, 4))
    print(report(res))

Hypotheses (lam_j: midpoint eigenvalues, d_j = lam_j - 2/eta, w_j = <a_j^2>):
    H0  pinning: sum_j w_j d_j ~ 0 (also c_plane, c_full - 2/eta ~ 0)
    H1  with gap D = lam_1 - lam_2:  d_1 = D w2/(w1+w2),  d_2 = -D w1/(w1+w2),
        mean = D (w2 - w1) / (2 (w1+w2)),  d_1 / (-d_2) = w2/w1
    H2  delta_j^2 = 2 alpha_j / beta_j:  delta_2^2 > delta_1^2 and delta_2^2/delta_1^2 ~ w2/w1
    H3  D/2 ~ <|omega|>/eta, omega the per-step in-plane rotation of the top-2 basis
    H4  K <Z> ~ A - B <(a1^2/2, a2^2/2, a1 a2)>, Z = (d_1, d_2, 0), K = (G^T H G) B^-1

Probe, in probe_dtype; u_j are the top-k eigenvectors of H at m0 = (theta_t + theta_t+1)/2,
sign-aligned with the previous probe's:
    vals0, vals1   top-k eigenvalues at m0 and at m1 = (theta_t+1 + theta_t+2)/2
    a              a_j = 1/2 u_j . v (j = 1..k), v = theta_t - theta_t+1;  vv = |v|^2
    c_full         v^T H(m0) v / |v|^2
    c_seg          (grad L(theta_t) - grad L(theta_t+1)) . v / |v|^2   (gradients only)
    M              Q0^T Q1 for the top-2 planes Q0 (at m0) and Q1 (at m1)
    T              T_ijk = nabla^3 L(u_i, u_j, u_k), i, j, k <= 2
    H2             u_i^T H(theta_s) u_j, i, j <= 2, at s = t, t+1 (flip-block check)
    alpha, B, GHG  g = (grad S1, grad S2, grad H12) by autograd with u held fixed, u1, u2
                   removed:  alpha = -grad L(m0) . g,  B = g_i . g_j,  GHG = g_i . H(m0) g_j
    decay_lam, decay_p   every decay_every-th probe (NaN otherwise): per g_i, the Ritz values and
                   weights (sum 1) of lanczos_m Lanczos steps of P H P from g_i (P removes u1, u2),
                   i.e. g_i^T f(H) g_i / |g_i|^2 ~ sum_k p_ik f(lam_ik): the multi-mode decay
    theta          every save_theta_every-th probe: theta_t (float32), with theta_probe its probe index
"""

import time

import numpy as np
import torch

from eos_decay.gather import Precision
from eos_decay.train import train, staged
from eos_decay.multi_eigen import two_step, arrival, cycle_starts, _step_stats
from eos_decay.simplified import simulate_five_var


# ===========================================================================
# Measurement
# ===========================================================================

def _block(P, Q):
    """u_i^T H u_j for the columns of Q, at the Point P."""
    return (Q.T @ torch.stack(P.hvps([Q[:, 0], Q[:, 1]]), dim=1)).cpu().numpy()


def _lanczos_modes(P, Q, g, m):
    """m Lanczos steps of P_perp H P_perp from g (P_perp removes span(Q)), with full
    reorthogonalization: Ritz values and weights (squared first components, sum 1),
    padded with zero weights if the Krylov space closes early."""
    proj = lambda v: v - Q @ (Q.T @ v)
    V = [g / g.norm()]
    al, be = [], []
    w = proj(P.hvp(V[0]))
    for j in range(m):
        al.append((w @ V[j]).item())
        w = w - al[j] * V[j] - (be[-1] * V[j - 1] if j else 0)
        Vm = torch.stack(V, dim=1)
        w = w - Vm @ (Vm.T @ w)
        b = w.norm().item()
        if j == m - 1 or b <= 1e-10 * abs(al[j]):
            break
        be.append(b)
        V.append(w / b)
        w = proj(P.hvp(V[-1]))
    n = len(al)
    lam, vec = np.linalg.eigh(np.diag(al) + np.diag(be[:n - 1], 1) + np.diag(be[:n - 1], -1))
    return (np.concatenate([lam, np.zeros(m - n)]),
            np.concatenate([vec[0] ** 2, np.zeros(m - n)]))


def _probe(L, th0, th1, th2, U_ref, k, dtype, lanczos_m=1, decay=False):
    """Everything measured at the steps (t, t+1, t+2); U_ref (n, >=2) is the sign
    reference and warm start; decay adds the lanczos_m decay modes of the bulk
    directions (NaN otherwise). Returns (record, eigenvectors at m0)."""
    th0, th1, th2 = (th.to(dtype) for th in (th0, th1, th2))
    m0, m1 = (th0 + th1) / 2, (th1 + th2) / 2
    P0 = L.point(m0)
    vals0, U0 = P0.spectrum(k, U_ref.to(dtype))
    vals1, U1 = L.point(m1).spectrum(k, U0)
    Q, Q1 = U0[:, :2], U1[:, :2]
    v = th0 - th1
    vv = v @ v
    Pt, Pn = L.point(th0), L.point(th1)

    g11, g12 = P0.third(Q[:, 0], [Q[:, 0], Q[:, 1]])                # grad H11 = grad S1, grad H12
    (g22,) = P0.third(Q[:, 1], [Q[:, 1]])                           # grad H22 = grad S2
    grads = {(0, 0): g11, (0, 1): g12, (1, 0): g12, (1, 1): g22}
    T = np.array([[(Q.T @ grads[i, j]).cpu().numpy() for j in range(2)] for i in range(2)])
    G = torch.stack([g11, g22, g12], dim=1)                         # S1, S2, H12
    G = G - Q @ (Q.T @ G)
    HG = torch.stack(P0.hvps([G[:, i] for i in range(3)]), dim=1)

    rec = dict(
        vals0=vals0.cpu().numpy(), vals1=vals1.cpu().numpy(),
        a=(0.5 * U0.T @ v).cpu().numpy(), vv=vv.item(),
        c_full=(v @ P0.hvp(v) / vv).item(),
        c_seg=((Pt.grad - Pn.grad) @ v / vv).item(),
        M=(Q.T @ Q1).cpu().numpy(),
        T=T,
        H2=np.stack([_block(Pt, Q), _block(Pn, Q)]),
        alpha=(-(P0.grad @ G)).cpu().numpy(),
        B=(G.T @ G).cpu().numpy(),
        GHG=(G.T @ HG).cpu().numpy(),
        decay_lam=np.full((3, lanczos_m), np.nan),
        decay_p=np.full((3, lanczos_m), np.nan),
    )
    if decay:
        modes = [_lanczos_modes(P0, Q, G[:, i], lanczos_m) for i in range(3)]
        rec["decay_lam"] = np.array([m[0] for m in modes])
        rec["decay_p"] = np.array([m[1] for m in modes])
    return rec, U0


def track(L, theta, lr, steps, *, both_steps=4000, tol=0.05, dense_frac=0.95, measure_every=50,
          probe_every=50, k=4, probe_dtype="float64", decay_every=None, lanczos_m=20,
          save_theta_every=None, precision=None, u=None, report_every=None):
    """GD from theta for at most `steps` steps, the top two eigenvalues measured every
    step while the two-step lambda_1 >= dense_frac * 2/lr (else a pair every
    measure_every steps). From the first two-step lambda_2 >= 2/lr, a probe every
    probe_every steps (k eigenpairs at the midpoints); the run stops both_steps after
    that, or after the last later lambda_2 < (1 - tol) 2/lr. Every decay_every-th probe
    also takes the bulk decay modes (lanczos_m Lanczos steps per direction), and every
    save_theta_every-th probe saves theta_t (None: never)."""
    prec = Precision.of(precision)
    probe_dtype = getattr(torch, probe_dtype) if isinstance(probe_dtype, str) else probe_dtype
    thresh = 2.0 / lr
    theta = theta.to(prec.state)
    U = None if u is None else u.to(prec.state)
    lam, loss = np.full((steps, 2), np.nan), np.full(steps, np.nan)
    probes, U_probe, held, thetas = [], None, None, []
    probe_start, stop_at, rows, diverged, dense = None, steps, 0, False, False
    t0 = time.time()

    for t in range(steps):
        if t >= stop_at:
            break
        probing = probe_start is not None
        measured = dense or t % measure_every < 2 or (probing and t % probe_every < 3)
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

        nxt = theta - lr * P.grad
        if held is not None:                                # (t-1, t, t+1) complete
            n = len(probes)
            rec, U_probe = _probe(L, *held[1:], nxt, U if U_probe is None else U_probe, k,
                                  probe_dtype, lanczos_m, bool(decay_every) and n % decay_every == 0)
            probes.append({"step": held[0], **rec})
            if save_theta_every and n % save_theta_every == 0:
                thetas.append((n, held[1].detach().float().cpu().numpy()))
            held = None
        if probing and t % probe_every == 0:
            held = (t, theta, nxt)
        theta = nxt
        if report_every and (t + 1) % report_every == 0:
            print(f"  step {t + 1:6d}  loss {loss[t]:.4g}  lambda {lam[t - 1:t + 1].mean(0)} "
                  f"(2/lr = {thresh:.2f})  {len(probes)} probes  {time.time() - t0:.0f}s",
                  flush=True)

    out = dict(step=np.arange(rows), lam=lam[:rows], loss=loss[:rows], lr=lr,
               probe_start=probe_start, diverged=diverged, tol=tol, dense_frac=dense_frac,
               measure_every=measure_every, probe_every=probe_every, both_steps=both_steps, k=k,
               probe_dtype=str(probe_dtype).replace("torch.", ""), decay_every=decay_every,
               lanczos_m=lanczos_m, save_theta_every=save_theta_every)
    keys = ["step", "vals0", "vals1", "a", "vv", "c_full", "c_seg", "M", "T", "H2", "alpha", "B", "GHG"]
    if decay_every:
        keys += ["decay_lam", "decay_p"]
    for key in keys:
        out[f"p_{key}"] = np.array([p[key] for p in probes])
    if thetas:
        out["theta_probe"] = np.array([i for i, _ in thetas])
        out["theta"] = np.stack([th for _, th in thetas])
    return out


def run(L, theta, lr, steps, *, approach_steps=30000, approach_frac=0.95, precision=None,
        **track_kw):
    """GD from theta to the first measured lambda_1 >= approach_frac * 2/lr (staged
    cadence, in precision.approach), then `track`. Returns track's dict plus the
    approach's step, eigs, loss and length."""
    prec = Precision.of(precision)
    approach = train(L, theta.to(prec.approach), lr, approach_steps, stop_frac=approach_frac,
                     measure_every=staged(lr, fracs=(0.9,), sizes=(100, 10)), k=2)
    if not approach.reached:
        raise RuntimeError(f"lambda_1 did not reach {approach_frac} * 2/lr within "
                           f"{approach_steps} steps")
    out = track(L, approach.theta, lr, steps, precision=prec, u=approach.u, **track_kw)
    out.update(approach_steps=len(approach.step) - 1, approach_step=approach.step,
               approach_eigs=approach.eigs, approach_loss=approach.loss,
               precision=prec.names())
    return out


# ===========================================================================
# Per-probe quantities
# ===========================================================================

def _polar(M):
    W, _, Vt = np.linalg.svd(M)
    return W @ Vt


def probe_arrays(out):
    """Per-probe quantities. Probes 50 steps apart share no eigenvector signs, so
    u1, u2 are flipped per probe to make c_j = T_jjj >= 0 before anything
    sign-dependent (a, T, the H12 entries of alpha, B, GHG, H2) is averaged.
    omega is the angle of the rotation (polar factor of M) taking the top-2 basis at
    m0 to the one at m1 (NaN for a reflection, i.e. a swap); leak are the principal
    angles between the two planes, in degrees."""
    th = 2.0 / float(out["lr"])
    s = np.sign(out["p_T"][:, [0, 1], [0, 1], [0, 1]])
    s[s == 0] = 1
    s12 = s[:, 0] * s[:, 1]
    a = out["p_a"].copy()
    a[:, :2] *= s
    T = out["p_T"] * s[:, :, None, None] * s[:, None, :, None] * s[:, None, None, :]
    H2 = out["p_H2"] * (s[:, :, None] * s[:, None, :])[:, None]
    flip3 = np.ones((len(s), 3))
    flip3[:, 2] = s12
    alpha = out["p_alpha"] * flip3
    B = out["p_B"] * flip3[:, :, None] * flip3[:, None, :]
    GHG = out["p_GHG"] * flip3[:, :, None] * flip3[:, None, :]

    R = np.array([_polar(m) for m in out["p_M"]])
    omega = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    omega[np.linalg.det(R) < 0] = np.nan
    leak = np.degrees(np.arccos(np.clip(np.linalg.svd(out["p_M"], compute_uv=False), -1, 1)))
    d = out["p_vals0"] - th
    a2 = a[:, :2] ** 2
    beta = B[:, [0, 1], [0, 1]]
    return dict(
        step=out["p_step"], d=d, d1=out["p_vals1"] - th, a=a, w=a2,
        f=a2.sum(1) / (out["p_vv"] / 4),
        c_plane=(a2 * d[:, :2]).sum(1) / a2.sum(1),
        c_full=out["p_c_full"] - th, c_seg=out["p_c_seg"] - th,
        omega=omega, leak=leak, T=T,
        E_meas=0.5 * (H2[:, 0] - H2[:, 1]), E_pred=np.einsum("mijk,mk->mij", T, a[:, :2]),
        flag=np.zeros(len(s), bool),
        alpha=alpha, B=B, GHG=GHG, beta=beta, delta2=2 * alpha[:, :2] / beta,
    )


# ===========================================================================
# Windows and hypotheses
# ===========================================================================

def _hypotheses(pa, sel, lr, steps):
    """H0-H4 and the flip-block check over the probes `sel`, against the window's
    per-step two-step averages `steps` (multi_eigen._step_stats)."""
    eta, th = lr, 2.0 / lr
    d, w = pa["d"][sel], pa["w"][sel]
    w1, w2 = w.mean(0)
    W = w1 + w2
    d1, d2 = d[:, 0].mean(), d[:, 1].mean()

    def h1(D, m1, m2):
        return [("lambda1 - 2/eta", m1, D * w2 / W), ("lambda2 - 2/eta", m2, -D * w1 / W),
                ("mean - 2/eta", (m1 + m2) / 2, 0.5 * D * (w2 - w1) / W),
                ("(lambda1-2/eta)/(2/eta-lambda2)", m1 / -m2, w2 / w1)]

    al, be, dl = pa["alpha"][sel], pa["beta"][sel], pa["delta2"][sel]
    a = pa["a"][sel]
    q = np.array([np.mean(a[:, 0] ** 2) / 2, np.mean(a[:, 1] ** 2) / 2, np.mean(a[:, 0] * a[:, 1])])
    Bm = pa["B"][sel].mean(0)
    K = pa["GHG"][sel].mean(0) @ np.linalg.pinv(Bm)
    om = np.abs(pa["omega"][sel])
    Em, Ep = pa["E_meas"][sel], pa["E_pred"][sel]
    corr = lambda x, y: float(np.corrcoef(x, y)[0, 1])
    return dict(
        n=int(sel.sum()), w1=w1, w2=w2,
        H0=dict(c_plane_mean=pa["c_plane"][sel].mean(), c_plane_median=np.median(pa["c_plane"][sel]),
                weighted=(w1 * d1 + w2 * d2) / W,
                c_full_mean=pa["c_full"][sel].mean(), c_full_median=np.median(pa["c_full"][sel]),
                c_seg_mean=pa["c_seg"][sel].mean(), seg_minus_full=(pa["c_seg"] - pa["c_full"])[sel].mean(),
                f_mean=pa["f"][sel].mean(), d_mean=d.mean(0)),
        H1_mid=h1((d[:, 0] - d[:, 1]).mean(), d1, d2),
        H1_two_step=h1(steps["lmax"] - steps["l2"], steps["lmax"], steps["l2"]),
        H2=dict(alpha=al.mean(0), beta=be.mean(0), delta2=dl.mean(0),
                delta_ratio=dl[:, 1].mean() / dl[:, 0].mean(), w_ratio=w2 / w1,
                frac_delta2_gt=float((dl[:, 1] > dl[:, 0]).mean()),
                frac_alpha2_lt=float((al[:, 1] < al[:, 0]).mean()),
                frac_beta2_lt=float((be[:, 1] < be[:, 0]).mean()),
                corr_energy_delta=corr(w[:, 1] - w[:, 0], dl[:, 1] - dl[:, 0]),
                overlaps=Bm[[0, 0, 1], [1, 2, 2]]),
        H3=dict(omega_pct=np.nanpercentile(pa["omega"][sel], [10, 50, 90]),
                abs_omega_mean=np.nanmean(om), abs_omega_median=np.nanmedian(om),
                omega_over_eta=np.nanmean(om) / eta, half_gap=(d[:, 0] - d[:, 1]).mean() / 2,
                swaps=int(np.isnan(pa["omega"][sel]).sum()),
                leak_mean=pa["leak"][sel].mean(0), leak_max=pa["leak"][sel].max(0)),
        H4=dict(KZ=K @ np.array([d1, d2, 0.0]), rhs=al.mean(0) - Bm @ q, A=al.mean(0), Bq=Bm @ q, K=K),
        flip=dict(rel_err=float(np.median(np.linalg.norm(Ep - Em, axis=(1, 2)) / np.linalg.norm(Em, axis=(1, 2)))),
                  slope=float((Ep * Em).sum() / (Em * Em).sum())),
    )


def analyze(out, Ks=(0, 1, 2, 4), tol=0.05, min_separation=10, prominence=2e-3):
    """Arrivals, the both-at-EOS window (and after dropping K cycles, the troughs
    of lambda_2 after its arrival) and the hypotheses on each window's probes.
    tol, min_separation, prominence as in multi_eigen.analyze."""
    lr = float(out["lr"])
    th = 2.0 / lr
    avg = two_step(out["lam"])
    T1, T2 = arrival(avg[:, 0], th, tol), arrival(avg[:, 1], th, tol)
    pa = probe_arrays(out) if len(out["p_step"]) else None
    windows, cycles = {}, []
    if T2 is not None:
        cycles = cycle_starts(avg[:, 1], T2, len(avg), min_separation, prominence * th)
        for K in Ks:
            if K >= len(cycles):
                windows[K] = None
                continue
            w = dict(start=cycles[K], end=len(avg))
            w.update(_step_stats(avg, w["start"], w["end"], th))
            sel = pa is not None and (pa["step"] >= w["start"]) & (pa["step"] < w["end"])
            w["hyp"] = _hypotheses(pa, sel, lr, w) if pa is not None and sel.sum() >= 2 else None
            windows[K] = w
    return dict(lr=lr, thresh=th, T1=T1, T2=T2, end=len(avg), avg=avg, probes=pa, Ks=list(Ks),
                windows=windows, cycles=cycles, approach_steps=out.get("approach_steps", 0),
                diverged=bool(out["diverged"]))


def report(res):
    """One block per window: H0-H4 and the flip-block check."""
    th, off = res["thresh"], res["approach_steps"]
    glob = lambda t: "never" if t is None else f"{t} (global {t + off})"
    f = lambda x: f"{x:+.4g}"
    vec = lambda v: "(" + ", ".join(f"{x:+.4g}" for x in v) + ")"
    lines = [f"lr {res['lr']:g}, 2/eta = {th:.4f}",
             f"lambda_1 at EOS from step {glob(res['T1'])}, lambda_2 from {glob(res['T2'])}, "
             f"run ends at {res['end']}" + (" (diverged)" if res["diverged"] else ""),
             f"{0 if res['probes'] is None else len(res['probes']['step'])} probes"]
    for K, w in res["windows"].items():
        if w is None:
            lines.append(f"\n[K={K}] fewer than {K} cycles")
            continue
        lines.append(f"\n[K={K}] steps [{w['start']}, {w['end']})  two-step offsets: "
                     f"(l1+l2)/2 {f(w['mean'])}, l1 {f(w['lmax'])}, l2 {f(w['l2'])}")
        h = w["hyp"]
        if h is None:
            lines.append("  fewer than 2 probes")
            continue
        h0, h2, h3, h4 = h["H0"], h["H2"], h["H3"], h["H4"]
        lines += [
            f"  {h['n']} probes;  w1 = <a1^2> = {h['w1']:.3e}, w2 = <a2^2> = {h['w2']:.3e}",
            "  H0 pinning (each ~ 0 predicted):",
            f"    c_plane mean {f(h0['c_plane_mean'])}, median {f(h0['c_plane_median'])};  "
            f"sum w_j <d_j> / sum w_j = {f(h0['weighted'])}",
            f"    c_full - 2/eta mean {f(h0['c_full_mean'])}, median {f(h0['c_full_median'])};  "
            f"c_seg - 2/eta mean {f(h0['c_seg_mean'])} (c_seg - c_full {f(h0['seg_minus_full'])})",
            f"    fraction of the step in the top-2 plane f = {h0['f_mean']:.3f};  "
            f"lambda_j - 2/eta (j = 1..k): {vec(h0['d_mean'])}",
            f"  H1 bookkeeping {'':24s}{'measured':>11s}{'predicted':>11s}{'pred/meas':>11s}",
        ]
        for tag, rows in (("midpoint", h["H1_mid"]), ("two-step", h["H1_two_step"])):
            lines += [f"    {tag:9s} {n:32s}{m:11.4g}{p:11.4g}{p / m:11.3g}" for n, m, p in rows]
        lines += [
            "  H2 energy split (mode 2 = the lower eigenvalue):",
            f"    <alpha> {vec(h2['alpha'])} (1, 2, 12);  <beta> {vec(h2['beta'])};  <delta^2> {vec(h2['delta2'])}",
            f"    delta2^2 > delta1^2: {h2['delta2'][1] > h2['delta2'][0]} (on {h2['frac_delta2_gt']:.0%} of probes);  "
            f"alpha2 < alpha1: {h2['alpha'][1] < h2['alpha'][0]} (on {h2['frac_alpha2_lt']:.0%});  "
            f"beta2 < beta1 on {h2['frac_beta2_lt']:.0%}",
            f"    <delta2^2>/<delta1^2> = {h2['delta_ratio']:.3g} vs w2/w1 = {h2['w_ratio']:.3g};  "
            f"corr(a2^2 - a1^2, delta2^2 - delta1^2) = {h2['corr_energy_delta']:+.2f};  "
            f"overlaps B12, B13, B23 = {vec(h2['overlaps'])}",
            "  H3 rotation:",
            f"    omega (rad/step) 10/50/90%: {vec(h3['omega_pct'])};  <|omega|> {h3['abs_omega_mean']:.3g}, "
            f"median {h3['abs_omega_median']:.3g};  swaps {h3['swaps']}",
            f"    <|omega|>/eta = {h3['omega_over_eta']:.4g} vs <D>/2 = {h3['half_gap']:.4g};  "
            f"leakage angles (deg) mean {vec(h3['leak_mean'])}, max {vec(h3['leak_max'])}",
            "  H4 (approximate; the basis rotates), entries (S1, S2, H12):",
            f"    K<Z> = {vec(h4['KZ'])}  vs  A - B<q> = {vec(h4['rhs'])}  (A = {vec(h4['A'])}, B<q> = {vec(h4['Bq'])})",
            f"  flip block: median |E_pred - E_meas| / |E_meas| = {h['flip']['rel_err']:.3g}, slope {h['flip']['slope']:.3g}",
        ]
    return "\n".join(lines)


# ===========================================================================
# The five-variable model against a run (simplified.simulate_five_var)
# ===========================================================================

def _gauged_decay(out, i):
    """(lam (3,m), p (3,m)) at probe i."""
    return out["p_decay_lam"][i], out["p_decay_p"][i]


def has_decay(out):
    return "p_decay_lam" in out and np.isfinite(out["p_decay_lam"][:, 0, 0]).any()


def model_coeffs(out, pa, i=None, sel=None):
    """Model coefficients in the c_j >= 0 gauge: those of probe i, or the medians over
    the probes `sel` ("frozen"). Decay modes (if measured): the nearest measured probe at
    or before i, or for `sel` all measured probes in it pooled with equal weight."""
    if i is not None:
        c = dict(T=pa["T"][i], A=pa["alpha"][i], B=pa["B"][i])
    else:
        c = dict(T=np.median(pa["T"][sel], 0), A=np.median(pa["alpha"][sel], 0),
                 B=np.median(pa["B"][sel], 0))
    if has_decay(out):
        ok = np.isfinite(out["p_decay_lam"][:, 0, 0])
        if i is not None:
            j = np.flatnonzero(ok[:i + 1])
            j = j[-1] if len(j) else np.flatnonzero(ok)[0]
            c["modes"] = _gauged_decay(out, j)
        else:
            js = np.flatnonzero(ok & sel) if (ok & sel).any() else np.flatnonzero(ok)
            c["modes"] = (np.concatenate([out["p_decay_lam"][j] for j in js], 1),
                          np.concatenate([out["p_decay_p"][j] / len(js) for j in js], 1))
    return c


def run_targets(res, K=1):
    """The run's values over the window after dropping K cycles, from the probes:
    midpoint offsets, gap, rotation per step, energy split, delta^2 ordering, the
    per-probe identity mean = c_plane + gap term (energy shares), and the bound
    D/2 <= |omega|/eta."""
    pa, w = res["probes"], res["windows"][K]
    sel = (pa["step"] >= w["start"]) & (pa["step"] < w["end"])
    d, a2 = pa["d"][sel][:, :2], pa["w"][sel]
    share = a2 / a2.sum(1, keepdims=True)
    gap = d[:, 0] - d[:, 1]
    om = pa["omega"][sel]
    return dict(sel=sel, start=w["start"], end=w["end"], **_stats(d, gap, om, share, a2.mean(0),
                pa["delta2"][sel], res["lr"]))


def _stats(d, gap, om, share, w, delta2, lr):
    """The compared quantities from per-sample arrays."""
    ok = np.isfinite(om)
    c_plane = (share * d).sum(1)
    return dict(d1=np.mean(d[:, 0]), d2=np.mean(d[:, 1]), mean=np.mean(d.mean(1)), gap=np.mean(gap),
                abs_omega=np.mean(np.abs(om[ok])), rms_omega=np.sqrt(np.mean(om[ok] ** 2)),
                w_ratio=w[1] / w[0], frac_delta_low=float(np.mean(delta2[:, 1] > delta2[:, 0])),
                c_plane=np.mean(c_plane), gap_term=np.mean(0.5 * gap * (share[:, 1] - share[:, 0])),
                bound_violation=float(np.mean(gap[ok] / 2 > np.abs(om[ok]) / lr)),
                omega=om[ok], share2=share[:, 1])


def model_stats(sim, start, lr, n=0):
    """_stats of model n of a recorded simulate_five_var result, from step `start` on."""
    d, om, share = sim["d"][n, start:], sim["omega"][n, start:], sim["share"][n, start:]
    return _stats(d, d[:, 0] - d[:, 1], om, share, sim["x2"][n, start:].mean(0),
                  sim["delta2"][n, start:], lr)


def fit_damping(coeffs, lr, x0, Z0, steps, window, target, kind="diag", grid=None, switches=None):
    """Grid search of K against the target mean offsets (d1, d2): kind "diag" fits
    K = diag(k1, k2, k3), "scalar" K = kappa I. Returns (best K, its loss, the grid's
    losses). The loss is the squared error of the two window means; blown-up models lose."""
    grid = np.logspace(-1.5, 1.5, 13) if grid is None else np.asarray(grid)
    if kind == "scalar":
        Ks = grid[:, None, None] * np.eye(3)[None]
    else:
        k1, k2, k3 = np.meshgrid(grid, grid, grid[::3], indexing="ij")
        Ks = np.zeros((k1.size, 3, 3))
        Ks[:, 0, 0], Ks[:, 1, 1], Ks[:, 2, 2] = k1.ravel(), k2.ravel(), k3.ravel()
    sim = simulate_five_var(coeffs, lr, x0, Z0, steps, K=Ks, switches=switches, window=window,
                            record=False)
    loss = ((sim["mean_d"] - np.asarray(target)[None]) ** 2).sum(1)
    loss[~np.isfinite(loss)] = np.inf
    best = int(np.argmin(loss))
    return Ks[best], float(loss[best]), loss


def compare_model(out, res, K=1, seeds=(0.0, 0.5), variants=("K1", "K2", "K3"),
                  coeff_modes=("frozen", "follow"), grid=None):
    """Every seed x coefficient mode x damping variant against the run, plus the best
    (lowest fit loss) rerun with Y12 frozen at 0. Seeds are fractions of the window
    (K cycles dropped) at which the nearest probe seeds x = a, Z = (d1, d2, 0); each
    model runs to the end of the window. Returns (run targets, [rows]); a row holds the
    variant labels, the fitted K, the stats and the simulation."""
    lr = res["lr"]
    pa = res["probes"]
    tgt = run_targets(res, K)
    rows = []
    for frac in seeds:
        start = tgt["start"] + frac * (tgt["end"] - tgt["start"])
        i = int(np.flatnonzero(pa["step"] >= start)[0])
        t0 = int(pa["step"][i])
        steps = tgt["end"] - t0
        window = (max(tgt["start"] - t0, 0), steps)
        x0, Z0 = pa["a"][i, :2], np.array([pa["d"][i, 0], pa["d"][i, 1], 0.0])
        for cm in coeff_modes:
            coeffs = model_coeffs(out, pa, sel=tgt["sel"]) if cm == "frozen" else model_coeffs(out, pa, i=i)
            switches = None
            if cm == "follow":
                switches = {int(pa["step"][j]) - t0: model_coeffs(out, pa, i=j)
                            for j in range(i + 1, len(pa["step"])) if pa["step"][j] < tgt["end"]}
            for v in variants:
                if v == "K3" and "modes" not in coeffs:
                    continue
                if v == "K3":
                    Kbest, loss = None, np.nan
                else:
                    Kbest, loss, _ = fit_damping(coeffs, lr, x0, Z0, steps, window,
                                                 (tgt["d1"], tgt["d2"]), "scalar" if v == "K2" else "diag",
                                                 grid, switches)
                sim = simulate_five_var(coeffs, lr, x0, Z0, steps, K=None if Kbest is None else Kbest[None],
                                        switches=switches, window=window)
                rows.append(dict(seed=t0, coeffs=cm, damping=v, K=Kbest, loss=loss, freeze_Y12=False,
                                 alive=bool(sim["alive"][0]), sim=sim, window=window,
                                 stats=model_stats(sim, window[0], lr) if sim["alive"][0] else None,
                                 args=(coeffs, x0, Z0, steps, switches)))
    fitted = [r for r in rows if np.isfinite(r["loss"]) and r["alive"]]
    if fitted:
        b = min(fitted, key=lambda r: r["loss"])
        coeffs, x0, Z0, steps, switches = b["args"]
        sim = simulate_five_var(coeffs, lr, x0, Z0, steps, K=b["K"][None], switches=switches,
                                freeze_Y12=True, window=b["window"])
        rows.append(dict(b, freeze_Y12=True, sim=sim, alive=bool(sim["alive"][0]),
                         stats=model_stats(sim, b["window"][0], lr) if sim["alive"][0] else None))
    return tgt, rows


_COLS = (("d1", "lam1-2/eta"), ("d2", "lam2-2/eta"), ("mean", "mean-2/eta"), ("gap", "gap"),
         ("abs_omega", "<|omega|>"), ("rms_omega", "rms omega"), ("w_ratio", "w2/w1"),
         ("frac_delta_low", "d2^2>d1^2"), ("c_plane", "<c_plane>"), ("gap_term", "gap term"),
         ("bound_violation", "D/2>|w|/eta"))


def _label(r):
    k = "" if r["K"] is None else (" k=" + ",".join(f"{x:.3g}" for x in np.diag(r["K"])))
    return (f"seed {r['seed']} {r['coeffs']} {r['damping']}" + (" Y12=0" if r["freeze_Y12"] else "") + k)


def format_model_table(tgt, rows):
    """Measured against every model row, one quantity per column."""
    head = f"{'':48s}" + "".join(f"{c:>12s}" for _, c in _COLS)
    line = lambda lab, s: f"{lab:48s}" + "".join(f"{s[k]:12.4g}" for k, _ in _COLS)
    lines = [head, line("run (probes)", tgt)]
    for r in rows:
        lines.append(line(_label(r), r["stats"]) if r["stats"] is not None
                     else f"{_label(r):48s}  blew up")
    return "\n".join(lines)


# ===========================================================================
# Part B: lowering the learning rate from a saved probe
# ===========================================================================

def branch_rates(eigs, lr_new, alpha, d0, fit_from=0.5):
    """A train record of the top-2 eigenvalues (every step) after dropping the lr to
    lr_new at a probe with alpha (alpha_1, alpha_2) and midpoint gap d0: the slopes of
    the two-step lambda_1, lambda_2 over the last (1 - fit_from) of the run against
    lr_new * alpha_j, the gap over time, and the predicted closing time
    gap_0 / (lr_new (alpha_2 - alpha_1))."""
    avg = 0.5 * (eigs[:-1] + eigs[1:])
    n = len(avg)
    t = np.arange(n)
    s = slice(int(fit_from * n), n)
    slopes = np.array([np.polyfit(t[s], avg[s, j], 1)[0] for j in range(2)])
    gap = avg[:, 0] - avg[:, 1]
    pred = lr_new * np.asarray(alpha[:2])
    close = d0 / (pred[1] - pred[0]) if pred[1] != pred[0] else np.inf
    gslope = np.polyfit(t[s], gap[s], 1)[0]
    return dict(slopes=slopes, pred_slopes=pred, gap=gap, avg=avg, gap0=d0, pred_close=close,
                gap_slope=gslope, fit_from=s.start,
                meas_close=(-gap[s.start] / gslope + s.start) if gslope < 0 else np.inf)


def format_branch(br):
    return "\n".join([
        f"slopes of lambda_1, lambda_2 (per step, last {len(br['gap']) - br['fit_from']} steps): "
        f"{br['slopes'][0]:+.4g}, {br['slopes'][1]:+.4g};  predicted lr' alpha_j: "
        f"{br['pred_slopes'][0]:+.4g}, {br['pred_slopes'][1]:+.4g}",
        f"gap at the drop {br['gap0']:.4g}; gap slope {br['gap_slope']:+.4g}/step; "
        f"closes in {br['meas_close']:.4g} steps (extrapolated) vs predicted {br['pred_close']:.4g}"])
