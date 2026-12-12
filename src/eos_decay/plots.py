"""
Every figure, in two sets, plus the quick looks used by the experiment notebooks.

    pdfs = make_figures(run_dir, style)           # <run_dir>/figures/, one per panel
    pdfs = make_megafigures(run_dir, style)       # <run_dir>/figures/, three 2x2 figures
    report, pngs = make_supplement(run_dir)       # <run_dir>/supplement/ + supplement.html
    (run_dir None: the last run saved; style a PaperStyle with every size and font)

Paper figures: one PDF per panel, in four groups, and the megafigures that combine them.
  1 ablations of the master equation against GD                    (mega_ablations)
  2 the simplified models, built up one relaxation at a time        (mega_simplified)
  3 the working model (H grad S + empirical alpha), the grad S decay fit and beta
  4 the ansatz alpha in place of the measured one                  (3 and 4: mega_working)

Supplement: wide diagnostics with interactive Plotly panels (per-curve toggles, axis
ranges, log scale) in one self-contained HTML page: sharpness and x for every scheme,
the turning points of y with fitted and theoretical decay, the manifold coefficients,
the conserved g, and the reduced-model reconstructions with their RMSE.

Groups 2-4 and the reconstructions need the grad S decay curves (simulate with
probe_every set). Colours are keyed by concept (COLORS): an ablation and the
simplified model that relaxes the same approximation share one.

Quick looks: plot_training, plot_loss_sharpness, plot_scout, plot_sharpness (two_step averages over
consecutive steps), plot_variants. Interventions: plot_intervention.
"""

import base64
import json
import os
import uuid
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullLocator

from eos_decay import analysis as A
from eos_decay import simplified as sm
from eos_decay.io import load_taylor_exp

FIGSIZE = (6, 4)
DPI = 200
MODES = 6                    # at most this many decay modes in the working model's grad S fit
ALPHA_CAP = "peak"           # the ansatz alpha is held from the model's first y "peak" (or "crossing")
MODE_COUNTS = (1, 3, 10)     # further fits shown in the supplement
SEED_MODE = "linear"
ONSET = 0
G_SCHEMES = ("gd", "master_eq", "null_space_gradS")     # schemes in the g figures
CYCLE = ["C0", "C1", "C2", "C4", "C5", "C6", "C8", "C9"]   # C3 is master_eq, C7 too close to grey

COLORS = {
    "taylor":     "C3",   # third-order Taylor equation
    "along_u":    "C0",
    "rotation":   "C1",
    "H_nablaS":   "C2",
    "coeffs":     "C4",   # constant / empirical coefficients
    "simplified": "C5",
    "discrete":   "C6",
    "ansatz":     "C8",   # ansatz alpha
    "theory":     "C8",   # theoretical peak decay (supplement)
}

# scheme -> (label, colour, linestyle)
SCHEMES = {
    "gd":                         ("GD", "k", "-"),
    "master_eq":                  ("Third Order Taylor Equation", COLORS["taylor"], "--"),
    "no_along_u":                 ("No along-u", COLORS["along_u"], "-"),
    "master_eq_no_rot_eig":       ("No eigenvector rotation", COLORS["rotation"], "--"),
    "master_eq_no_rot_nablaS":    (r"No $\nabla S$ rotation", COLORS["rotation"], "-."),
    "master_eq_no_rot_eignablaS": (r"No eigenvector/$\nabla S$ rotation", COLORS["rotation"], ":"),
    "null_space_gradS":           (r"$H\nabla S = 0$", COLORS["H_nablaS"], "-"),
    "const_coeffs":               (r"Constant $\alpha,\ \beta$", COLORS["coeffs"], "-"),
}


def _scheme(name):
    return SCHEMES.get(name, (name, "C9", "-"))


# ===========================================================================
# Helpers
# ===========================================================================

def gd_ylim(values, factor=2.0, pad=0.05):
    """A reference curve's span scaled by factor about its midpoint, plus a small
    pad, so diverging overlays are clipped; None if degenerate."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    lo, hi = v.min(), v.max()
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * factor * (1 + pad)
    return (mid - half, mid + half) if half > 0 else None


def _set_gd_ylim(ax, values):
    ylim = gd_ylim(values)
    if ylim:
        ax.set_ylim(*ylim)


def _overlay(run, curves, figsize=FIGSIZE):
    """Sharpness figure: curves [(step, S, label, kwargs)] over GD and 2/eta,
    framed on GD (the paper panel _draw_overlay, with the quick looks' legend size)."""
    fig, ax = plt.subplots(figsize=figsize)
    _draw_overlay(ax, run, curves, PaperStyle(legend_size=9))
    return fig


def _scheme_curve(run, name, values=None):
    label, color, ls = _scheme(name)
    lw = 1.6 if name == "master_eq" else 1.4
    return run.step, (values or run.S)(name), label, dict(color=color, ls=ls, lw=lw)


def _reduced_curve(red, label, concept, ls="-"):
    return red.step, red.S, label, dict(color=COLORS[concept], ls=ls)


# ===========================================================================
# Quick looks
# ===========================================================================

def plot_training(trace, lr, logy=True, title=None, figsize=(11, 3.6)):
    """Loss (log or linear axis) and the measured top-k eigenvalues of a `train`
    Trace, against 2/lr."""
    step, eigs = trace.sharpness()
    fig, ax = plt.subplots(1, 2, figsize=figsize)
    ax[0].plot(trace.step, trace.loss, color="k", lw=1)
    if logy:
        ax[0].set_yscale("log")
    else:
        ax[0].set_ylim(bottom=0)
    ax[0].set_ylabel("loss")
    for i in range(eigs.shape[1]):
        ax[1].plot(step, eigs[:, i], ".-", ms=2, lw=0.8, label=rf"$\lambda_{i + 1}$")
    ax[1].axhline(2 / lr, color="0.6", ls="--", lw=1, label=r"$2/\eta$")
    ax[1].set_ylabel("sharpness")
    ax[1].legend(fontsize=9)
    for a in ax:
        a.set_xlabel("step")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_loss_sharpness(trace, lr, logy=True, title=None, figsize=(7, 3.8)):
    """Two separate figures for a `train` Trace: (loss, sharpness). The sharpness
    figure has the measured top-k eigenvalues against 2/lr and marks the first
    measured step with lambda_1 >= 2/lr."""
    fig_l, ax = plt.subplots(figsize=figsize)
    ax.plot(trace.step, trace.loss, color="k", lw=1)
    if logy:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    if title:
        ax.set_title(title)
    fig_l.tight_layout()

    step, eigs = trace.sharpness()
    fig_s, ax = plt.subplots(figsize=figsize)
    for i in range(eigs.shape[1]):
        ax.plot(step, eigs[:, i], ".-", ms=2, lw=0.8 if i else 1.2, label=rf"$\lambda_{i + 1}$")
    ax.axhline(2 / lr, color="0.6", ls="--", lw=1, label=r"$2/\eta$")
    edge = eigs[:, 0] >= 2 / lr
    if edge.any():
        ax.axvline(step[edge.argmax()], color="C3", ls=":", lw=1,
                   label=f"edge reached (step {int(step[edge.argmax()])})")
    ax.set_xlabel("step")
    ax.set_ylabel("sharpness")
    ax.legend(fontsize=9)
    if title:
        ax.set_title(title)
    fig_s.tight_layout()
    return fig_l, fig_s


def plot_scout(traces, figsize=(12, 4)):
    """{lr: Trace} from a sweep: loss, and lambda_1 (solid) / lambda_2 (dashed)
    against 2/lr (dotted), one colour per lr."""
    fig, ax = plt.subplots(1, 2, figsize=figsize)
    for i, (lr, tr) in enumerate(traces.items()):
        c = f"C{i}"
        ax[0].plot(tr.step, tr.loss, color=c, lw=1, label=f"lr {lr:g}")
        step, eigs = tr.sharpness()
        ax[1].plot(step, eigs[:, 0], color=c, lw=1.2, label=f"lr {lr:g}")
        if eigs.shape[1] > 1:
            ax[1].plot(step, eigs[:, 1], color=c, lw=0.8, ls="--")
        ax[1].axhline(2 / lr, color=c, ls=":", lw=1)
    ax[0].set_ylim(bottom=0)
    ax[0].set_ylabel("loss")
    ax[1].set_ylabel(r"$\lambda_1$ (solid), $\lambda_2$ (dashed), $2/\eta$ (dotted)")
    for a in ax:
        a.set_xlabel("step")
        a.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_intervention(run, epochs=None, xlim=None, figsize=(11, 9)):
    """An io.Intervention: sharpness (raw thin, averaged over consecutive steps
    thick), the oscillation envelope (log) and the loss (log), for
    the vanilla run (black) and the branches at `epochs` (default: all), each marked
    at its drop. The envelope is that of x / (lr S) = -grad L . u / S, which near the
    manifold is u . v (master_eq's x) and, unlike the step x, does not jump with lr."""
    epochs = run.epochs if epochs is None else epochs
    fig, ax = plt.subplots(3, 1, figsize=figsize, sharex=True)
    for i, e in enumerate([None] + list(epochs)):
        tr = run.traces[e]
        c, label, z = ("k", "vanilla", 2) if e is None else (CYCLE[(i - 1) % len(CYCLE)],
                                                            f"lr x{run.factor:g} at {e}", 3 + i)
        step, S = tr["step"], tr["S"]
        ax[0].plot(step, S, color=c, lw=0.5, alpha=0.4, zorder=z)
        ax[0].plot((step[:-1] + step[1:]) / 2, (S[:-1] + S[1:]) / 2, color=c, lw=1.3,
                   zorder=z, label=label)
        ax[1].plot(step, A.osc_amplitude(tr["x"] / (tr["lr"] * S)), color=c, lw=1, zorder=z, label=label)
        ax[2].plot(step, tr["loss"], color=c, lw=1, zorder=z, label=label)
        if e is not None:
            for a in ax:
                a.axvline(e, color=c, ls="--", lw=0.8, alpha=0.6)
    ax[0].axhline(run.thresh, color="0.6", ls=":", lw=1, label=r"$2/\eta$")
    ax[0].set_ylabel("sharpness")
    ax[0].set_title(f"lr x{run.factor:g} for {run.hold} step(s)")
    ax[0].legend(fontsize=8)
    ax[1].set_yscale("log")
    ax[1].set_ylabel(r"osc. envelope of $\nabla L \cdot u / S$")
    ax[2].set_yscale("log")
    ax[2].set_ylabel("loss")
    ax[2].set_xlabel("epochs since the edge")
    if xlim is not None:
        ax[2].set_xlim(*xlim)
    fig.tight_layout()
    return fig


def _two_step(curve):
    """(step, S): S averaged over consecutive steps, removing the period-2 x term."""
    step, S, label, kw = curve
    return (step[:-1] + step[1:]) / 2, (S[:-1] + S[1:]) / 2, label, kw


def plot_sharpness(run, schemes=None, two_step=False, figsize=(11, 4.5)):
    """Every scheme (or `schemes`) against GD on one axis. two_step averages S over
    consecutive steps, as Damian et al. plot it."""
    schemes = run.schemes if schemes is None else schemes
    curves = [_scheme_curve(run, s) for s in schemes]
    if two_step:
        curves = [_two_step(c) for c in curves]
        gd = _two_step((run.step, run.S("gd"), "GD", {}))
        fig, ax = plt.subplots(figsize=figsize)
        for step, S, label, kw in curves:
            ax.plot(step, S, label=label, **{"zorder": 3, "lw": 1.4, **kw})
        ax.plot(gd[0], gd[1], color="k", lw=1.6, zorder=2, label="GD")
        ax.axhline(run.thresh, color="0.6", ls="--", lw=1, zorder=1, label=r"$2/\eta$")
        _set_gd_ylim(ax, gd[1])
        ax.set_xlabel("step")
        ax.set_ylabel(r"sharpness $S$ (two-step average)")
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        return fig
    fig = _overlay(run, curves, figsize)
    fig.axes[0].legend(ncol=2, fontsize=8)
    fig.tight_layout()
    return fig


def plot_variants(run, ncols=2):
    """One FIGSIZE panel per variant, each against GD and master_eq."""
    variants = [s for s in run.schemes if s != "master_eq"]
    nrows = -(-len(variants) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(FIGSIZE[0] * ncols, FIGSIZE[1] * nrows),
                             sharex=True, squeeze=False)
    for ax, name in zip(axes.flat, variants):
        for s in ("master_eq", name):
            step, S, label, kw = _scheme_curve(run, s)
            ax.plot(step, S, label=label, zorder=3, **kw)
        ax.plot(run.step, run.S("gd"), color="k", lw=1.6, zorder=2, label="GD")
        ax.axhline(run.thresh, color="0.6", ls="--", lw=1)
        _set_gd_ylim(ax, run.S("gd"))
        ax.legend(fontsize=8)
    for ax in axes.flat[len(variants):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


# ===========================================================================
# The reduced models, computed once for every figure that needs them
# ===========================================================================

def reduced_models(run, modes=MODES):
    """Fits and reduced runs, seeded from GD at the seed step with the nabla_S
    spectrum from the nearest probe. Returns a namespace with start, probe,
    a_emp, fits {m: NablaSFit}, acurves (theoretical alpha) and red {key:
    ReducedRun}."""
    start = run.seed_step
    steps = run.steps - start - 1
    probe = min(run.decay_curves, key=lambda s: abs(s - start))
    a_emp = np.asarray(run.decay_curves[probe], float)
    fits, failed = {}, {}
    for mm in sorted(set(MODE_COUNTS) | {modes}):      # keep the mode counts Prony can fit
        try:
            fits[mm] = sm.nablaS_invert(a_emp, run.lr, mm)
        except ValueError as e:
            failed[mm] = str(e)
    if not fits:
        raise ValueError(f"no grad S fit for any m: {failed[max(failed)]}")
    n = modes if modes in fits else max(fits)
    f = fits[n]
    acurves = sm.theoretical_alpha(run, f.lambdas, f.p, onset_step=ONSET)

    def nablaS(fit, coeffs=False, freeze=None):
        return sm.simulate_nablaS(run, start, steps, fit.lambdas, fit.p, empirical_coeffs=coeffs,
                                  scheme="gd", seed_mode=SEED_MODE, onset_step=ONSET,
                                  freeze_alpha=freeze)

    red = {
        "ode": sm.simulate_fully_simplified(run, start, steps, continuous=True),
        "discrete": sm.simulate_discrete(run, start, steps),
        "empirical_coeffs": sm.simulate_empirical_coeffs(run, start, steps),
        "along_u": sm.simulate_along_u(run, start, steps),
        "rotation": sm.simulate_rotation(run, start, steps),
        **{f"m{m}": nablaS(fit) for m, fit in fits.items()},
        "emp_alpha": nablaS(f, (run.alpha, None)),
        "emp_alpha_beta": nablaS(f, (run.alpha, run.beta)),
        "theory_alpha": nablaS(f, (acurves["base"], None), ALPHA_CAP),   # capped by the model itself
        "theory_alpha_uncapped": nablaS(f, (acurves["base"], None)),
        "theory_alpha_frozen": nablaS(f, (acurves["variant"], None)),  # held at GD's first crossing
    }
    return SimpleNamespace(start=start, probe=probe, a_emp=a_emp, fits=fits, n=n,
                           failed=failed, acurves=acurves, red=red)


def try_reduced_models(run, modes=MODES):
    """(reduced_models(run), None), or (None, reason) when there are no decay curves
    or the reduced models fail (e.g. Prony finds no physical bases)."""
    if not run.decay_curves:
        return None, None
    try:
        return reduced_models(run, modes), None
    except Exception as e:                          # noqa: BLE001 -- the rest still plots
        return None, f"{type(e).__name__}: {e}"


# ===========================================================================
# Paper figures: <run_dir>/figures/, one PDF per panel plus three 2x2 megafigures
# ===========================================================================

@dataclass
class PaperStyle:
    """Sizes for the paper figures (make_figures, make_megafigures).

    figsize      : each single figure, in inches
    megasize     : each 2x2 megafigure, in inches; drawn at the width it prints at
                   (6.5 in: the text width with 1 in margins), so its fonts are point sizes
                   on the page
    sizes        : per-figure overrides {name: (w, h)}, e.g. {"alpha": (6, 3.5),
                   "mega_working": (12, 7)}; names as in PANELS / MEGAFIGURES
    label_size   : axis labels (matplotlib's default is 10)
    tick_size    : tick labels
    legend_size  : legends (the old figures used 9); every legend sits in the upper right
    mega_label_size, mega_tick_size, mega_legend_size : the same three in the megafigures
    sparse_legend: extra legend scale in the sparse panels (grad S decay, alpha)
    sparse_lw    : line width in the sparse panels
    decay_fits   : mode counts of the fits drawn on the grad S decay panel
    nablaS_squared : plot the grad S decay as |.|^2 (the measured a_k) instead of |.|
    fmt          : file format
    """
    figsize: tuple = (6, 4)
    megasize: tuple = (6.5, 4.6)
    sizes: dict = field(default_factory=dict)
    label_size: float = 13.2
    tick_size: float = 10
    legend_size: float = 11.9
    mega_label_size: float = 9
    mega_tick_size: float = 8
    mega_legend_size: float = 7.5
    sparse_legend: float = 1.1
    sparse_lw: float = 2.4
    decay_fits: tuple = (2, 4, 6)
    nablaS_squared: bool = False
    fmt: str = "pdf"

    def size(self, name, mega=False):
        return self.sizes.get(name, self.megasize if mega else self.figsize)

    def for_mega(self):
        return replace(self, label_size=self.mega_label_size, tick_size=self.mega_tick_size,
                       legend_size=self.mega_legend_size)

    def rc(self):
        return {"axes.labelsize": self.label_size, "xtick.labelsize": self.tick_size,
                "ytick.labelsize": self.tick_size}


def _draw_overlay(ax, run, curves, style):
    """Sharpness panel: curves [(step, S, label, kwargs)] over GD and 2/eta, framed on GD."""
    for step, S, label, kw in curves:
        ax.plot(step, S, label=label, **{"zorder": 3, "lw": 1.4, **kw})
    ax.plot(run.step, run.S("gd"), color="k", lw=1.6, zorder=2, label="GD")
    ax.axhline(run.thresh, color="0.6", ls="--", lw=1, zorder=1, label=r"$2/\eta$")
    _set_gd_ylim(ax, run.S("gd"))
    ax.set_xlabel("epoch")
    ax.set_ylabel(r"sharpness $S$")
    ax.legend(fontsize=style.legend_size, loc="upper right")


def _draw_unavailable(ax, run, reason, style):
    """Placeholder for a panel that needs the reduced models: GD only, the reason in
    the legend."""
    _draw_overlay(ax, run, [], style)
    ax.plot([], [], " ", label="reduced models unavailable:\n" + reason)
    ax.legend(fontsize=0.8 * style.legend_size, loc="upper right")


def _draw_beta(ax, run, style):
    ax.plot(run.step, run.beta, color="k", lw=1.6)
    ax.set_xlabel("epoch")
    ax.set_ylabel(r"$\beta = \|\nabla S^\perp\|^2$")


def _draw_alpha(ax, run, m, style):
    """Measured alpha against the ansatz alpha from the grad S spectrum, as the model
    used it (held from its first oscillation) and uncapped."""
    red = m.red["theory_alpha"]
    ax.plot(run.step, run.alpha, color="k", lw=style.sparse_lw, label=r"Measured $\alpha$ GD")
    ax.plot(red.step, red.modes["alpha"], color=COLORS["ansatz"], ls="--",
            lw=style.sparse_lw, label=r"Ansatz $\alpha$, capped at 1st oscillation")
    ax.plot(m.acurves["step"], m.acurves["base"], color=COLORS["ansatz"], ls=":",
            lw=0.6 * style.sparse_lw, label=r"Ansatz $\alpha$, uncapped")
    ax.set_xlabel("epoch")
    ax.set_ylabel("Progressive Sharpening Rate\n" + r"$\alpha = -\nabla L \cdot \nabla S^\perp$")
    _set_gd_ylim(ax, run.alpha)
    ax.legend(fontsize=style.legend_size * style.sparse_legend, loc="upper right")


DECAY_FIT_COLORS = (COLORS["H_nablaS"], COLORS["coeffs"], COLORS["along_u"])


def _draw_nablaS_fit(ax, run, m, style):
    """The grad S decay curve at the probe nearest the seed, |(I - eta H)^k grad S^perp|
    normalized by k = 0 (|.|^2 with style.nablaS_squared), against its fits with each
    mode count in style.decay_fits (a fit Prony cannot make is left out)."""
    k = np.arange(len(m.a_emp))
    power, sq = (1.0, "^2") if style.nablaS_squared else (0.5, "")
    ax.plot(k, (m.a_emp / m.a_emp[0]) ** power, color="k", lw=style.sparse_lw, label="Empirical")
    for i, mm in enumerate(style.decay_fits):
        try:
            fit = m.fits[mm] if mm in m.fits else sm.nablaS_invert(m.a_emp, run.lr, mm)
        except ValueError:
            continue
        modes = len(fit.lambdas)
        ax.plot(k, (fit.recon / fit.recon[0]) ** power, color=DECAY_FIT_COLORS[i % 3],
                ls=("--", ":", "-.")[i % 3], lw=style.sparse_lw,
                label=f"Sum Of {modes} Eigenvalue Decay{'s' if modes != 1 else ''}")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(MaxNLocator(6))          # plain 1, 0.95, 0.9, ... ticks
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"Exponent $k$")
    ax.set_ylabel(rf"$\|(I - \eta H)^k \nabla S^\perp\|{sq}$ (Normalized)")
    ax.legend(fontsize=style.legend_size * style.sparse_legend, loc="upper right")


# Ablations of the master equation, each against GD: {name: schemes}.
ABLATIONS = {
    "empirical_ablation_third_order_taylor": ("master_eq",),
    "empirical_ablation_along_u_rotation": ("no_along_u", "master_eq_no_rot_eignablaS"),
    "empirical_ablation_null_space": ("null_space_gradS",),
    "empirical_ablation_const_coeffs": ("const_coeffs",),
}

# The panels that need the reduced models, in order (beta does not).
_NEEDS_M = ("simp_ode_discrete", "simp_along_u_rotation", "simp_H_nablaS", "simp_empirical_coeffs",
            "work_H_nablaS_emp_alpha", "nablaS_decay", "alpha", "ansatz_H_nablaS_ansatz_alpha")

# The 2x2 megafigures: name -> panels (top left, top right, bottom left, bottom right).
MEGAFIGURES = {
    "mega_ablations": ("empirical_ablation_third_order_taylor", "empirical_ablation_along_u_rotation",
                       "empirical_ablation_null_space", "empirical_ablation_const_coeffs"),
    "mega_simplified": ("simp_ode_discrete", "simp_along_u_rotation",
                        "simp_H_nablaS", "simp_empirical_coeffs"),
    "mega_working": ("nablaS_decay", "work_H_nablaS_emp_alpha",
                     "alpha", "ansatz_H_nablaS_ansatz_alpha"),
}


def paper_panels(run, m, reason=None):
    """{name: draw(ax, style)} for every panel, in order: 1 ablations of the master
    equation; 2 simplified models built up one relaxation at a time; 3 the working
    model (H grad S + empirical alpha), the grad S decay fit and beta; 4 the ansatz
    alpha in place of the measured one. An ablation whose schemes were not run is
    left out. 2-4 need the reduced models `m` (None: left out, or GD-only
    placeholders when `reason` says why they failed)."""
    panels = {}
    for name, schemes in ABLATIONS.items():
        present = [s for s in schemes if s in run.schemes]
        if present:
            panels[name] = lambda ax, st, p=present: _draw_overlay(
                ax, run, [_scheme_curve(run, s) for s in p], st)
    if m is None:
        if reason is not None:
            for name in _NEEDS_M:
                panels[name] = lambda ax, st: _draw_unavailable(ax, run, reason, st)
            panels["beta"] = lambda ax, st: _draw_beta(ax, run, st)
        return panels
    r = m.red

    def overlay(*curves):
        return lambda ax, st: _draw_overlay(ax, run, list(curves), st)

    panels.update({
        "simp_ode_discrete": overlay(_reduced_curve(r["ode"], "Simplified Model", "simplified"),
                                     _reduced_curve(r["discrete"], "Discrete Model", "discrete")),
        "simp_along_u_rotation": overlay(
            _reduced_curve(r["along_u"], "Along-u Model", "along_u"),
            _reduced_curve(r["rotation"], "Rotation Model", "rotation", ls=":")),
        "simp_H_nablaS": overlay(_reduced_curve(r[f"m{m.n}"], r"$H\nabla S$ Model", "H_nablaS")),
        "simp_empirical_coeffs": overlay(
            _reduced_curve(r["empirical_coeffs"], r"Empirical $\alpha,\ \beta$ Model", "coeffs")),
        "work_H_nablaS_emp_alpha": overlay(
            _reduced_curve(r["emp_alpha"], r"$H\nabla S$ + Empirical $\alpha$", "H_nablaS")),
        "nablaS_decay": lambda ax, st: _draw_nablaS_fit(ax, run, m, st),
        "beta": lambda ax, st: _draw_beta(ax, run, st),
        "alpha": lambda ax, st: _draw_alpha(ax, run, m, st),
        "ansatz_H_nablaS_ansatz_alpha": overlay(
            _reduced_curve(r["theory_alpha"], r"$H\nabla S$ + Ansatz $\alpha$", "ansatz")),
    })
    return panels


# ===========================================================================
# Supplement figures: <run_dir>/supplement/, wide diagnostics.
# Each returns a Figure, or (Figure, caption).
# ===========================================================================

WIDE = (11, 4.5)


def oscillation_figure(run, figsize=WIDE):
    """x(t) for GD and every scheme, framed on GD."""
    fig, ax = plt.subplots(figsize=figsize)
    for s in ["gd"] + run.schemes:
        step, x, label, kw = _scheme_curve(run, s, run.x)
        ax.plot(step, x, label=label, **{**kw, "lw": 0.9})
    _set_gd_ylim(ax, run.x("gd"))
    ax.set_xlabel("step")
    ax.set_ylabel(r"$x = u\cdot v$")
    ax.legend(ncol=2, fontsize=8)
    return fig


def peaks_figure(run, m=None, figsize=WIDE):
    """y with its slow maxima / minima, an exponential fit through all turning points,
    and (given the reduced models) the theoretical decay rate from the first turning
    point. Returns (fig, caption)."""
    i_max, v_max = A.peaks_y(run, "gd", "max", min_separation=15)
    i_min, v_min = A.peaks_y(run, "gd", "min", min_separation=15)
    idx = np.concatenate([i_max, i_min])
    order = np.argsort(idx)
    fit = A.fit_exponential(idx[order], np.concatenate([v_max, v_min])[order])

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(run.step, run.y("gd"), color="0.4", lw=0.9, label="$y$ (GD)")
    ax.axhline(0, color="0.8", lw=0.8)
    ax.plot(i_max, v_max, "^", color="C3", ms=6, label="maxima")
    ax.plot(i_min, v_min, "v", color="C0", ms=6, label="minima")
    caption = (f"empirical: tau = {fit['tau']:.1f} steps, rate = {fit['rate']:.3e}/step, "
               f"R^2 = {fit['r2']:.3f}, {len(fit['idx'])} turning points")
    if np.isfinite(fit["rate"]):
        tt = np.arange(fit["idx"].min(), fit["idx"].max() + 1)
        env = fit["A"] * np.exp(-fit["rate"] * tt)
        ax.plot(tt, env, "C3--", lw=1.6, label=rf"fit: $\tau={fit['tau']:.0f}$, $R^2={fit['r2']:.3f}$")
        ax.plot(tt, -env, "C3--", lw=1.6)
        if m is not None:
            f = m.fits[m.n]
            pred = A.theoretical_peak_decay(run, f.lambdas, f.p)
            t0 = tt[0]
            env = fit["A"] * np.exp(-fit["rate"] * t0 - pred["peak_rate"] * (tt - t0))
            ax.plot(tt, env, color=COLORS["theory"], lw=1.8,
                    label=rf"theory: $\tau={pred['tau']:.0f}$ ($\lambda_{{\rm avg}}={pred['lambda_avg']:.3f}$)")
            ax.plot(tt, -env, color=COLORS["theory"], lw=1.8)
            caption += (f" | theory: tau = {pred['tau']:.1f}, peak rate = {pred['peak_rate']:.3e}/step "
                        f"(alpha_bar {pred['alpha_bar']:.4f}); measured/predicted = "
                        f"{fit['rate'] / pred['peak_rate']:.2f}")
    ax.set_xlabel("step")
    ax.set_ylabel(r"$y = \nabla S^\perp\!\cdot v$")
    ax.legend(fontsize=9, ncol=2)
    return fig, caption


def coefficients_figure(run, figsize=(13, 8)):
    """2x2: alpha, beta, overlap of u and grad S with step 0, and the grad S decay
    curves a_k / a_0 at each probe (if probed)."""
    fig, ax = plt.subplots(2, 2, figsize=figsize)
    ax[0, 0].plot(run.step, run.alpha, color="C0")
    ax[0, 0].set_ylabel(r"$\alpha = -\nabla L\cdot\nabla S^\perp$")
    ax[0, 1].plot(run.step, run.beta, color="C1")
    ax[0, 1].set_ylabel(r"$\beta = \|\nabla S^\perp\|^2$")
    ax[1, 0].plot(run.step, run.u_cos, color=COLORS["rotation"], label=r"$|\cos(u_t, u_0)|$")
    ax[1, 0].plot(run.step, run.gradS_cos, color=COLORS["H_nablaS"],
                  label=r"$|\cos(\nabla S_t, \nabla S_0)|$")
    ax[1, 0].set_ylabel("overlap with step 0")
    ax[1, 0].legend(fontsize=9)
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.set_xlabel("step")
    steps = sorted(run.decay_curves)
    label_at = {0, len(steps) // 2, len(steps) - 1}
    for j, (c, k) in enumerate(zip(plt.cm.viridis(np.linspace(0, 1, len(steps))), steps)):
        a = np.asarray(run.decay_curves[k], float)
        ax[1, 1].plot(np.arange(len(a)), a / a[0], color=c, lw=0.9,
                      label=f"step {k}" if j in label_at else None)
    ax[1, 1].set_xlabel(r"transport power $k$")
    ax[1, 1].set_ylabel(r"$a_k / a_0$")
    if steps:
        ax[1, 1].legend(fontsize=8, title="probe step")
    fig.tight_layout()
    return fig


def single_step_decay_figure(run, figsize=(9, 4)):
    """a_1/a_0 at each probe; exactly 1 if H grad S^perp = 0."""
    ks = sorted(run.decay_curves)
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(ks, [run.decay_curves[k][1] / run.decay_curves[k][0] for k in ks], "o-",
            color=COLORS["H_nablaS"])
    ax.axhline(1.0, color="0.6", ls="--", lw=1)
    ax.set_xlabel("probe step")
    ax.set_ylabel(r"$a_1/a_0$")
    return fig


def g_figure(run, schemes=G_SCHEMES, logy=True, figsize=WIDE):
    """The conserved quantity g = h(z) + y^2/alpha along GD and the given schemes."""
    fig, ax = plt.subplots(figsize=figsize)
    for s in schemes:
        if s == "gd" or s in run.schemes:
            step, g, label, kw = _scheme_curve(run, s, lambda n: A.g_of(run, n))
            ax.plot(step, g, label=label, **kw)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel(r"$g = h(z) + y^2/\alpha$")
    ax.legend(fontsize=9)
    return fig


def nablaS_fits_figure(m, figsize=(8, 5)):
    """The grad S decay curve against its m-mode fits for every m in MODE_COUNTS."""
    k = np.arange(len(m.a_emp))
    fig, ax = plt.subplots(figsize=figsize)
    for mm, f in m.fits.items():
        ax.plot(k, f.recon / f.recon[0], "--", lw=2, alpha=0.9,
                label=f"m={mm} ({len(f.lambdas)} used, resid {f.rel_resid:.1e})")
    ax.plot(k, m.a_emp / m.a_emp[0], color="k", lw=2, label=f"empirical (step {m.probe})")
    ax.set_xlabel(r"transport power $k$")
    ax.set_ylabel(r"$a_k / a_0$")
    ax.legend(fontsize=9)
    return fig


def alpha_ansatz_figure(run, m, figsize=WIDE):
    """Measured alpha against the ansatz drive, and the drive held constant from
    the first oscillation. Returns (fig, caption)."""
    ac = m.acurves
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(run.step, run.alpha, color="k", lw=1.8, label=r"measured $\alpha$")
    ax.plot(ac["step"], ac["base"], color=COLORS["ansatz"], ls="--", lw=1.8,
            label=r"ansatz $\alpha$ ($\alpha_{gd}$ + $\nabla S$ spectrum)")
    ax.plot(ac["step"], ac["variant"], color="C3", ls=":", lw=2.2,
            label=r"ansatz $\alpha$, frozen at GD's 1st crossing")
    red = m.red["theory_alpha"]
    cap = red.modes["alpha_freeze_step"]
    ax.plot(red.step, red.modes["alpha"], color=COLORS["H_nablaS"], ls="-.", lw=2.2,
            label=rf"ansatz $\alpha$, capped at the model's 1st {ALPHA_CAP}")
    if ac["freeze_step"] is not None:
        ax.axvline(ac["freeze_step"], color="C3", ls=":", lw=1, alpha=0.6)
    if cap is not None:
        ax.axvline(cap, color=COLORS["H_nablaS"], ls="-.", lw=1, alpha=0.6)
    _set_gd_ylim(ax, run.alpha)
    ax.set_xlabel("step")
    ax.set_ylabel(r"$\alpha$")
    ax.legend(fontsize=9, ncol=2)
    frozen = (f"first S < 2/eta at step {ac['freeze_step']}" if ac["freeze_step"] is not None
              else "no crossing found")
    capped = f"step {cap}" if cap is not None else "never"
    return fig, (f"alpha_gd = {ac['alpha0']:.4f} (slope of early GD sharpness / eta); frozen at "
                 f"{frozen}; capped by the model's own first {ALPHA_CAP} at {capped}")


def reduced_figure(run, reduced_runs, figsize=WIDE):
    """Reduced models {label: ReducedRun} over their window against GD (whole run),
    labelled with their RMSE, with master_eq over the same window."""
    items = list(reduced_runs.items())
    start, end = items[0][1].epoch, max(int(r.step[-1]) for _, r in items)
    fig, ax = plt.subplots(figsize=figsize)
    ax.axhline(run.thresh, color="0.6", ls="--", lw=1)
    ax.plot(run.step, run.S("gd"), color="k", lw=2.0, zorder=10, label="GD")
    for i, (label, red) in enumerate(items):
        ax.plot(red.step, red.S, lw=1.3, color=CYCLE[i % len(CYCLE)],
                label=f"{label}  (RMSE {A.reconstruction_error(run, red):.3f})")
    if "master_eq" in run.schemes:
        sel = (run.step >= start) & (run.step <= end)
        ax.plot(run.step[sel], run.S("master_eq")[sel], color=COLORS["taylor"], ls="--",
                lw=1.8, zorder=20, label=SCHEMES["master_eq"][0])
    ax.set_xlim(max(0, start - 30), None)
    _set_gd_ylim(ax, run.S("gd"))
    ax.set_xlabel("step")
    ax.set_ylabel(r"sharpness $S$")
    ax.legend(ncol=2, fontsize=8)
    return fig


def reduced_g_figure(run, m, logy=True, figsize=WIDE):
    """g of the grad S mode models (and + empirical alpha) against GD's."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(run.step, A.g_of(run, "gd"), color="k", lw=1.8, zorder=10, label="GD")
    for i, mm in enumerate(m.fits):
        red = m.red[f"m{mm}"]
        ax.plot(red.step, red.g, lw=1.3, color=f"C{i}", label=f"grad S modes, m={mm}")
    red = m.red["emp_alpha"]
    ax.plot(red.step, red.g, lw=1.3, color=COLORS["coeffs"],
            label=f"m={m.n} + emp. alpha")
    if logy:
        ax.set_yscale("log")
    else:
        _set_gd_ylim(ax, A.g_of(run, "gd"))
    ax.set_xlabel("step")
    ax.set_ylabel(r"$g = h(z) + y^2/\alpha$")
    ax.legend(ncol=2, fontsize=8)
    return fig


def supplement_entries(run, m):
    """[(label, make)] in report order; a label ending in .png is a static figure,
    any other is an interactive panel. make() -> Figure | html, optionally paired
    with a caption. The reconstruction entries need the reduced models `m`."""
    items = [
        ("sharpness compare", lambda: sharpness_panel(run)),
        ("sharpness.png", lambda: plot_sharpness(run)),
        ("oscillation x", lambda: oscillation_panel(run)),
        ("oscillation.png", lambda: oscillation_figure(run)),
        ("peaks_exp_fit.png", lambda: peaks_figure(run, m)),
        ("coefficients.png", lambda: coefficients_figure(run)),
        ("conserved g", lambda: g_panel(run)),
        ("conserved_g.png", lambda: g_figure(run)),
    ]
    if run.decay_curves:
        items.insert(6, ("nablaS_single_step_decay.png", lambda: single_step_decay_figure(run)))
    if m is None:
        return items
    groups = _reduced_groups(m)
    items += [
        ("nablaS_decay_reconstructions.png", lambda: nablaS_fits_figure(m)),
        ("recon schemes", lambda: reduced_panel(run, groups["Simplified models"])),
        ("recon nablaS modes", lambda: reduced_panel(run, groups["nabla_S modes"])),
        ("recon full", lambda: reduced_panel(run, groups["Full model"])),
        ("alpha_ansatz.png", lambda: alpha_ansatz_figure(run, m)),
        ("recon_alpha_ansatz.png", lambda: reduced_figure(run, groups["Ansatz alpha"])),
        ("recon alpha ansatz", lambda: reduced_panel(run, groups["Ansatz alpha"])),
        ("recon_g.png", lambda: reduced_g_figure(run, m, logy=True)),
        ("recon_g_linear.png", lambda: reduced_g_figure(run, m, logy=False)),
    ]
    return items


# ===========================================================================
# Interactive panels (Plotly)
# ===========================================================================

_DASH = {"-": "solid", "--": "dash", ":": "dot", "-.": "dashdot"}
_PALETTE = [to_hex(f"C{i}") for i in range(10)]

_PANEL = """
<div class="iplot">
  <div class="iplot-curves" id="curves-{uid}"></div>
  <div class="iplot-axes">
    <label>x <input id="xmin-{uid}" placeholder="auto"> to <input id="xmax-{uid}" placeholder="auto"></label>
    <label>y <input id="ymin-{uid}" placeholder="auto"> to <input id="ymax-{uid}" placeholder="auto"></label>
    <label><input type="checkbox" id="logy-{uid}" {logy}> log y</label>
    <button id="reset-{uid}" type="button">reset</button>
  </div>
  <div id="plot-{uid}"></div>
</div>
<script>
(function() {{
  const D = {data}, uid = "{uid}";
  const el = id => document.getElementById(id + "-" + uid);
  const vis = D.curves.map(() => true);
  function range(a, b) {{
    const lo = parseFloat(el(a).value), hi = parseFloat(el(b).value);
    return isFinite(lo) && isFinite(hi) ? [lo, hi] : null;
  }}
  function draw() {{
    const logy = el("logy").checked, xr = range("xmin", "xmax"), yr = range("ymin", "ymax");
    const traces = D.curves.filter((c, i) => vis[i]).map(c => ({{x: c.x, y: c.y, name: c.label,
      mode: "lines", type: "scattergl", line: c.line, hoverlabel: {{namelength: -1}}}}));
    const lay = {{margin: {{l: 55, r: 15, t: 10, b: 40}}, height: 420, hovermode: "closest",
      xaxis: {{title: "step", zeroline: false}},
      yaxis: {{title: D.ylabel, type: logy ? "log" : "linear", zeroline: false}},
      legend: {{orientation: "h", y: -0.18, font: {{size: 10}}}}}};
    if (xr) lay.xaxis.range = xr;
    if (yr) lay.yaxis.range = logy ? yr.map(Math.log10) : yr;
    else if (!logy && D.ylim) lay.yaxis.range = D.ylim;
    Plotly.react(el("plot"), traces, lay, {{displaylogo: false, responsive: true}});
  }}
  D.curves.forEach((c, i) => {{
    const lab = document.createElement("label"), sw = document.createElement("span"),
          cb = document.createElement("input");
    lab.className = "iplot-curve"; sw.className = "iplot-swatch"; sw.style.background = c.line.color;
    cb.type = "checkbox"; cb.checked = true;
    cb.addEventListener("change", () => {{ vis[i] = cb.checked; draw(); }});
    lab.append(cb, sw, c.label);
    el("curves").appendChild(lab);
  }});
  ["xmin", "xmax", "ymin", "ymax", "logy"].forEach(k => el(k).addEventListener("change", draw));
  el("reset").addEventListener("click", () => {{
    ["xmin", "xmax", "ymin", "ymax"].forEach(k => el(k).value = "");
    el("logy").checked = D.logy;
    vis.fill(true);
    el("curves").querySelectorAll("input").forEach(cb => cb.checked = true);
    draw();
  }});
  draw();
}})();
</script>
"""


def _clean(arr):
    return [float(v) if np.isfinite(v) else None for v in np.asarray(arr, float)]


def _line(color, ls="-", width=1.4):
    return dict(color=to_hex(color), dash=_DASH[ls], width=width)


def panel(curves, ylabel, ylim=None, logy=False):
    """curves: [(label, step, values, line)] -> an HTML fragment."""
    uid = uuid.uuid4().hex[:10]
    data = dict(curves=[dict(label=lab, x=np.asarray(x).tolist(), y=_clean(y), line=line)
                        for lab, x, y, line in curves],
                ylabel=ylabel, ylim=None if ylim is None else [float(v) for v in ylim], logy=logy)
    return _PANEL.format(uid=uid, data=json.dumps(data, separators=(",", ":")),
                         logy="checked" if logy else "")


def _scheme_panel_curves(run, schemes, values):
    out = []
    for s in ["gd"] + [s for s in schemes if s != "gd"]:
        label, color, ls = _scheme(s)
        out.append((s, run.step, values(s), _line(color, ls, 2.2 if s in ("gd", "master_eq") else 1.4)))
    return out


def sharpness_panel(run):
    curves = _scheme_panel_curves(run, run.schemes, run.S)
    curves.append(("2/\u03b7", run.step, np.full(run.steps, run.thresh), _line("0.6", ":", 1.0)))
    return panel(curves, "sharpness S", ylim=gd_ylim(run.S("gd")))


def oscillation_panel(run):
    return panel(_scheme_panel_curves(run, run.schemes, run.x), "x = u\u00b7v",
                 ylim=gd_ylim(run.x("gd")))


def g_panel(run):
    return panel(_scheme_panel_curves(run, run.schemes, lambda n: A.g_of(run, n)),
                 "g = h(z) + y\u00b2/\u03b1", logy=True)


def reduced_panel(run, reduced_runs):
    """{label: ReducedRun} over their window against GD (and master_eq over the
    same window), labelled with RMSE. Returns (html, RMSE / MAE table)."""
    items = list(reduced_runs.items())
    curves = [("GD", run.step, run.S("gd"), _line("k", "-", 2.2))]
    for i, (lab, red) in enumerate(items):
        err = A.reconstruction_error(run, red)
        curves.append((f"{lab} (RMSE {err:.3f})", red.step, red.S, _line(_PALETTE[i % 10])))
    if "master_eq" in run.schemes:
        sel = (run.step >= items[0][1].epoch) & (run.step <= items[0][1].step[-1])
        curves.append(("master_eq", run.step[sel], run.S("master_eq")[sel],
                       _line(COLORS["taylor"], "--", 2.2)))
    table = "<br>".join(f"{lab}: RMSE {rmse:.4f}, MAE {mae:.4f}"
                        for lab, rmse, mae in A.reconstruction_table(run, reduced_runs))
    return panel(curves, "sharpness S", ylim=gd_ylim(run.S("gd"))), table


def _reduced_groups(m):
    r, n = m.red, m.n
    return {
        "Simplified models": {"fully simplified (ODE)": r["ode"], "discrete": r["discrete"],
                              "empirical coeffs": r["empirical_coeffs"],
                              "along-u": r["along_u"], "rotation": r["rotation"]},
        "nabla_S modes": {f"nabla_S, m={mm} ({len(m.fits[mm].lambdas)} used)": r[f"m{mm}"]
                          for mm in m.fits},
        "Full model": {f"m={n}, const coeffs": r[f"m{n}"], f"m={n} + emp. alpha": r["emp_alpha"],
                       f"m={n} + emp. alpha, beta": r["emp_alpha_beta"]},
        "Ansatz alpha": {f"m={n} + emp. alpha": r["emp_alpha"],
                         f"m={n} + ansatz alpha (capped at 1st {ALPHA_CAP})": r["theory_alpha"],
                         f"m={n} + ansatz alpha (uncapped)": r["theory_alpha_uncapped"],
                         f"m={n} + ansatz alpha (frozen at GD crossing)": r["theory_alpha_frozen"],
                         f"m={n}, const alpha": r[f"m{n}"]},
    }


# ===========================================================================
# HTML
# ===========================================================================

_STYLE = """
 body{font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;max-width:900px;margin:2rem auto;
      padding:0 1rem;color:#1a1a1a}
 h1{font-size:1.4rem} h2{font-size:1.15rem;margin-top:2.2rem;border-bottom:1px solid #ddd}
 h3{font-size:.95rem;margin-bottom:.2rem}
 pre{background:#f6f6f6;padding:.8rem;border-radius:6px;overflow-x:auto;font-size:12px}
 img{max-width:100%;border:1px solid #eee;border-radius:6px}
 .note{color:#a00;font-size:13px} .caption{color:#333;font-size:13px;margin:.2rem 0 .6rem}
 table{border-collapse:collapse} td{padding:.15rem .8rem .15rem 0} td:first-child{color:#666}
 .iplot{border:1px solid #eee;border-radius:6px;margin:.3rem 0 1rem;padding:.4rem .6rem}
 .iplot-curves{display:flex;flex-wrap:wrap;gap:.1rem .8rem}
 .iplot-curve{font-size:12px;display:inline-flex;align-items:center;gap:.25rem;white-space:nowrap}
 .iplot-swatch{display:inline-block;width:16px;height:3px;border-radius:2px}
 .iplot-axes{font-size:12px;display:flex;flex-wrap:wrap;gap:.2rem .8rem;align-items:center;margin:.3rem 0}
 .iplot-axes input:not([type]){width:4.5rem}
"""


def _plotly_tag():
    try:
        import plotly
        with open(os.path.join(os.path.dirname(plotly.__file__), "package_data",
                               "plotly.min.js"), encoding="utf-8") as f:
            return "<script>" + f.read() + "</script>"
    except (ImportError, OSError):
        return '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>'


def _summary_table(run):
    d = run.data
    rows = [("lr", run.lr), ("2/lr", f"{run.thresh:.4f}"), ("steps", run.steps),
            ("approach steps (to S >= 2/lr)", d.get("approach_steps")),
            ("seed step", run.seed_step), ("x0 at seed", f"{d['x0_seed']:.3e}"),
            ("probe every", d.get("probe_every")), ("schemes", ", ".join(run.schemes)),
            ("precision", ", ".join(f"{k} {v}" for k, v in d.get("precision", {}).items()))]
    return "<table>" + "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows) + "</table>"


# ===========================================================================
# Writing the figures and the supplement
# ===========================================================================

def _figure_and_caption(result):
    return result if isinstance(result, tuple) else (result, None)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def _show(fig):
    from IPython.display import display
    display(fig)


def _paper_setup(run_dir, dirname, style, modes):
    run = load_taylor_exp(run_dir)
    out_dir = os.path.join(run.path, dirname)
    os.makedirs(out_dir, exist_ok=True)
    m, reason = try_reduced_models(run, modes)
    if reason:
        print(f"reduced-model panels replaced by placeholders ({reason})")
    return run, out_dir, m, paper_panels(run, m, reason), style or PaperStyle()


def fit_numbers(run, m, mode_counts=()):
    """The grad S decay fits as plain numbers: per mode count (those in m.fits plus
    mode_counts) the modes kept, lambda_i, p_i, the relative residual and
    sum_i p_i lambda_i, the fit's estimate of kappa = grad S^perp . H grad S^perp /
    |grad S^perp|^2. kappa_lower_bound = (1 - a_1/a_0) / (2 eta) is exact up to the
    eta |H grad S^perp|^2 / (2 |grad S^perp|^2) it leaves out."""
    a, eta = m.a_emp, run.lr
    fits = {}
    for mm in sorted(set(m.fits) | set(mode_counts)):
        try:
            f = m.fits[mm] if mm in m.fits else sm.nablaS_invert(a, eta, mm)
        except ValueError as e:
            fits[mm] = {"error": str(e)}
            continue
        fits[mm] = {"modes": len(f.lambdas), "lambdas": f.lambdas.tolist(), "p": f.p.tolist(),
                    "rel_resid": f.rel_resid, "sum_p_lambda": float(f.p @ f.lambdas)}
    alpha = np.asarray(run.alpha[run.seed_step:], float)
    kappa = fits.get(m.n, {}).get("sum_p_lambda")
    return {"lr": eta, "probe_step": m.probe, "curve_length": len(a), "working_modes": m.n,
            "kappa": kappa, "kappa_lower_bound": float((1 - a[1] / a[0]) / (2 * eta)),
            "alpha_seed": float(alpha[0]), "alpha_mean": float(alpha.mean()),
            "two_eta_alpha_seed": float(2 * eta * alpha[0]),
            "two_eta_alpha_mean": float(2 * eta * alpha.mean()), "fits": fits}


def kappa_text(run, nums):
    """kappa against 2 eta alpha (the decay condition), from fit_numbers, as text."""
    k = nums["kappa"]
    ratio = lambda x: f"{k / x:.3g}" if k is not None and x else "n/a"
    kappa = f"{k:.4g}" if k is not None else "n/a (fit failed)"
    return "\n".join([
        f"run: {run.path}",
        f"eta = {nums['lr']:g}",
        f"kappa = {kappa}    (sum_i p_i lambda_i of the {nums['working_modes']}-mode fit "
        f"of the grad S decay at step {nums['probe_step']})",
        f"kappa >= {nums['kappa_lower_bound']:.4g}    (first step of the decay curve)",
        f"2 eta alpha = {nums['two_eta_alpha_seed']:.4g}    (alpha at the seed step: "
        f"{nums['alpha_seed']:.4g})",
        f"2 eta alpha_mean = {nums['two_eta_alpha_mean']:.4g}    (alpha averaged from the "
        f"seed step: {nums['alpha_mean']:.4g})",
        f"kappa / (2 eta alpha) = {ratio(nums['two_eta_alpha_seed'])}",
        f"kappa / (2 eta alpha_mean) = {ratio(nums['two_eta_alpha_mean'])}",
    ]) + "\n"


def make_figures(run_dir=None, dirname="figures", style=None, modes=MODES, show=False):
    """Save every paper panel as its own figure, <run_dir>/<dirname>/<name>.pdf
    (run_dir None: the last run saved), the decay-fit numbers (fit_numbers) to
    <dirname>/fits.json, and kappa against 2 eta alpha (kappa_text) to
    <dirname>/kappa.txt. style: a PaperStyle (sizes, fonts, format). modes: grad S
    decay modes of the reduced models. show displays each figure inline. Returns the
    paths, in order."""
    run, out_dir, m, panels, style = _paper_setup(run_dir, dirname, style, modes)
    paths = []
    if m is not None:
        nums = fit_numbers(run, m, style.decay_fits)
        paths.append(os.path.join(out_dir, "fits.json"))
        with open(paths[-1], "w") as f:
            json.dump(nums, f, indent=2)
        paths.append(os.path.join(out_dir, "kappa.txt"))
        with open(paths[-1], "w") as f:
            f.write(kappa_text(run, nums))
    with plt.rc_context(style.rc()):
        for name, draw in panels.items():
            fig, ax = plt.subplots(figsize=style.size(name))
            draw(ax, style)
            paths.append(os.path.join(out_dir, f"{name}.{style.fmt}"))
            _save_paper(fig, paths[-1], show)
    return paths


def make_megafigures(run_dir=None, dirname="figures", style=None, modes=MODES, show=False):
    """Save the 2x2 megafigures (MEGAFIGURES) to <run_dir>/<dirname>/<name>.pdf. Every
    panel keeps its own axis labels; a panel that is not available is left blank, and
    a megafigure with none available is skipped. modes as in make_figures. Returns the
    paths, in order."""
    run, out_dir, _, panels, style = _paper_setup(run_dir, dirname, style, modes)
    style = style.for_mega()
    paths = []
    with plt.rc_context(style.rc()):
        for mega, names in MEGAFIGURES.items():
            if not any(n in panels for n in names):
                continue
            fig, axes = plt.subplots(2, 2, figsize=style.size(mega, mega=True))
            for ax, name in zip(axes.flat, names):
                if name in panels:
                    panels[name](ax, style)
                else:
                    ax.set_axis_off()
            paths.append(os.path.join(out_dir, f"{mega}.{style.fmt}"))
            _save_paper(fig, paths[-1], show)
    return paths


def _save_paper(fig, path, show):
    fig.tight_layout()
    if show:
        _show(fig)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_supplement(run_dir=None, dirname="supplement", report_name="supplement.html",
                    modes=MODES):
    """Save the supplement figures to <run_dir>/<dirname>/ and write the
    self-contained <run_dir>/<report_name>: a summary, every supplement figure and
    interactive panel (with captions), then the resolved config. A figure that
    fails is noted in place. Returns (report path, [png paths])."""
    run = load_taylor_exp(run_dir)
    out_dir = os.path.join(run.path, dirname)
    os.makedirs(out_dir, exist_ok=True)
    m, reason = try_reduced_models(run, modes)

    title = os.path.relpath(run.path).replace(os.sep, " / ")
    body = [f"<h1>{title}</h1>", "<h2>Summary</h2>", _summary_table(run), "<h2>Figures</h2>"]
    if reason:
        body.append(f"<p class='note'>Reduced models failed ({reason}): "
                    "the reconstruction figures are skipped.</p>")
    elif m is None:
        body.append("<p class='note'>No grad S decay curves (simulate with probe_every set): "
                    "the reconstruction figures are skipped.</p>")
    elif m.failed:
        body.append("<p class='note'>grad S fit failed for " + ", ".join(
            f"m={k} ({v})" for k, v in m.failed.items()) + f"; using m={m.n}.</p>")
    pngs = []
    for label, make in supplement_entries(run, m):
        body.append(f"<h3>{label.removesuffix('.png').replace('_', ' ')}</h3>")
        try:
            out, caption = _figure_and_caption(make())
        except Exception as e:                      # noqa: BLE001 -- keep the rest of the report
            body.append(f"<p class='note'>skipped: {e}</p>")
            continue
        if isinstance(out, str):
            body.append(out)
        else:
            pngs.append(os.path.join(out_dir, label))
            _save(out, pngs[-1])
            with open(pngs[-1], "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            body.append(f"<img src='data:image/png;base64,{b64}' alt='{label}'>")
        if caption:
            body.append(f"<p class='caption'>{caption}</p>")
    body.append("<h2>Resolved config</h2><pre>" + json.dumps(run.config, indent=2) + "</pre>")

    report = os.path.join(run.path, report_name)
    with open(report, "w", encoding="utf-8") as f:
        f.write(f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
                f"<style>{_STYLE}</style>{_plotly_tag()}</head><body>\n"
                + "\n".join(body) + "\n</body></html>")
    return report, pngs
