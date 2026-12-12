"""
On-disk formats. One experiment is one run dir:

    <run_dir>/train_chkpt/   config.yaml, theta.pt (theta, u), trace.npz
    <run_dir>/taylor_exp/    data.npz (per-step arrays), curves.npz (nabla_S
                             decay curves), meta.json (scalars + config)

  * save_train_chkpt / load_train_chkpt : a network trained by `train`. The
    config rebuilds the net deterministically, so only theta, u and the trace are
    stored.
  * save_taylor_exp / load_taylor_exp : a `simulate` result, loaded as a
    `TaylorExp` with named accessors.
  * save_intervention / load_intervention : an `interventions.intervene` result,
    in <run_dir>/intervention/: vanilla.npz, e<epoch>.npz per branch, meta.json.
  * save_scout / load_scout : one learning rate of a scout, in the run dir given:
    trace.npz, config.yaml, summary.json (the notebook saves its figures alongside).

The train, taylor_exp and intervention saves record their run dir in
runs/last_run.txt, relative to the working directory (the notebook's folder);
load_taylor_exp() and load_intervention() with no run dir load it.
"""

import os
import json
from dataclasses import dataclass, field

import numpy as np
import torch
import yaml


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(f"not JSON-serializable: {type(o)}")


TRAIN_CHKPT = "train_chkpt"
TAYLOR_EXP = "taylor_exp"
INTERVENTION = "intervention"
LAST_RUN = os.path.join("runs", "last_run.txt")


def _record_last_run(run_dir):
    os.makedirs(os.path.dirname(LAST_RUN), exist_ok=True)
    with open(LAST_RUN, "w") as f:
        f.write(os.path.abspath(run_dir))


def last_run():
    """The run dir most recently saved to, from runs/last_run.txt."""
    if not os.path.exists(LAST_RUN):
        raise FileNotFoundError(f"no run recorded yet ({LAST_RUN} missing); pass a run dir")
    with open(LAST_RUN) as f:
        return f.read().strip()


# ---------------------------------------------------------------------------
# trained networks
# ---------------------------------------------------------------------------

def save_scout(run_dir, cfg, trace, summary):
    """One scout run (a single lr): run_dir/trace.npz, config.yaml (cfg with its
    lr and scout settings) and summary.json (analysis.edge_summary). The notebook
    saves its figures alongside."""
    os.makedirs(run_dir, exist_ok=True)
    np.savez(os.path.join(run_dir, "trace.npz"), **trace.arrays())
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=_jsonable)
    return run_dir


def load_scout(run_dir):
    """(trace arrays dict, cfg, summary) of a saved scout run."""
    with np.load(os.path.join(run_dir, "trace.npz")) as z:
        arrays = {k: z[k] for k in z.files}
    with open(os.path.join(run_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(run_dir, "summary.json")) as f:
        summary = json.load(f)
    return arrays, cfg, summary


def save_train_chkpt(run_dir, cfg, trace):
    save_dir = os.path.join(run_dir, TRAIN_CHKPT)
    os.makedirs(save_dir, exist_ok=True)
    torch.save({"theta": trace.theta.detach().cpu(), "u": trace.u.detach().cpu(),
                "reached": bool(trace.reached)}, os.path.join(save_dir, "theta.pt"))
    np.savez(os.path.join(save_dir, "trace.npz"), **trace.arrays())
    with open(os.path.join(save_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    _record_last_run(run_dir)
    return save_dir


def load_train_chkpt(run_dir, dtype=None, device=None, eig_tol=None):
    """Returns (L, theta, u, meta); meta carries the config and the trace arrays.
    dtype / device / eig_tol override the saved config."""
    from eos_decay.tasks import build_bundle

    save_dir = os.path.join(run_dir, TRAIN_CHKPT)
    with open(os.path.join(save_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    if dtype is not None:
        cfg["dtype"] = str(dtype).replace("torch.", "")
    if device is not None:
        cfg["device"] = device
    if eig_tol is not None:
        cfg["eig_tol"] = eig_tol
    _, theta0, L, meta = build_bundle(cfg)
    blob = torch.load(os.path.join(save_dir, "theta.pt"), map_location="cpu")
    theta = blob["theta"].to(dtype=theta0.dtype, device=theta0.device)
    u = blob["u"].to(dtype=theta0.dtype, device=theta0.device)
    meta.update(config=cfg, reached=blob["reached"],
                trace=dict(np.load(os.path.join(save_dir, "trace.npz"))))
    return L, theta, u, meta


# ---------------------------------------------------------------------------
# taylor expansion experiments
# ---------------------------------------------------------------------------

def save_taylor_exp(run_dir, out, cfg):
    """`out` is the dict returned by simulate; cfg is stored alongside in meta.json."""
    save_dir = os.path.join(run_dir, TAYLOR_EXP)
    os.makedirs(save_dir, exist_ok=True)
    arrays = {k: v for k, v in out.items() if isinstance(v, np.ndarray)}
    meta = {k: v for k, v in out.items()
            if not isinstance(v, np.ndarray) and k != "decay_curves"}
    meta["config"] = cfg
    np.savez(os.path.join(save_dir, "data.npz"), **arrays)
    np.savez(os.path.join(save_dir, "curves.npz"),
             **{f"step_{k}": np.asarray(v) for k, v in out.get("decay_curves", {}).items()})
    with open(os.path.join(save_dir, "meta.json"), "w") as f:
        json.dump(meta, f, default=_jsonable)
    _record_last_run(run_dir)
    return save_dir


def _load_data(save_dir):
    out = {}
    with np.load(os.path.join(save_dir, "data.npz")) as z:
        out.update({k: z[k] for k in z.files})
    with np.load(os.path.join(save_dir, "curves.npz")) as z:
        out["decay_curves"] = {int(k.split("_")[1]): z[k] for k in z.files}
    with open(os.path.join(save_dir, "meta.json")) as f:
        out.update(json.load(f))
    return out


@dataclass
class TaylorExp:
    """A loaded taylor_exp. x() / y() / S() take 'gd' or a scheme name; every
    other recorded array (alpha, beta, u_dot_gradS, u_overlap, u_cos,
    gradS_cos, decay_curves, ...) is an attribute."""
    data: dict
    path: str = ""
    lr: float = field(init=False)
    steps: int = field(init=False)
    seed_step: int = field(init=False)
    schemes: list = field(init=False)
    config: dict = field(init=False)

    def __post_init__(self):
        d = self.data
        self.lr = float(d["lr"])
        self.steps = int(d["steps"])
        self.seed_step = int(d.get("seed_step", 0))
        self.schemes = list(d.get("scheme_names", []))
        self.config = dict(d.get("config", {}))

    @property
    def step(self):
        return np.arange(self.steps)

    @property
    def thresh(self):
        return 2.0 / self.lr

    def _get(self, prefix, traj):
        key = f"{prefix}_{traj}"
        if key not in self.data:
            raise KeyError(f"no {key}; have schemes {self.schemes}")
        return self.data[key]

    def x(self, traj="gd"):
        """Eigenvector-oscillation amplitude x = u . v."""
        return self._get("x", traj)

    def y(self, traj="gd"):
        """Sharpness offset y = gradS_perp . v (period-2-free)."""
        return self._get("y", traj)

    def S(self, traj="gd"):
        """Exact S for 'gd'; the predicted 2/lr + y + (gradS.u) x for a scheme."""
        return self._get("S", traj)

    def loss(self, traj="gd"):
        return self._get("loss", traj)

    def __getattr__(self, key):
        if key != "data" and key in self.data:
            return self.data[key]
        raise AttributeError(key)

    def __repr__(self):
        return (f"TaylorExp(steps={self.steps}, lr={self.lr:g}, "
                f"seed_step={self.seed_step}, schemes={self.schemes})")


def load_taylor_exp(run_dir=None):
    """The taylor_exp in run_dir; None -> the last saved run."""
    run_dir = os.path.normpath(run_dir or last_run())
    return TaylorExp(data=_load_data(os.path.join(run_dir, TAYLOR_EXP)), path=run_dir)


# ---------------------------------------------------------------------------
# learning-rate interventions
# ---------------------------------------------------------------------------

def save_intervention(run_dir, out, cfg):
    """`out` is the dict returned by interventions.intervene; cfg goes in meta.json."""
    save_dir = os.path.join(run_dir, INTERVENTION)
    os.makedirs(save_dir, exist_ok=True)
    np.savez(os.path.join(save_dir, "vanilla.npz"), **out["vanilla"])
    for e, arrays in out["branches"].items():
        np.savez(os.path.join(save_dir, f"e{e}.npz"), **arrays)
    meta = {k: v for k, v in out.items() if k not in ("vanilla", "branches")}
    meta["config"] = cfg
    with open(os.path.join(save_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=_jsonable)
    _record_last_run(run_dir)
    return save_dir


@dataclass
class Intervention:
    """A loaded intervention. traces[None] is the vanilla run, traces[e] the branch
    dropping the lr at step e; each holds step, loss, S, lr, x."""
    traces: dict
    lr: float
    steps: int
    epochs: list
    factor: float
    hold: int
    approach_steps: int
    config: dict
    path: str = ""

    @property
    def thresh(self):
        return 2.0 / self.lr


def load_intervention(run_dir=None):
    """The intervention in run_dir; None -> the last saved run."""
    run_dir = os.path.normpath(run_dir or last_run())
    save_dir = os.path.join(run_dir, INTERVENTION)
    with open(os.path.join(save_dir, "meta.json")) as f:
        meta = json.load(f)

    def load(name):
        with np.load(os.path.join(save_dir, name)) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["step"] = np.arange(len(arrays["S"]))
        return arrays

    traces = {None: load("vanilla.npz")}
    traces.update({e: load(f"e{e}.npz") for e in meta["epochs"]})
    return Intervention(traces=traces, lr=meta["lr"], steps=meta["steps"],
                        epochs=meta["epochs"], factor=meta["factor"], hold=meta["hold"],
                        approach_steps=meta["approach_steps"], config=meta["config"],
                        path=run_dir)
