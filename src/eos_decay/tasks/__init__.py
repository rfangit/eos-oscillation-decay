"""
Tasks and the config -> system builder.

A config dict (saved as train_chkpt/config.yaml) is the complete spec of a system:

    cfg = {"task":  {"name": "chebyshev", "k": 3, "n": 20},
           "model": {"arch": "mlp", "widths": [50], "activation": "tanh", "init_scale": 0.3,
                     "zero_bias": False},
           "loss": "mse", "lr": 0.07, "seed": 0, "dtype": "float32", "device": "cpu"}
    net, theta0, L, meta = build_bundle(cfg)

The `task` block (minus `name`) goes to the task's data builder and the `model`
block (minus `arch`) to the architecture builder, so a new task is one module plus
an entry in TASKS, and a new architecture a module plus an entry in
architectures/registry.py.

Tasks, one module each
  chebyshev : Cohen et al.'s chebyshev-k-n regression.
  cifar10   : a small full-batch CIFAR-10 subset, flat images and one-hot (or +-1) targets.
  sorting   : minGPT's sorting task, integer tokens and one-hot next tokens.
  linear    : regression onto a matrix with prescribed singular values (deep linear nets).
"""

import torch

from eos_decay.architectures.registry import ARCHITECTURES, resolve_model
from eos_decay.loss import build_loss
from eos_decay.tasks.chebyshev import make_chebyshev_data
from eos_decay.tasks.cifar10 import make_cifar10_data
from eos_decay.tasks.linear import make_linear_data
from eos_decay.tasks.sorting import make_sorting_data

TASKS = {"chebyshev": make_chebyshev_data, "cifar10": make_cifar10_data,
         "sorting": make_sorting_data, "linear": make_linear_data}


def resolve_dtype(name):
    return name if isinstance(name, torch.dtype) else getattr(torch, str(name).replace("torch.", ""))


def resolve_device(name):
    if name in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def build_bundle(cfg):
    """Config -> (net, theta0, L, meta). The model block may name a preset
    (architectures/registry.py); meta["model"] holds the constructor arguments actually
    used. The net is drawn under a float64 default right after reseeding, so float32
    and float64 runs of one seed start bit-identical. out_dim (and an MLP's in_dim)
    default to the data's, and so do a sequence model's vocab and out_positions
    (integer-token inputs, targets flattened over positions). Optional cfg key: eig_tol (see loss.build_loss)."""
    dtype = resolve_dtype(cfg["dtype"])
    device = resolve_device(cfg.get("device", "auto"))
    task = {k: v for k, v in cfg["task"].items() if k != "name"}
    arch, model = resolve_model(cfg["model"])

    torch.set_default_dtype(torch.float64)
    X, Y = TASKS[cfg["task"]["name"]](**task, dtype=dtype)
    model.setdefault("out_dim", Y.shape[-1])
    if arch in ("mlp", "deep_linear"):
        model.setdefault("in_dim", X.shape[-1])
    if not X.is_floating_point():
        model.setdefault("vocab", Y.shape[-1])
        model.setdefault("out_positions", Y.shape[0] // X.shape[0])

    torch.manual_seed(cfg["seed"])
    net = ARCHITECTURES[arch](**model, dtype=dtype).to(device)
    theta0, L = build_loss(net, (X.to(device), Y.to(device)), loss=cfg["loss"],
                           eig_tol=cfg.get("eig_tol"))
    meta = {"dtype": str(dtype).replace("torch.", ""), "device": device,
            "n_params": int(theta0.numel()), "model": {"arch": arch, **model}}
    return net, theta0, L, meta
