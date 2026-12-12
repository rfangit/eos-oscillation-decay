"""Linear regression onto a target matrix with prescribed singular values."""

import numpy as np
import torch


def target_matrix(singular_values, dim=None, seed=0):
    """M = U diag(s) V^T with U, V Haar-random orthogonal (seeded), shape (dim, dim);
    dim defaults to len(singular_values), missing singular values are zero."""
    s = np.asarray(singular_values, float)
    d = len(s) if dim is None else int(dim)
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((d, d)))
    V, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return U @ np.diag(np.pad(s, (0, d - len(s)))) @ V.T


def make_linear_data(singular_values=(5, 2, 1, 0.5, 0.25), dim=None, n=None, seed=0,
                     dtype=torch.float64):
    """Targets y = M x for M = target_matrix(singular_values, dim, seed).
    n None: whitened inputs X = I (one example per basis vector), so the MSE loss is
    ||W - M||_F^2 / dim^2 for the end-to-end matrix W. Otherwise n i.i.d. N(0, I)
    inputs. Returns X, Y of shape (n, dim)."""
    M = target_matrix(singular_values, dim, seed)
    d = M.shape[0]
    if n is None:
        X = np.eye(d)
    else:
        X = np.random.default_rng(seed + 1).standard_normal((int(n), d))
    return torch.from_numpy(X).to(dtype), torch.from_numpy(X @ M.T).to(dtype)
