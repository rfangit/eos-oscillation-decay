"""Cohen et al.'s chebyshev-k-n regression task."""

import numpy as np
import torch
from numpy.polynomial import chebyshev as cheb


def make_chebyshev_data(k=3, n=20, dtype=torch.float64):
    """Cohen et al.'s chebyshev-k-n: n points evenly spaced on [-1, 1], labeled
    noiselessly by the degree-k Chebyshev polynomial. Returns X, Y of shape (n, 1)."""
    X = torch.linspace(-1, 1, n, dtype=dtype)
    Y = torch.from_numpy(cheb.chebval(X.numpy(), np.eye(k + 1)[k])).to(dtype)
    return X.unsqueeze(1), Y.unsqueeze(1)
