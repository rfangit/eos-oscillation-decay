"""
Top-k eigenpairs of a symmetric operator given only as a matvec.

Small operators (k >= n) are built densely and diagonalized. Otherwise each pass is
Lanczos with full re-orthogonalization that stops as soon as the top-k Ritz pairs
converge; from a good warm start that takes 2-3 matvecs. A pass that reaches its
basis-size ceiling without converging can be restarted (`restarts`) from its own
Ritz vectors with a basis twice as large.
"""

import torch


def _tridiag_eigh(alpha, beta, m):
    """Eigenpairs (ascending) of the m x m Lanczos tridiagonal matrix."""
    T = torch.diag(alpha[:m]) + torch.diag(beta[1:m], 1) + torch.diag(beta[1:m], -1)
    return torch.linalg.eigh(T)


def _lanczos(matvec, n, dtype, device, k, ncv, tol, v0):
    """One Lanczos pass with at most ncv vectors. Returns (vals, vecs, resid): the
    top-k Ritz pairs and their largest relative residual ||H v - lambda v|| / |lambda|."""
    ncv = min(ncv, n)
    Q = torch.zeros(n, ncv, dtype=dtype, device=device)
    alpha = torch.zeros(ncv, dtype=dtype, device=device)
    beta = torch.zeros(ncv, dtype=dtype, device=device)

    q = torch.randn(n, dtype=dtype, device=device) if v0 is None else v0.to(dtype=dtype, device=device)
    Q[:, 0] = q / q.norm()
    w = matvec(Q[:, 0])
    alpha[0] = w @ Q[:, 0]
    w = w - alpha[0] * Q[:, 0]

    m, resid = ncv, float("inf")
    for j in range(1, ncv):
        w = w - Q[:, :j] @ (Q[:, :j].T @ w)              # full re-orthogonalization
        b = w.norm()
        if b <= tol * alpha[:j].abs().max():             # the Krylov space is invariant
            if j >= k:                                   # and already holds the top k
                m, resid = j, 0.0
                break
            w = torch.randn(n, dtype=dtype, device=device)       # continue in a new direction
            w = w - Q[:, :j] @ (Q[:, :j].T @ w)
            b = torch.zeros((), dtype=dtype, device=device)
            Q[:, j] = w / w.norm()
        else:
            Q[:, j] = w / b
        beta[j] = b
        w = matvec(Q[:, j])
        alpha[j] = w @ Q[:, j]
        w = w - alpha[j] * Q[:, j] - b * Q[:, j - 1]

        if j + 1 > k:
            # Ritz pair i has residual ||w|| * |last component of its eigenvector of T|.
            evals, evecs = _tridiag_eigh(alpha, beta, j + 1)
            top = torch.argsort(evals, descending=True)[:k]
            scale = evals[top].abs().clamp_min(torch.finfo(dtype).tiny)
            resid = float((w.norm() * evecs[j, top].abs() / scale).max())
            if resid <= tol:
                m = j + 1
                break

    evals, evecs = _tridiag_eigh(alpha, beta, m)
    top = torch.argsort(evals, descending=True)[:k]
    vecs = Q[:, :m] @ evecs[:, top]
    return evals[top], vecs / vecs.norm(dim=0, keepdim=True), resid


def _dense_eigh(matvec, n, dtype, device, k):
    E = torch.eye(n, dtype=dtype, device=device)
    H = torch.stack([matvec(E[:, i]) for i in range(n)], dim=1)
    evals, evecs = torch.linalg.eigh((H + H.T) / 2)
    top = torch.argsort(evals, descending=True)[:k]
    return evals[top], evecs[:, top]


def top_eig(matvec, n, dtype, device, k, ncv=None, tol=1e-9, v0=None, restarts=0):
    """Top-k eigenpairs, descending: (vals (k,), vecs (n, k)).

    ncv      : basis-size ceiling of the first pass (default max(12, 2k + 8)).
    tol      : relative residual at which a pair counts as converged.
    v0       : warm start, e.g. the previous top eigenvector.
    restarts : extra passes allowed while unconverged, each from the sum of the
               previous top-k Ritz vectors with the ceiling doubled (at most 16x).
               Restarting stops once a pass fails to halve the residual, i.e. the
               matvec's own rounding error has been reached.
    """
    if k >= n:
        return _dense_eigh(matvec, n, dtype, device, k)
    ncv = ncv or max(12, 2 * k + 8)
    prev = float("inf")
    for r in range(restarts + 1):
        vals, vecs, resid = _lanczos(matvec, n, dtype, device, k, ncv * 2 ** min(r, 4), tol, v0)
        if resid <= tol or resid > prev / 2:
            break
        prev, v0 = resid, vecs.sum(dim=1)
    return vals, vecs


def sign_pin(vecs, ref):
    """Flip columns of vecs so each has a positive dot product with the matching
    column of ref ((n,) or (n, k)). ref None: unchanged."""
    if ref is None:
        return vecs
    ref = ref if ref.dim() > 1 else ref.unsqueeze(1)
    for i in range(min(ref.shape[1], vecs.shape[1])):
        if vecs[:, i] @ ref[:, i] < 0:
            vecs[:, i] = -vecs[:, i]
    return vecs
