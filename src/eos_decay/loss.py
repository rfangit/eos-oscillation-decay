"""
Model + data + loss compiled into functions of one flat parameter vector theta.
The model is only a template for functional_call; it is never mutated.

    theta0, L = build_loss(model, data, loss="mse")
    L.value(theta), L.grad(theta), L.value_and_grad(theta)

    P = L.point(theta, compute_dtype=None, grad_dtype=None)
    P.loss, P.grad          loss and gradient            (in grad_dtype)
    P.hvp(v), P.hvps(vs)    H v, for one or many v        (in compute_dtype)
    P.spectrum(k, ref_u)    top-k eigenpairs of H         (matvecs in compute_dtype)
    P.third(u, vs)          nabla^3 L(u, v, .) for each v (in compute_dtype);
                            third(u, [u]) is grad S (Hellmann-Feynman)

A Point is one theta whose autograd graphs are built once and reused by every
call above, so make one Point per theta and drop it when done. Results always come
back in theta's dtype, so a float64 theta can be measured with float32 derivatives.
"""

import copy

import torch
import torch.nn.functional as F
from torch.func import functional_call

from eos_decay.eigsolve import top_eig, sign_pin


def flat(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def make_unflatten(params):
    named = dict(params)
    shapes = [(name, p.shape, p.numel()) for name, p in named.items()]

    def unflatten(theta):
        out, i = {}, 0
        for name, shape, size in shapes:
            out[name] = theta[i:i + size].view(shape)
            i += size
        return out
    return unflatten


def _cat_mse(outputs, targets):
    """Damian et al.'s categorical MSE: ||f - y||^2 summed over outputs, averaged over
    examples (k times F.mse_loss for k outputs)."""
    return (outputs - targets).square().sum(-1).mean()


def _ce(outputs, targets):
    """Damian et al.'s ce loss log(1 + exp(-y f)) for +-1 targets, averaged
    over examples."""
    return F.softplus(-outputs * targets).mean()


LOSSES = {
    "mse": F.mse_loss,          # PyTorch default: mean over every element
    "cat_mse": _cat_mse,
    "ce": _ce,
}


def default_eig_tol(dtype):
    """Relative Lanczos residual to stop at. float32 matvecs bottom out near 1e-6,
    so aim a little above that. The error in S is quadratic in the residual, the
    error in u linear."""
    return 1e-9 if dtype == torch.float64 else 1e-5


class Point:
    def __init__(self, L, theta, compute_dtype=None, grad_dtype=None):
        self.L = L
        self.theta = theta.detach()
        self.dtype = compute_dtype or theta.dtype
        self.grad_dtype = grad_dtype or self.dtype
        self._graph_cache = None    # (theta leaf, loss, grad with its graph), compute dtype
        self._grad_cache = None     # (loss, grad) in grad_dtype, when it differs
        self._hu_cache = None       # (u, H u with its graph)

    def _graph(self):
        """theta, loss and gradient in the compute dtype; the gradient keeps its
        graph so HVPs and third derivatives can differentiate through it."""
        if self._graph_cache is None:
            th = self.theta.detach().to(self.dtype).requires_grad_(True)
            loss = self.L.loss_at(th)
            (g,) = torch.autograd.grad(loss, th, create_graph=True)
            self._graph_cache = (th, loss, g)
        return self._graph_cache

    def _loss_and_grad(self):
        if self.grad_dtype == self.dtype:
            _, loss, g = self._graph()
            return loss, g
        if self._grad_cache is None:
            th = self.theta.detach().to(self.grad_dtype).requires_grad_(True)
            loss = self.L.loss_at(th)
            self._grad_cache = (loss, torch.autograd.grad(loss, th)[0])
        return self._grad_cache

    @property
    def loss(self):
        return self._loss_and_grad()[0].item()

    @property
    def grad(self):
        return self._loss_and_grad()[1].detach().to(self.theta.dtype)

    def _vjp(self, out, th, vs):
        """[d(v . out)/d theta for v in vs], computed in one batched backward pass
        (looping instead if a layer cannot be batched)."""
        if not vs:
            return []
        V = torch.stack([v.to(self.dtype) for v in vs])
        if self.L.batch_backward:
            try:
                G = torch.autograd.grad(out, th, grad_outputs=V, retain_graph=True,
                                        is_grads_batched=True)[0]
                return list(G.to(self.theta.dtype))
            except (RuntimeError, NotImplementedError):
                self.L.batch_backward = False
        return [torch.autograd.grad(out, th, grad_outputs=v, retain_graph=True)[0]
                .to(self.theta.dtype) for v in V]

    def _hvp(self, v, out_dtype):
        th, _, g = self._graph()
        Hv = torch.autograd.grad(g, th, grad_outputs=v.to(self.dtype), retain_graph=True)[0]
        return Hv.to(out_dtype)

    def hvp(self, v):
        return self._hvp(v, self.theta.dtype)

    def hvps(self, vs):
        th, _, g = self._graph()
        return self._vjp(g, th, vs)

    def spectrum(self, k=1, ref_u=None, restarts=2):
        """Top-k eigenpairs (vals (k,), vecs (n, k)), descending, with each vector's
        sign matched to ref_u. Only the matvecs run in the compute dtype; the Lanczos
        vectors are kept in the wider of theta's and the compute dtype."""
        basis = torch.promote_types(self.theta.dtype, self.dtype)
        tol = self.L.eig_tol or default_eig_tol(self.dtype)
        vals, vecs = top_eig(lambda v: self._hvp(v, basis), self.theta.numel(), basis,
                             self.theta.device, k, tol=tol, v0=ref_u, restarts=restarts)
        vecs = vecs.to(self.theta.dtype)
        vecs = sign_pin(vecs / vecs.norm(dim=0, keepdim=True), ref_u)
        return vals.to(self.theta.dtype), vecs

    def third(self, u, vs):
        """nabla^3 L(u, v, .) for each v, as the gradient of v . (H u) with v held
        fixed. H u is built once per u and shared by every v."""
        if self._hu_cache is None or self._hu_cache[0] is not u:
            th, _, g = self._graph()
            (Hu,) = torch.autograd.grad(g, th, grad_outputs=u.to(self.dtype),
                                        create_graph=True, retain_graph=True)
            self._hu_cache = (u, Hu)
        Hu = self._hu_cache[1]
        if not Hu.requires_grad:                    # the loss is quadratic in theta
            return [torch.zeros_like(self.theta) for _ in vs]
        return self._vjp(Hu, self._graph()[0], vs)


class Loss:
    def __init__(self, model, data, loss_fn, unflatten, dtype, eig_tol=None):
        self.loss_fn = loss_fn
        self.unflatten = unflatten
        self.dtype = dtype                  # the dtype model and data were built in
        self.eig_tol = eig_tol              # None: default_eig_tol of the compute dtype
        self.batch_backward = True
        self._copies = {dtype: (model, *data)}

    def loss_at(self, theta):
        """The loss at theta, computed in theta's dtype (model and data are cast to
        it once and cached)."""
        if theta.dtype not in self._copies:
            model, x, y = self._copies[self.dtype]
            cast = lambda t: t.to(theta.dtype) if t.is_floating_point() else t
            self._copies[theta.dtype] = (copy.deepcopy(model).to(theta.dtype), cast(x), cast(y))
        model, x, y = self._copies[theta.dtype]
        return self.loss_fn(functional_call(model, self.unflatten(theta), (x,)), y)

    def value(self, theta):
        with torch.no_grad():
            return self.loss_at(theta.detach())

    def value_and_grad(self, theta):
        theta = theta.detach().requires_grad_(True)
        loss = self.loss_at(theta)
        return loss.detach(), torch.autograd.grad(loss, theta)[0]

    def grad(self, theta):
        return self.value_and_grad(theta)[1]

    def point(self, theta, compute_dtype=None, grad_dtype=None):
        return Point(self, theta, compute_dtype, grad_dtype)


def build_loss(model, data, loss="mse", eig_tol=None):
    """(model, (inputs, targets), loss) -> (theta0, Loss). `loss` is a key of LOSSES
    or a callable (outputs, targets) -> scalar."""
    loss_fn = LOSSES[loss] if isinstance(loss, str) else loss
    theta0 = flat([p.detach() for p in model.parameters()])
    unflatten = make_unflatten(model.named_parameters())
    return theta0, Loss(model, data, loss_fn, unflatten, theta0.dtype, eig_tol)
