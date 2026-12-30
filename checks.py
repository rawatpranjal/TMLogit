"""Check the likelihood, gradients and generating networks before estimation."""

import itertools
import math

import numpy as np
import torch
from scipy.special import logsumexp

import simulation as pop
from likelihood import differences, grid, panel_logprob
from transformer import prepare


def reference(net, h, x, order):
    """Independent probability calculation with explicit loops and Cholesky."""
    logw, mu, sd, a = (v.detach().numpy() for v in net.distribution(h))
    rho = a / np.hypot(1, a)
    L = np.linalg.cholesky([[1, rho], [rho, 1]])
    z, w = np.polynomial.hermite.hermgauss(order if net.family != "class" else 1)
    w /= w.sum()
    total = []
    for i in range(len(mu)):
        terms = []
        for c, j, k in itertools.product(
            range(mu.shape[1]), range(len(z)), range(len(z))
        ):
            taste = mu[i, c] + sd[i, c] * (L @ (np.sqrt(2) * np.array([z[j], z[k]])))
            u = x.menus[i] @ np.r_[net.price.item(), taste]
            p = np.exp(u - logsumexp(u, 1, keepdims=True))
            terms.append(
                np.exp(logw[i, c]) * w[j] * w[k] * p[np.arange(8), x.choices[i]].prod()
            )
        total.append(np.log(sum(terms)))
    return np.array(total)


def gradient_errors(net, score, ll):
    ll.sum().backward()
    grad_errors = {}
    for name, param in net.named_parameters():
        if not torch.isfinite(param.grad).all():
            raise ValueError(name)
        # Check one dense direction in every parameter tensor.
        direction = torch.randn_like(param)
        direction /= direction.norm()
        analytic = (param.grad * direction).sum().item()
        with torch.no_grad():
            saved = param.clone()
            delta = 1e-5
            param.copy_(saved + delta * direction)
            plus = score().sum().item()
            param.copy_(saved - delta * direction)
            minus = score().sum().item()
            param.copy_(saved)
        grad_errors[name] = abs(analytic - (plus - minus) / (2 * delta))
    return grad_errors


def checks(models):
    torch.manual_seed(117)
    x, _, _ = pop.common_sample("train")
    h = prepare(*(v[:4] for v in x[:3]))
    diff = differences(
        torch.from_numpy(x.menus[:4]).double(), torch.from_numpy(x.choices[:4])
    )
    rule = grid(5, diff)
    result = {}
    for model in models:
        family = model.family
        net = model().double()
        with torch.no_grad():
            net.price.fill_(0.4)
            if family == "normal":
                net.loading.fill_(-0.6)

        def score():
            return panel_logprob(diff, *net(h, rule))

        ll = score()
        error = np.max(np.abs(ll.detach().numpy() - reference(net, h, x, 5)))
        grad_errors = gradient_errors(net, score, ll)
        if not (error <= 1e-10 and all(e <= 1e-7 for e in grad_errors.values())):
            raise ArithmeticError((family, error, grad_errors))
        if net.encoder.rank.grad.norm() < 1e-6:
            raise ArithmeticError("No gradient to history position")
        result[family] = dict(log_error=error, gradient_errors=grad_errors)
    return result


@torch.no_grad()
def specification(model, x):
    """Exhibit one finite network that gives the NumPy generating law."""
    family = model.family
    example = pop.Observed(*(v[:128] for v in x))
    h = prepare(*example[:3])
    d = pop.truth(family, example)
    teacher = model().double()
    enc = teacher.encoder
    enc.q.copy_(torch.eye(24, dtype=torch.float64) * math.sqrt(10 * math.sqrt(24)))
    enc.k.copy_(enc.q)
    enc.rank[0, 1] = enc.rank[1, 2] = 6.0
    teacher.price.fill_(pop.PRICE)
    teacher.head.bias.copy_(torch.from_numpy(pop.HEAD[family][:, 0]))
    teacher.head.weight.copy_(torch.from_numpy(pop.HEAD[family][:, 1:]))
    if family == "normal":
        teacher.loading.fill_(pop.RHO / math.sqrt(1 - pop.RHO**2))
    if family == "class":
        teacher.locations.copy_(torch.from_numpy(pop.LOCATIONS))
    lw, mu, sd, a = teacher.distribution(h)
    r = (a / torch.sqrt(1 + a * a)).expand_as(lw)
    errors = {}
    for key, estimated, exact in zip(
        ("reads", *d._fields),
        (enc(h), lw.exp(), mu, sd, r, teacher.price),
        (pop.reads(example), *d),
    ):
        errors[key] = float(np.max(np.abs(estimated.numpy() - exact)))
    if not all(e <= 1e-12 for e in errors.values()):
        raise AssertionError(errors)
    return errors
