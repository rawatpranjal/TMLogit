"""Independent quadrature and distribution moments, shared by both studies."""

import numpy as np
from scipy.special import logsumexp

from simulation import Distribution


def unpack(data, tag=""):
    arrays = [data[key + tag].astype(float) for key in Distribution._fields[:-1]]
    d = Distribution(
        *arrays, float(data["price" + ("_early" if tag == "_early" else "")])
    )
    if not all(np.isfinite(v).all() for v in d):
        raise ValueError("Nonfinite distribution")
    np.testing.assert_allclose(d.weight.sum(1), 1.0, rtol=0, atol=1e-12)
    if (d.weight <= 0).any() or (d.sd < 0).any() or (abs(d.rho) >= 1).any():
        raise ValueError("Invalid distribution")
    return d


def moments(d):
    m = (d.weight[..., None] * d.mean).sum(1)
    dev = d.mean - m[:, None]
    var = (d.weight[..., None] * (d.sd**2 + dev**2)).sum(1)
    cov = (d.weight * (d.rho * d.sd.prod(2) + dev.prod(2))).sum(1)
    return np.column_stack([m, var, cov, cov / np.sqrt(var.prod(1))])


def integrate(d, x, order):
    """Independent quadrature. Return individual log scores and price changes."""
    if not np.any(d.sd):
        order = 1
    z, w = np.polynomial.hermite.hermgauss(order)
    grid = np.array(np.meshgrid(z, z)).reshape(2, -1).T * np.sqrt(2)
    mass = np.outer(w, w).ravel() / np.pi
    result = []
    for start in range(0, len(x.choices), 64):
        b = slice(start, start + 64)
        r = d.rho[b, :, None]
        ng = r * grid[:, 0] + np.sqrt(1 - r * r) * grid[:, 1]
        noise = np.stack([np.broadcast_to(grid[:, 0], ng.shape), ng], axis=-1)
        tastes = (d.mean[b, :, None] + d.sd[b, :, None] * noise).reshape(len(r), -1, 2)
        weight = (d.weight[b, :, None] * mass).reshape(len(r), -1)
        menus = x.menus[b].astype(float)
        u = menus[..., 1:].reshape(len(r), -1, 2) @ tastes.transpose(0, 2, 1)
        u = u.reshape(*menus.shape[:3], -1) + d.price * menus[..., :1]
        lp = u - logsumexp(u, axis=2, keepdims=True)
        chosen = lp[np.arange(len(r))[:, None], np.arange(8), x.choices[b]]
        lw = np.log(weight)
        joint = logsumexp(lw + chosen.sum(1), axis=1)
        first = logsumexp(lw + chosen[:, 0], axis=1)
        prior = logsumexp(lw + chosen[:, 3], axis=1)
        after = lw + chosen[:, :3].sum(1)
        post = logsumexp(after + chosen[:, 3], axis=1) - logsumexp(after, axis=1)
        # Raise option zero's first-menu price by 0.5 in original menu units.
        new = u[:, 0].copy()
        new[:, 0] += 0.5 * d.price
        change = np.exp(new - logsumexp(new, axis=1, keepdims=True)) - np.exp(lp[:, 0])
        delta = np.einsum("bjk,bk->bj", change, weight)
        np.testing.assert_allclose(delta.sum(1), 0.0, atol=1e-12)
        result.append(np.column_stack([joint, first, prior, post, delta]))
    return np.concatenate(result)


def rmse(v):
    return float(np.sqrt(np.mean(v**2)))


def summary(score):
    return dict(
        nll=-score[:, 0].mean() / 8,
        first=-score[:, 1].mean(),
        fourth_prior=-score[:, 2].mean(),
        fourth_post=-score[:, 3].mean(),
        price_change=score[:, 4].mean(),
    )
