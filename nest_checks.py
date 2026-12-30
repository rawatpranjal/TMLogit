"""Check logit, nested logit and cross-nested logit independently of training."""

import math

import numpy as np
import torch

from checks import gradient_errors
from nest_simulation import STRUCTURE, coefficients, probabilities
from simulation import HEAD, PRICE, Observed, history
from transformer import prepare


def structure(net):
    lam = net.dissimilarity.item() if hasattr(net, "raw_lambda") else None
    alpha = net.brand_logit.sigmoid().item() if hasattr(net, "brand_logit") else None
    return lam, alpha


@torch.no_grad()
def limits(net, v):
    lp = net.log_probs(v)
    torch.testing.assert_close(lp.exp().sum(-1), torch.ones_like(v[..., 0]))
    torch.testing.assert_close(net.log_probs(v + 30), lp)
    order = torch.tensor([2, 1, 3, 0])
    for partner in net.buffers():
        partner.copy_(order.argsort()[partner[order]])
    torch.testing.assert_close(net.log_probs(v[..., order]), lp[..., order])
    if net.family == "logit":
        return
    if net.family == "cross":
        # On the brand boundary only the brand pairs contribute.
        net.brand_logit.fill_(math.inf)
        brand = net.log_numerator(v, net.brand).log_softmax(-1)
        torch.testing.assert_close(net.log_probs(v), brand)
        net.brand_logit.fill_(-0.7)
    net.raw_lambda.fill_(math.inf)
    torch.testing.assert_close(net.log_probs(v), v.log_softmax(-1))


@torch.no_grad()
def specification(model, x, h):
    # Construct a separate network to verify that the recovery law is attainable.
    net = model().double()
    enc = net.encoder
    enc.q.copy_(torch.eye(24, dtype=torch.float64) * math.sqrt(10 * math.sqrt(24)))
    enc.k.copy_(enc.q)
    enc.rank[0, 1] = enc.rank[1, 2] = 6.0
    net.price.fill_(PRICE)
    net.head.bias.copy_(torch.from_numpy(HEAD["normal"][:2, 0]))
    net.head.weight.copy_(torch.from_numpy(HEAD["normal"][:2, 1:]))
    lam, alpha = STRUCTURE[model.family]
    if lam is not None:
        net.raw_lambda.fill_(math.log(lam / (1 - lam)))
    if alpha is not None:
        net.brand_logit.fill_(math.log(alpha / (1 - alpha)))
    true = coefficients(x)
    np.testing.assert_allclose(net.coefficients(h), true, rtol=0, atol=1e-12)
    v = np.einsum("ntjk,nk->ntj", x.menus, true)
    ref = probabilities(v, lam, alpha)
    actual = net.log_probs(torch.from_numpy(v)).exp().numpy()
    np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-12)
    return float(np.max(np.abs(actual - ref)))


def check_models(models):
    rng = np.random.default_rng(319)
    torch.manual_seed(117)
    x = Observed(
        *history(rng, 12), rng.normal(size=(12, 8, 4, 3)), rng.integers(4, size=(12, 8))
    )
    h = prepare(*x[:3])
    menus, choices = map(torch.from_numpy, x[3:])
    report = {}
    for model in models:
        net = model().double()
        with torch.no_grad():
            net.price.fill_(-0.6)
            net.encoder.ff[-1].weight.normal_(0, 0.1)
            if net.family == "cross":
                net.brand_logit.fill_(0.8)

        def score():
            return net(h, menus, choices)

        v = (menus * net.coefficients(h)[:, None, None, :]).sum(-1).detach()
        ref = probabilities(v.numpy(), *structure(net))
        np.testing.assert_allclose(
            net.log_probs(v).detach().exp(), ref, rtol=0, atol=1e-12
        )
        ll = score()
        expected = np.log(np.take_along_axis(ref, x.choices[..., None], axis=2)).sum(
            (1, 2)
        )
        np.testing.assert_allclose(ll.detach(), expected, rtol=0, atol=1e-11)
        errors = gradient_errors(net, score, ll)
        if not all(e < 1e-7 for e in errors.values()):
            raise ArithmeticError(errors)
        required = [net.encoder.rank, *net.parameters(recurse=False)]
        if any(p.grad.norm() < 1e-8 for p in required):
            raise ArithmeticError(
                "Missing gradient to history, price or nest parameters"
            )
        limits(net, v)
        report[model.family] = dict(
            panel_error=float(abs(ll.detach().numpy() - expected).max()),
            gradient_errors=errors,
            specification_error=specification(model, x, h),
            limits_and_relabeling=True,
        )
    return report
