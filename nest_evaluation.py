"""Recovery, substitution and held-out scoring for the three logit models."""

import numpy as np
import torch

from evaluation import rmse
from nest_checks import structure
from nest_simulation import STRUCTURE, coefficients, probabilities
from simulation import swapped
from transformer import prepare

TERMS = ("price", "x1", "x2", "total")
DESTINATIONS = ("own", "brand", "style", "neither")


def terms(x, slopes):
    parts = x.menus * slopes[:, None, None, :]
    return [*np.moveaxis(parts, -1, 0), parts.sum(-1)]


def losses(x, p):
    return -np.log(np.take_along_axis(p, x.choices[..., None], axis=-1)[..., 0])


@torch.no_grad()
def predict(net, x):
    """Check the fitted panel likelihood against the independent choice rule."""
    history = prepare(*x[:3])
    b = net.coefficients(history).double().numpy()
    v = terms(x, b)[-1]
    p = probabilities(v, *structure(net))
    loss = losses(x, p)
    ll = net(history, torch.from_numpy(x.menus), torch.from_numpy(x.choices))
    np.testing.assert_allclose(ll, -loss.sum(1), atol=3e-5, rtol=0)
    return b, p, loss


def scores(loss):
    # With tastes fixed by history, earlier choices cannot update the prediction.
    fourth = loss[:, 3].mean()
    return dict(
        nll=loss.mean(),
        first=loss[:, 0].mean(),
        fourth_prior=fourth,
        fourth_post=fourth,
    )


def pairs(actual, fitted):
    return [(a.ravel(), b.ravel()) for a, b in zip(actual, fitted, strict=True)]


@torch.no_grad()
def history_check(net, x, b, truth):
    rows = []
    for j in (0, 1):
        other, changed = swapped(x, j)
        other_b = net.coefficients(prepare(*other[:3])).double().numpy()
        predicted = (other_b - b)[changed, 1:]
        actual = (coefficients(other) - truth)[changed, 1:]
        rows.append(
            dict(
                query=j,
                changed=int(changed.sum()),
                slope_rmse=[rmse(e) for e in (predicted - actual).T],
                sign_agreement=(actual * predicted > 0).mean(axis=0).tolist(),
            )
        )
    return rows


def recovery(net, x, prediction):
    family = net.family
    b, p, loss = prediction
    truth = coefficients(x)
    actual, fitted = terms(x, truth), terms(x, b)
    target = probabilities(actual[-1], *STRUCTURE[family])
    gaps = (loss - losses(x, target)).mean(1)
    plot = pairs(actual, fitted)
    errors = dict(zip(TERMS, [rmse(a - f) for a, f in plot], strict=True))
    swaps = history_check(net, x, b, truth)
    params = {}
    for name, a, f in zip(
        ("price", "lambda", "alpha"),
        (truth[0, 0], *STRUCTURE[family]),
        (b[0, 0], *structure(net)),
        strict=True,
    ):
        if a is not None:
            params[name] = dict(true=a, fit=f, error=abs(f - a))
    slopes = [rmse(e) for e in (b - truth).T[1:]]
    targets = dict(
        price=bool(params["price"]["error"] < 0.03),
        nests=all(v["error"] < 0.04 for k, v in params.items() if k != "price"),
        slopes=max(slopes) < 0.08,
        terms=max(errors.values()) < 0.10,
        swaps=all(min(r["sign_agreement"]) > 0.95 for r in swaps),
        loss=bool(gaps.mean() < 0.003),
    )
    result = dict(
        parameters=params,
        slope_rmse=slopes,
        utility_rmse=errors,
        probability_rmse=rmse(p - target),
        swaps=swaps,
        nll=loss.mean(),
        excess_nll=gaps.mean(),
        paired_se=gaps.std(ddof=1) / np.sqrt(len(gaps)),
        passed=targets,
    )
    return result, {"logit_utility": plot}


def responses(x, b, nests):
    """Raise each price separately. Reorder outcomes relative to the changed product."""
    v = terms(x, b)[-1]
    p = probabilities(v, *nests)
    changes = []
    for j in range(4):
        raised = v.copy()
        raised[..., j] += 0.5 * b[:, None, 0]
        delta = probabilities(raised, *nests) - p
        np.testing.assert_allclose(delta.sum(-1), 0, atol=1e-12)
        # In A1, A2, B1, B2 order, changing the last bit changes only the style.
        changes.append(delta[..., [j, j ^ 1, j ^ 2, j ^ 3]])
    return np.stack(changes, axis=2)


def substitution(x, predictions):
    b = coefficients(x)
    law = STRUCTURE["cross"]
    target = responses(x, b, law)
    assert (target[..., 0] < 0).all() and (target[..., 1:] > 0).all()
    truth = probabilities(terms(x, b)[-1], *law)
    results, rows = {}, {}
    for family, (net, (fitted, _, loss)) in predictions.items():
        predicted = responses(x, fitted, structure(net))
        plot = pairs(np.moveaxis(target, -1, 0), np.moveaxis(predicted, -1, 0))
        rows[family] = {"substitution": plot}
        results[family] = dict(
            nll=loss.mean(),
            changes={
                key: dict(true=a.mean(), fit=f.mean(), rmse=rmse(f - a))
                for key, (a, f) in zip(DESTINATIONS, plot, strict=True)
            },
        )
    results["truth"] = dict(nll=losses(x, truth).mean())
    return results, rows
