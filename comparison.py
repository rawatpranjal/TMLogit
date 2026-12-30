"""Compare fits and two known distributions on identical held-out panels."""

import numpy as np

from evaluation import integrate, moments, rmse, summary, unpack
from simulation import CENTER, WIDTH, Distribution, population, swapped, targets

ORDERS = (13, 25, 41)


def matched(d):
    """Single Gaussian with exactly the true first two moments. No fit."""
    m = moments(d)
    return Distribution(
        np.ones((len(m), 1)),
        m[:, None, :2],
        np.sqrt(m[:, None, 2:4]),
        m[:, 5:6],
        d.price,
    )


def effects(x, bits, d, data):
    result = {}
    for col, suffix in enumerate(["_a", "_b"]):
        alt, changed = swapped(x, col)
        other = np.take_along_axis(alt.values, targets(alt.keys, alt.queries), 1)
        np.testing.assert_array_equal(other[:, 1 - col], bits[:, 1 - col])
        np.testing.assert_array_equal(other[:, col] != bits[:, col], changed)
        np.testing.assert_array_equal(alt.values[:, -32:], x.values[:, -32:])
        true = (moments(population(other)) - moments(population(bits)))[changed, :2]
        est = (moments(unpack(data, suffix)) - moments(d))[changed, :2]
        result[suffix[1:]] = dict(
            n=int(changed.sum()),
            direction=float(np.mean((est * true > 0).all(1))),
            true_change=np.abs(true).mean(0).tolist(),
            signed_change=(np.sign(true) * est).mean(0).tolist(),
            rmse=rmse(est - true),
        )
    return result


def utility(x, d, truth, beta):
    def term(mean, price):
        return (
            x.menus
            * np.column_stack([np.full(len(mean), price), mean])[:, None, None, :]
        )

    u = term(moments(d)[:, :2], d.price)
    result = {}
    for label, target in [
        ("conditional", term(moments(truth)[:, :2], truth.price)),
        ("realized", term(beta, truth.price)),
    ]:
        error = u - target
        result[label] = [rmse(error[..., j]) for j in range(3)] + [rmse(error.sum(-1))]
    return result


def sorted_components(d):
    """Resolve labels by the first coordinate separately for each person."""
    i = np.arange(len(d.weight))
    lo, hi = d.mean[:, :, 0].argsort(1).T
    return np.column_stack(
        [d.weight[i, hi], d.mean[i, lo], d.mean[i, hi], d.sd[i, lo], d.sd[i, hi]]
    )


def audit(d, x, family, truth, coarse, fine):
    """Compare the fitted model with a finer grid at the same parameters."""
    ref = integrate(d, x, 81)
    report = dict(
        nll=summary(ref)["nll"],
        chosen_p4_prior=np.exp(ref[:, 2]).mean(),
        chosen_p4_post=np.exp(ref[:, 3]).mean(),
    )
    for order, arr in [(13, coarse), (41, fine)]:
        err = np.abs(arr[:, 0] - ref[:, 0])
        report[str(order)] = dict(
            mean_panel_error=err.mean(),
            worst_panel_error=err.max(),
            delta_nll=abs(summary(arr)["nll"] - summary(ref)["nll"]),
            max_price_change_error=np.abs(arr[:, 4:] - ref[:, 4:]).max(),
        )
    if family in ("class", "mixture"):
        parts = sorted_components(d)
        report["component_rmse"] = [
            rmse(z) for z in (parts - sorted_components(truth)).T
        ]
        report["min_center_gap"] = float(np.min(parts[:, 3] - parts[:, 1]))
    return report


def compare(x, bits, beta, predictions):
    np.testing.assert_array_equal(
        np.take_along_axis(x.values, targets(x.keys, x.queries), 1), bits
    )
    truth = population(bits)
    exact = moments(truth)
    np.testing.assert_allclose(
        exact[:, 5], CENTER.prod() / np.hypot(CENTER, WIDTH).prod()
    )
    results, scores, rows = {}, {}, []
    audits = {}
    for family in ("truth", "matched", *predictions):
        data = predictions.get(family)
        if data is not None:
            d = unpack(data)
        else:
            d = truth if family == "truth" else matched(truth)
        m = moments(d)
        runs = {n: integrate(d, x, n) for n in ORDERS}
        coarse, mid, fine = runs.values()
        scores[family] = fine
        grid_check = dict(
            nll_by_order=[summary(s)["nll"] for s in runs.values()],
            final_nll_delta=abs(summary(mid)["nll"] - summary(fine)["nll"]),
            price_max_delta=float(np.abs(mid[:, 4:] - fine[:, 4:]).max()),
        )
        if data is not None:
            grid_check["max_log_error"] = float(
                np.max(np.abs(data["ll"] - coarse[:, 0]))
            )
            np.testing.assert_allclose(data["ll"], coarse[:, 0], atol=3e-5, rtol=0)
        out = dict(
            **summary(fine),
            grid=grid_check,
            price=d.price,
            moment_rmse=np.sqrt(np.mean((m - exact) ** 2, axis=0)).tolist(),
            utility=utility(x, d, truth, beta),
            switching_rmse=rmse(fine[:, 4:] - scores["truth"][:, 4:]),
        )
        if data is not None:
            out["swaps"] = effects(x, bits, d, data)
        results[family] = out
        audits[family] = audit(d, x, family, truth, coarse, fine)
        print(family, summary(fine), grid_check, flush=True)
        for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            cell = (bits == [a, b]).all(1)
            rows.append([family, a, b, int(cell.sum()), *m[cell].mean(0), d.price])
    results["paired"] = {}
    for base in ("truth", "matched", "normal", "class"):
        gap = (scores[base][:, 0] - scores["mixture"][:, 0]) / 8
        results["paired"][base] = dict(
            mixture_minus_base=gap.mean(), se=gap.std(ddof=1) / np.sqrt(len(gap))
        )
    return results, audits, rows
