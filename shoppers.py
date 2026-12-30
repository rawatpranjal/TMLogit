"""Compare two event orders on one menu using the fitted mixed logit models."""

import json

import numpy as np
from scipy.special import softmax

from evaluation import unpack
from simulation import swapped, targets
from tables import ROOT, format_example, format_shoppers

# Rows: A1, A2, B1, B2. Columns: centered price, attribute 1, attribute 2.
MENU = [[0, -1.25, -1.25], [0, -1.25, 1.25], [0, 1.25, -1.25], [0, 1.25, 1.25]]


def histories(x):
    """Pick by event order alone, before inspecting choices or predictions."""
    a, change_a = swapped(x, 0)
    b, change_b = swapped(x, 1)
    positions = targets(x.keys, x.queries)
    bits = np.take_along_axis(x.values, positions, axis=1)
    # The two existing swaps must give targets (0, 0) and (1, 1) in some order.
    eligible = change_a & change_b & (bits[:, 0] != bits[:, 1])
    i = int(np.flatnonzero(eligible)[0])
    pair = [("_a", a.values[i]), ("_b", b.values[i])]
    pair.sort(key=lambda item: item[1][positions[i, 0]])
    tags, values = zip(*pair, strict=True)
    v = np.stack(values)
    np.testing.assert_array_equal(v[:, positions[i]], [[0, 0], [1, 1]])
    np.testing.assert_array_equal(v[0, -32:], v[1, -32:])
    for key in np.unique(x.keys[i]):
        totals = v[:, x.keys[i] == key].sum(1)
        assert totals[0] == totals[1]
    changed = np.flatnonzero(v[0] != v[1])
    assert len(changed) == 4
    details = dict(
        holdout_row=i,
        queries=x.queries[i].tolist(),
        event_numbers=(changed + 1).tolist(),
        values=["".join(map(str, row)) for row in v],
    )
    return i, tags, details


def probabilities(fit, menu, order=81):
    """Average first-choice probabilities over tastes before observing any choices."""
    z, w = np.polynomial.hermite.hermgauss(order if np.any(fit["sd"]) else 1)
    z1, z2 = np.meshgrid(z * np.sqrt(2), z * np.sqrt(2))
    mass = np.outer(w, w) / np.pi
    p = np.zeros(len(menu))
    for weight, mean, sd, rho in zip(
        fit["weight"], fit["mean"], fit["sd"], fit["rho"], strict=True
    ):
        shock = np.stack([z1, rho * z1 + np.sqrt(1 - rho**2) * z2], axis=-1)
        tastes = mean + sd * shock
        utility = tastes @ menu[:, 1:].T + fit["price"] * menu[:, 0]
        p += weight * np.einsum("ij,ijk->k", mass, softmax(utility, axis=-1))
    np.testing.assert_allclose(p.sum(), 1, atol=1e-12, rtol=0)
    return p.tolist()


def example(x, predictions):
    """Reuse the two history swaps exported by estimation.predict for each fit."""
    i, tags, details = histories(x)
    models = {}
    for family, data in predictions.items():
        rows = []
        for tag in tags:
            d = unpack(data, tag)
            fit = {k: v[i].tolist() for k, v in d._asdict().items() if k != "price"}
            fit["price"] = d.price
            mean = np.array(fit["weight"]) @ fit["mean"]
            rows.append(
                dict(fit=fit, mean=mean.tolist(), p=probabilities(fit, np.array(MENU)))
            )
        models[family] = rows
    return dict(history=details, menu=MENU, models=models)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--a1-price",
        type=float,
        default=0,
        help="Centered price of A1 for both shoppers",
    )
    parser.add_argument(
        "--weights",
        action="store_true",
        help="Show the normal mixture's attention and component weights",
    )
    args = parser.parse_args()
    saved = json.loads((ROOT / "results/shoppers.json").read_text())
    menu = np.array(saved["menu"], dtype=float)
    if not np.isfinite(args.a1_price):
        parser.error("--a1-price must be finite")
    menu[0, 0] = args.a1_price
    for rows in saved["models"].values():
        for row in rows:
            p = probabilities(row["fit"], menu)
            if args.a1_price == saved["menu"][0][0]:
                np.testing.assert_allclose(p, row["p"], atol=1e-12, rtol=0)
            row["p"] = p
    if args.weights:
        report = json.loads((ROOT / "results/attention.json").read_text())
        for j, event in enumerate(report["target_events"]):
            mass = report["weights"][j][event - 1]
            hits = report["top_hits"][j]
            print(
                f"Head {j + 1} gives event {event} a weight of {mass:.1%}. "
                f"The target ranks first in {hits:,} of {report['people']:,} histories."
            )
        print()
        print(format_example(saved, report))
    else:
        print(format_shoppers(saved))
