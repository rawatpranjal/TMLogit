"""Recovery diagnostics on new histories. Preserve every pass and failure."""

import numpy as np

from evaluation import integrate, moments, rmse, unpack
from simulation import HEAD, reads, swapped, targets, truth
from utility import parameters, statistics, utility


def swaps(family, x, data, d, f):
    bits = np.take_along_axis(x.values, targets(x.keys, x.queries), 1)
    for j, tag in enumerate(("_a", "_b")):
        alt, keep = swapped(x, j)
        np.testing.assert_array_equal(alt.values[:, 96:], x.values[:, 96:])
        for key in np.unique(x.queries[:, j]):
            np.testing.assert_array_equal(
                ((alt.values - x.values) * (x.keys == key)).sum(1), 0
            )
        sign = 1.0 - 2 * bits[keep, j]

        def difference(base, other):
            m = (moments(other) - moments(base))[keep] * sign[:, None]
            u = np.einsum("ntjd,nd->ntj", x.menus[keep, ..., 1:], m[:, :2])
            return dict(
                mean1=m[:, 0], mean2=m[:, 1], var1=m[:, 2], var2=m[:, 3], utility=u
            )

        true = difference(d, truth(family, alt))
        est = difference(f, unpack(data, tag))
        for field, a in true.items():
            b = est[field]
            yield dict(
                read=tag[-1],
                term=field,
                people=int(keep.sum()),
                **statistics(a, b),
                direction_match=np.mean(np.sign(a) == np.sign(b)),
            )


def projections(x, family, f):
    """Project fitted natural parameters onto the known synthetic reads."""
    design = np.column_stack([np.ones(len(x.keys)), reads(x)])
    fields = {}
    if family != "normal":
        fields["log_odds"] = np.log(f.weight[:, 1] / f.weight[:, 0])
    if family != "class":
        for key, v in parameters(f).items():
            if key.startswith("center"):
                fields[key] = v
        for key, v in parameters(f).items():
            if key.startswith("sd"):
                fields["raw_" + key] = np.log(np.expm1(v))
    y = np.stack(list(fields.values()), 1)
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    for key, a, b, e in zip(
        fields, HEAD[family], coef.T, (design @ coef - y).T, strict=True
    ):
        for term, t, q in zip(["intercept", "read_a", "read_b"], a, b):
            yield dict(
                output=key,
                term=term,
                true=t,
                estimate=q,
                error=q - t,
                nonlinear_rmse=rmse(e),
            )


def likelihood(x, data, d, f):
    losses = {}
    for order in (19, 41, 61):
        losses[order] = -integrate(f, x, order)[:, 0] / 8
    error = abs(losses[19] * 8 + data["ll"]).max()
    if not error <= 1e-5:
        raise ArithmeticError(error)
    oracle = -integrate(d, x, 61)[:, 0] / 8
    delta = losses[61] - oracle
    return dict(
        oracle=oracle.mean(),
        nll19=losses[19].mean(),
        nll41=losses[41].mean(),
        nll61=losses[61].mean(),
        excess=delta.mean(),
        paired_se=delta.std(ddof=1) / np.sqrt(len(delta)),
        torch_max=error,
        change=abs((losses[41] - losses[61]).mean()),
        max_panel_change=8 * abs(losses[41] - losses[61]).max(),
        mean_abs_panel_change=8 * abs(losses[41] - losses[61]).mean(),
    )


def threshold(key, family):
    if key == "corr":
        return 0.04 if family == "normal" else None
    for prefix, limit in dict(
        price=0.03, weight=0.04, center=0.07, sd=0.08, mean=0.08, var=0.15, cov=0.15
    ).items():
        if key.startswith(prefix):
            return limit
    raise KeyError(key)


def evaluate(family, x, draws, predictions, table):
    """Score a model only against its own generating population."""
    data = {**predictions, **draws}
    bits = np.take_along_axis(x.values, targets(x.keys, x.queries), 1)
    d = truth(family, x)

    def add(group, **row):
        table.setdefault(group, []).append(dict(family=family, **row))

    def check(target, error, limit):
        if limit is not None:
            add(
                "flags",
                target=target,
                error=error,
                limit=limit,
                passed=int(error <= limit),
            )

    for epoch, tag in [(21, "_early"), (28, "")]:
        f = unpack(data, tag)
        est = parameters(f)
        for key, a in parameters(d).items():
            b = est[key]
            metrics = statistics(a, b)
            add("parameters", epoch=epoch, term=key, **metrics)
            if tag:
                continue
            check(key, metrics["rmse"], threshold(key, family))
            for u, v in np.ndindex(2, 2):
                mask = (bits == [u, v]).all(1)
                add("cells", a=u, b=v, term=key, **statistics(a[mask], b[mask]))
        for row in utility(x, data, d, f):
            add("utility", epoch=epoch, **row)
            if not tag and row["target"] in ("expected", "fixed_draw"):
                check(row["target"] + "_" + row["term"], row["rmse"], 0.1)
    if family != "normal":
        sep = f.mean[:, 1, 0] - f.mean[:, 0, 0]
        add(
            "labels",
            first=int(data["order"][0]),
            second=int(data["order"][1]),
            min_separation=sep.min(),
            crossings=int((sep <= 0).sum()),
            minimum_weight=f.weight.min(),
        )
    for row in projections(x, family, f):
        add("projections", **row)
    for row in swaps(family, x, data, d, f):
        add("swaps", **row)
    ll = likelihood(x, data, d, f)
    add("likelihood", **ll)
    check("excess", ll["excess"], 0.003)
    check("grid_change", ll["change"], 0.00005)
    print(family, ll, flush=True)
