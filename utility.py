"""Compare price, attributes and shock terms on every option."""

import numpy as np

from evaluation import moments, rmse


def parameters(d):
    result = {"price": np.full(len(d.weight), d.price)}
    for c in range(d.weight.shape[1]):
        if d.weight.shape[1] > 1:
            result[f"weight{c}"] = d.weight[:, c]
        for j in range(2):
            result[f"center{c}_x{j + 1}"] = d.mean[:, c, j]
            if np.any(d.sd):
                result[f"sd{c}_x{j + 1}"] = d.sd[:, c, j]
    result.update(zip(("mean1", "mean2", "var1", "var2", "cov", "corr"), moments(d).T))
    return result


def statistics(a, b):
    delta = b - a
    return dict(
        n=a.size,
        true_mean=a.mean(),
        fit_mean=b.mean(),
        bias=delta.mean(),
        true_rms=rmse(a),
        fit_rms=rmse(b),
        rmse=rmse(delta),
        p95_abs=np.quantile(abs(delta), 0.95),
        max_abs=abs(delta).max(),
    )


def terms(x, d, k, z):
    """Compare draws using identical latent labels and standard normal shocks."""
    price, x1, x2 = x.menus.astype(float).transpose(3, 0, 1, 2)
    row = np.arange(len(k))
    u1, u2 = (d.mean[row, k].T)[:, :, None, None]
    s1, s2 = (d.sd[row, k].T)[:, :, None, None]
    r = d.rho[row, k, None, None]
    z1, z2 = z.T[:, :, None, None]
    m1, m2 = moments(d)[:, :2].T[:, :, None, None]
    expected = dict(price=price * d.price, x1=x1 * m1, x2=x2 * m2)
    draw = dict(
        price=price * d.price,
        x1_center=x1 * u1,
        x2_center=x2 * u2,
        x1_z1=x1 * s1 * z1,
        x2_z1=x2 * s2 * r * z1,
        x2_z2=x2 * s2 * np.sqrt(1 - r * r) * z2,
    )
    expected["total"] = sum(expected.values())
    draw["total"] = sum(draw.values())
    draw["x1"] = draw["x1_center"] + draw["x1_z1"]
    draw["x2"] = draw["x2_center"] + draw["x2_z1"] + draw["x2_z2"]
    np.testing.assert_allclose(
        draw["price"] + draw["x1"] + draw["x2"], draw["total"], atol=1e-12
    )
    return expected, draw


def utility(x, data, d, f):
    p, r = terms(x, d, data["k"], data["z"])
    q, s = terms(x, f, data["k"], data["z"])
    direct = x.menus[..., 0].astype(float) * d.price + np.einsum(
        "ntjd,nd->ntj", x.menus[..., 1:], data["beta"]
    )
    np.testing.assert_allclose(r["total"], direct, rtol=0, atol=1e-12)
    np.testing.assert_array_equal((direct + data["eps"]).argmax(2), x.choices)
    for kind, a, b in [
        ("expected", p, q),
        ("fixed_draw", r, s),
        ("hidden_draw", r, q),
        ("oracle_hidden", r, p),
    ]:
        for name in b:
            yield dict(target=kind, term=name, **statistics(a[name], b[name]))
    # Sequential identity. Move weights first at the true centers, then centers.
    if d.weight.shape[1] > 1:
        for j in range(2):
            w = ((f.weight - d.weight) * d.mean[:, :, j]).sum(1)
            m = (f.weight * (f.mean[:, :, j] - d.mean[:, :, j])).sum(1)
            key = f"x{j + 1}"
            change = x.menus[..., j + 1].astype(float)
            np.testing.assert_allclose(
                (w + m)[:, None, None] * change, q[key] - p[key], atol=1e-12
            )
            for label, v in [("weights", w), ("centers", m)]:
                yield dict(
                    target="error_from_" + label,
                    term=key,
                    **statistics(np.zeros_like(change), change * v[:, None, None]),
                )
