"""Independent NumPy populations. Only Observed is passed to the estimator."""

from typing import NamedTuple

import numpy as np
from scipy.special import expit, softmax

SEED, TRAIN, HOLDOUT = 8241, 32768, 2048
COMMON_SEED, COMMON_TRAIN = 7319, 8192
PRICE, RHO = -1.10, 0.45


class Observed(NamedTuple):
    keys: np.ndarray
    values: np.ndarray
    queries: np.ndarray
    menus: np.ndarray
    choices: np.ndarray


class Distribution(NamedTuple):
    weight: np.ndarray  # person, component
    mean: np.ndarray  # person, component, slope
    sd: np.ndarray
    rho: np.ndarray  # person, component
    price: float


def history(rng, n):
    keys = np.empty((n, 128), dtype=np.int64)
    # Six appearances for each of 16 categories. No target in the last 32 events.
    keys[:, :96] = rng.permuted(np.tile(np.arange(16), (n, 6)), axis=1)
    keys[:, 96:] = rng.integers(16, 24, (n, 32))
    values = rng.integers(2, size=keys.shape)
    queries = np.stack([rng.integers(8, size=n), rng.integers(8, 16, size=n)], 1)
    return keys, values, queries


def targets(keys, queries, swap=False):
    rows, _, cols = np.nonzero(keys[:, None] == queries[:, :, None])
    positions = cols.reshape(len(keys), 2, 6)
    if len(rows) != 12 * len(keys):
        raise ValueError("Expected six events per query")
    return positions[:, [0, 1], [-5, -5] if swap else [-2, -3]]


def swapped(x, column):
    """Exchange two values for one query. Use only pairs that differ."""
    i = np.arange(len(x.keys))
    j, k = (targets(x.keys, x.queries, alt)[:, column] for alt in (False, True))
    v = x.values.copy()
    v[i, j], v[i, k] = v[i, k], v[i, j]
    changed = x.values[i, j] != v[i, j]
    return x._replace(values=v), changed


# Recovery: one exactly representable distribution for each model.
LOCATIONS = np.array([[-1.25, -0.80], [1.25, 0.80]])
# Each row is (intercept, read A, read B). The first binary class is the reference.
ODDS = (0.10, 1.05, -0.75)
HEAD = {
    "normal": np.array(
        [
            (0.15, 0.70, -0.20),
            (-0.10, 0.25, 0.65),
            (-0.10, 0.30, 0.15),
            (-0.30, -0.15, 0.35),
        ]
    ),
    "class": np.array([ODDS]),
    "mixture": np.array(
        [
            ODDS,
            (-1.25, 0.25, 0.18),
            (-0.80, -0.16, 0.32),
            (1.25, 0.18, 0.24),
            (0.80, -0.22, 0.26),
            (-0.34, 0.18, -0.17),
            (-0.18, -0.20, 0.16),
            (-0.22, -0.19, -0.15),
            (-0.32, 0.15, 0.21),
        ]
    ),
}


def reads(x):
    """Count backwards per key independently of the learner's rank routine."""
    key = x.keys
    out = []
    for start in range(0, len(key), 1024):
        s = slice(start, start + 1024)
        k = key[s, ::-1]
        counts = np.zeros_like(k)
        for label in range(24):
            mask = k == label
            counts += mask * mask.cumsum(1)
        scores = 10.0 * (key[s, None] == x.queries[s, :, None])
        scores += 6.0 * (counts[:, None, ::-1] == np.array([2, 3])[:, None])
        out.append((softmax(scores, axis=-1) * (2 * x.values[s, None] - 1)).sum(-1))
    return np.concatenate(out)


def truth(family, x):
    raw = np.column_stack([np.ones(len(x.keys)), reads(x)]) @ HEAD[family].T
    n = len(raw)
    if family == "normal":
        return Distribution(
            np.ones((n, 1)),
            raw[:, None, :2],
            np.logaddexp(0, raw[:, None, 2:]),
            np.full((n, 1), RHO),
            PRICE,
        )
    p = expit(raw[:, 0])
    w = np.column_stack([1 - p, p])
    if family == "class":
        mu = np.broadcast_to(LOCATIONS, (n, 2, 2))
        sd = np.zeros_like(mu)
    else:
        mu = raw[:, 1:5].reshape(n, 2, 2)
        sd = np.logaddexp(0, raw[:, 5:].reshape(n, 2, 2))
    return Distribution(w, mu, sd, np.zeros_like(w), PRICE)


def generate(family, split):
    n = {"train": TRAIN, "holdout": HOLDOUT}[split]
    rng = np.random.default_rng(
        [SEED, list(HEAD).index(family), int(split == "holdout")]
    )
    keys, values, queries = history(rng, n)
    menus = rng.uniform(-1.5, 1.5, (n, 8, 4, 3)).astype(np.float32)
    x = Observed(keys, values, queries, menus, np.empty((n, 8), dtype=np.int64))
    d = truth(family, x)
    k = (rng.random(n) >= d.weight[:, 0]).astype(int)
    row = np.arange(n)
    z = rng.standard_normal((n, 2))
    factor = (
        np.linalg.cholesky([[1.0, RHO], [RHO, 1.0]])
        if family == "normal"
        else np.eye(2)
    )
    beta = d.mean[row, k] + d.sd[row, k] * (z @ factor.T)
    u = menus[..., 0].astype(float) * PRICE + np.einsum(
        "ntjd,nd->ntj", menus[..., 1:], beta
    )
    eps = rng.gumbel(size=u.shape)
    return x._replace(choices=(u + eps).argmax(2)), dict(k=k, z=z, beta=beta, eps=eps)


# Comparison: the same two-normal mixture for all three estimators.
CENTER = np.array([1.25, 0.80])
WIDTH = np.array([0.57, 0.68])


def population(bits):
    a, b = (2 * bits - 1).T
    p = 0.5 + 0.20 * a + 0.10 * b
    w = np.stack([1 - p, p], axis=1)
    mu = np.broadcast_to(np.stack([-CENTER, CENTER]), (len(p), 2, 2))
    scale = 2 * np.sqrt(p * (1 - p))
    sd = np.broadcast_to(scale[:, None, None] * WIDTH, mu.shape)
    return Distribution(w, mu, sd, np.zeros_like(w), PRICE)


def common_sample(split):
    """The comparison draws tastes before menus to preserve its original streams."""
    rng = np.random.default_rng([COMMON_SEED, {"train": 0, "holdout": 1}[split]])
    n = COMMON_TRAIN if split == "train" else HOLDOUT
    keys, values, queries = history(rng, n)
    bits = np.take_along_axis(values, targets(keys, queries), axis=1)
    dist = population(bits)
    k = (rng.random(n) < dist.weight[:, 1]).astype(int)
    i = np.arange(n)
    beta = dist.mean[i, k] + dist.sd[i, k] * rng.standard_normal((n, 2))
    menus = rng.uniform(-1.5, 1.5, (n, 8, 4, 3)).astype(np.float32)
    u = menus[..., 0].astype(float) * PRICE + np.einsum(
        "ntjd,nd->ntj", menus[..., 1:], beta
    )
    choices = (u + rng.gumbel(size=u.shape)).argmax(-1)
    return Observed(keys, values, queries, menus, choices), bits, beta
