"""NumPy choice generator and reference probabilities for logit and its nested variants."""

import numpy as np
from scipy.special import logsumexp, softmax

from simulation import HEAD, HOLDOUT, PRICE, SEED, TRAIN, Observed, history, reads

# (dissimilarity, brand allocation). None means the parameter is absent.
STRUCTURE = {"logit": (None, None), "nested": (0.45, None), "cross": (0.45, 0.65)}
BRANDS = ((0, 1), (2, 3))
STYLES = ((0, 2), (1, 3))


def probabilities(utility, lam, alpha):
    """Sum P(nest) P(option | nest) using the full allocation formula."""
    if lam is None:
        return softmax(utility, axis=-1)
    if alpha is None:
        alpha = 1.0
    nests, log_mass, conditional = [], [], []
    for groups, weight in ((BRANDS, alpha), (STYLES, 1 - alpha)):
        if weight == 0:
            continue
        for pair in groups:
            u = (utility[..., pair] + np.log(weight)) / lam
            nests.append(pair)
            log_mass.append(lam * logsumexp(u, axis=-1))
            conditional.append(softmax(u, axis=-1))
    shares = softmax(np.stack(log_mass, axis=-1), axis=-1)
    p = np.zeros_like(utility, dtype=float)
    for m, (pair, within) in enumerate(zip(nests, conditional, strict=True)):
        p[..., pair] += shares[..., m, None] * within
    return p


def coefficients(x):
    """Use the existing mean function without the random taste draw."""
    beta = np.column_stack((np.ones(len(x.keys)), reads(x))) @ HEAD["normal"][:2].T
    return np.column_stack((np.full(len(beta), PRICE), beta))


def generate(family, split):
    """Match histories, menus and uniforms across models, with independent splits."""
    rng = np.random.default_rng([SEED, 3, {"train": 0, "holdout": 1}[split]])
    n = TRAIN if split == "train" else HOLDOUT
    events = history(rng, n)
    menus = rng.uniform(-1.5, 1.5, (n, 8, 4, 3)).astype(np.float32)
    x = Observed(*events, menus, np.empty((n, 8), dtype=np.int64))
    v = np.einsum("ntjk,nk->ntj", menus, coefficients(x))
    p = probabilities(v, *STRUCTURE[family])
    np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-12, rtol=0)
    u = rng.random((n, 8, 1))
    return x._replace(choices=(u > p.cumsum(-1)[..., :-1]).sum(-1))
