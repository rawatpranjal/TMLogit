"""Inspect the fitted comparison model, then remove only the recency bias."""

from copy import deepcopy

import numpy as np
import torch

from estimation import COMPARISON, predict
from shoppers import example
from simulation import targets
from transformer import prepare


@torch.no_grad()
def inspect_attention(net, x, predictions, shoppers):
    """The simulator supplies the two target positions only after fitting."""
    h = prepare(*x[:3])
    weights = net.encoder.attention(h).numpy()
    np.testing.assert_allclose(weights.sum(-1), 1, atol=5e-7, rtol=0)
    i = shoppers["history"]["holdout_row"]
    target = targets(x.keys, x.queries)
    mass = np.take_along_axis(weights, target[:, :, None], axis=2)[:, :, 0]
    second = np.partition(weights, -2, axis=-1)[:, :, -2]
    hits = (mass > second).sum(0)

    # Values do not enter the attention scores. Both shoppers use the same weights.
    for values in shoppers["history"]["values"]:
        v = np.array([list(map(int, values))], dtype=np.int64)
        other = prepare(x.keys[i : i + 1], v, x.queries[i : i + 1])
        torch.testing.assert_close(
            net.encoder.attention(other)[0], torch.from_numpy(weights[i])
        )

    # Preserve the fitted model. Only the within-category rank term changes.
    control = deepcopy(net)
    control.encoder.rank.zero_()
    flat = predict(control, x)
    pair = example(x, {"mixture": flat})["models"]["mixture"]
    np.testing.assert_allclose(pair[0]["p"], pair[1]["p"], rtol=0, atol=1e-6)

    def loss(data):
        return float(-data["ll"].astype(float).mean() / x.choices.shape[1])

    return dict(
        people=len(x.keys),
        top_hits=hits.tolist(),
        mean_target_mass=mass.mean(axis=0, dtype=float).tolist(),
        queries=x.queries[i].tolist(),
        target_events=(target[i] + 1).tolist(),
        weights=weights[i].tolist(),
        quadrature_order=COMPARISON[-1],
        fitted_nll=loss(predictions),
        no_rank_nll=loss(flat),
        no_rank_predictions=[row["p"] for row in pair],
    )
