"""Encode two queries against the same pre-panel history."""

import math
from typing import NamedTuple

import numpy as np
import torch
from torch import nn


class History(NamedTuple):
    keys: torch.Tensor
    values: torch.Tensor
    queries: torch.Tensor
    ranks: torch.Tensor

    def take(self, i):
        return History(*(v[i] for v in self))


def prepare(keys, values, queries):
    """Rank events by recency within category, using pre-panel events only."""
    if keys.ndim != 2 or keys.shape[1] != 128 or keys.shape != values.shape:
        raise ValueError("Expected 128 events")
    if queries.shape != (len(keys), 2) or any(
        x.dtype != np.int64 or x.min() < 0 or x.max() >= bound
        for x, bound in [(keys, 24), (queries, 24), (values, 2)]
    ):
        raise ValueError("Invalid category, query or binary value")
    counts = np.zeros((len(keys), 24), dtype=np.int64)
    ranks = np.empty_like(keys)
    rows = np.arange(len(keys))
    for t in reversed(range(keys.shape[1])):
        ranks[:, t] = counts[rows, keys[:, t]]
        counts[rows, keys[:, t]] += 1
    return History(*(torch.from_numpy(x) for x in (keys, values, queries, ranks)))


class Encoder(nn.Module):
    """Two query attention heads with rank bias and a residual feed-forward layer."""

    def __init__(self):
        super().__init__()
        self.q = nn.Parameter(torch.eye(24).repeat(2, 1, 1) * 5)
        self.k = nn.Parameter(self.q.detach().clone())
        self.rank = nn.Parameter(torch.zeros(2, 128))
        self.v = nn.Parameter(torch.tensor([[-1.0, 1.0], [-1.0, 1.0]]))
        self.ff = nn.Sequential(nn.Linear(2, 8), nn.GELU(), nn.Linear(8, 2))
        nn.init.zeros_(self.ff[-1].weight)
        nn.init.zeros_(self.ff[-1].bias)

    def attention(self, h):
        """Return the two distributions over events used in the forward pass."""
        # Evaluate the query-key dot products once for the small vocabulary.
        scores = (self.q @ self.k.transpose(-1, -2)) / math.sqrt(self.q.size(-1))
        heads = torch.arange(2, device=h.keys.device)
        logits = scores[heads, h.queries].gather(2, h.keys[:, None].expand(-1, 2, -1))
        logits = logits + self.rank[:, h.ranks].transpose(0, 1)
        return logits.softmax(-1)

    def forward(self, h):
        weights = self.attention(h)
        values = self.v[:, h.values].transpose(0, 1)
        a = (weights * values).sum(-1)
        return a + self.ff(a)
