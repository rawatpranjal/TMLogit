"""Log likelihood of repeated choices with one persistent taste vector."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from transformer import Encoder


def log_weights(output):
    """The first head output is the log odds against component zero."""
    # Use the same column slice for both heads, including the one-column class
    # head. Its gradient layout affects the rounding of float32 reductions.
    log_odds = output[:, :1]
    return F.log_softmax(
        torch.cat([torch.zeros_like(log_odds), log_odds], dim=1), dim=1
    )


def grid(order, like):
    z, w = np.polynomial.hermite_e.hermegauss(order)
    points = np.stack(np.meshgrid(z, z, indexing="ij"), -1).reshape(-1, 2)
    mass = np.outer(w, w).ravel()
    return like.new_tensor(points), like.new_tensor(np.log(mass / mass.sum()))


class PanelLogit(nn.Module):
    """Subclasses specify the distribution of the two random slopes."""

    def __init__(self, outputs):
        super().__init__()
        self.encoder = Encoder()
        self.price = nn.Parameter(torch.zeros(()))
        self.head = nn.Linear(2, outputs)
        nn.init.zeros_(self.head.bias)

    def distribution(self, history):
        """Return log weights [N,K], means and SDs [N,K,2], and scalar loading."""
        raise NotImplementedError

    def forward(self, history, quadrature):
        logw, mu, sd, a = self.distribution(history)
        if self.family == "class":  # Exact sum over the two support points.
            beta = mu
        else:
            z, logmass = quadrature
            # Lower triangular factor with unit row norms. rho = a / sqrt(1+a^2).
            noise = torch.stack(
                [z[:, 0], (a * z[:, 0] + z[:, 1]) / torch.sqrt(1 + a * a)], 1
            )
            beta = (mu[:, :, None] + sd[:, :, None] * noise).flatten(1, 2)
            logw = (logw[:, :, None] + logmass).flatten(1, 2)
        return logw, torch.cat([self.price.expand(*beta.shape[:2], 1), beta], -1)


def differences(menus, choices):
    """Subtract chosen features so the chosen logit equals zero."""
    selected = menus.gather(
        2, choices[..., None, None].expand(-1, -1, 1, menus.size(-1))
    )
    return menus - selected


def panel_logprob(diff, logw, slopes):
    # Each column holds one persistent vector for all menus of one person.
    logits = torch.bmm(diff.flatten(1, 2), slopes.transpose(1, 2)).unflatten(
        1, diff.shape[1:3]
    )
    return (logw - logits.logsumexp(2).sum(1)).logsumexp(1)
