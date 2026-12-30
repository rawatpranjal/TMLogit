"""Multinomial logit with one pair of tastes predicted from history."""

import torch
from torch import nn

from transformer import Encoder


class Logit(nn.Module):
    family = "logit"

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Linear(2, 2)
        self.price = nn.Parameter(torch.zeros(()))

    def coefficients(self, history):
        beta = self.head(self.encoder(history))
        return torch.cat([self.price.expand(len(beta), 1), beta], dim=1)

    def log_probs(self, utility):
        return utility.log_softmax(-1)

    def forward(self, history, menus, choices):
        slopes = self.coefficients(history)
        utility = (menus * slopes[:, None, None, :]).sum(-1)
        chosen = self.log_probs(utility).gather(-1, choices[..., None])
        return chosen.squeeze(-1).sum(1)


if __name__ == "__main__":
    from replicate import recover

    recover(Logit)
