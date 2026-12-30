"""Correlated normal tastes. Run this file for the normal recovery study."""

import torch
from torch import nn
from torch.nn import functional as F

from likelihood import PanelLogit


class Normal(PanelLogit):
    family = "normal"

    def __init__(self):
        super().__init__(outputs=4)
        # One loading for all people. The shared likelihood maps it to a correlation.
        self.loading = nn.Parameter(torch.zeros(()))

    def distribution(self, history):
        out = self.head(self.encoder(history))
        mean = out[:, None, :2]
        sd = F.softplus(out[:, None, 2:])
        log_weight = out.new_zeros(len(out), 1)
        return log_weight, mean, sd, self.loading


if __name__ == "__main__":
    from replicate import recover

    recover(Normal)
