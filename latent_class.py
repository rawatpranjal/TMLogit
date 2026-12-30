"""Two point masses. Run this file for the latent class recovery study."""

import torch
from torch import nn

from likelihood import PanelLogit, log_weights


class LatentClass(PanelLogit):
    family = "class"

    def __init__(self):
        super().__init__(outputs=1)
        # Different initial centers break symmetry. Both centers are learned.
        self.locations = nn.Parameter(torch.tensor([[-0.60, -0.30], [0.60, 0.30]]))

    def distribution(self, history):
        log_odds = self.head(self.encoder(history))
        centers = self.locations.expand(len(log_odds), -1, -1)
        return (
            log_weights(log_odds),
            centers,
            torch.zeros_like(centers),
            centers.new_zeros(()),
        )


if __name__ == "__main__":
    from replicate import recover

    recover(LatentClass)
