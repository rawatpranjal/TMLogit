"""Two normal components. Run this file for the mixture recovery study."""

import torch
from torch.nn import functional as F

from likelihood import PanelLogit, log_weights


class Mixture(PanelLogit):
    family = "mixture"

    def __init__(self):
        super().__init__(outputs=9)
        # Initial centers break symmetry. The intercepts are free after this.
        with torch.no_grad():
            self.head.bias[1:5].copy_(torch.tensor([-0.60, -0.30, 0.60, 0.30]))

    def distribution(self, history):
        out = self.head(self.encoder(history))
        log_weight = log_weights(out[:, :1])
        mean = out[:, 1:5].reshape(-1, 2, 2)
        sd = F.softplus(out[:, 5:].reshape(-1, 2, 2))
        # Zero within-component correlation. Mixing can still correlate slopes.
        return log_weight, mean, sd, out.new_zeros(())


if __name__ == "__main__":
    from replicate import recover

    recover(Mixture)
