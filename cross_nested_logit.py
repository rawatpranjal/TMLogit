"""Cross-nested logit. Every product has one brand and one style."""

import torch
from torch import nn
from torch.nn import functional as F

from nested_logit import NestedLogit


class CrossNestedLogit(NestedLogit):
    family = "cross"

    def __init__(self):
        super().__init__()
        self.brand_logit = nn.Parameter(torch.zeros(()))
        self.register_buffer("style", torch.tensor([2, 3, 0, 1]))

    def log_probs(self, utility):
        # The allocation is constant within each nest, so it factors out.
        # Add both contributions before normalizing over the four options.
        brand = self.log_numerator(utility, self.brand) + F.logsigmoid(self.brand_logit)
        style = self.log_numerator(utility, self.style) + F.logsigmoid(
            -self.brand_logit
        )
        return torch.logaddexp(brand, style).log_softmax(-1)


if __name__ == "__main__":
    from replicate import recover

    recover(CrossNestedLogit)
