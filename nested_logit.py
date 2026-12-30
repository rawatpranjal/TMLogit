"""Nested logit. Products are ordered A1, A2, B1, B2."""

import torch
from torch import nn

from logit import Logit


class NestedLogit(Logit):
    family = "nested"

    def __init__(self):
        super().__init__()
        self.raw_lambda = nn.Parameter(torch.zeros(()))
        self.register_buffer("brand", torch.tensor([1, 0, 3, 2]))

    @property
    def dissimilarity(self):
        return self.raw_lambda.sigmoid().clamp_min(torch.finfo(self.price.dtype).eps)

    def log_numerator(self, utility, partner):
        # Each nest contains the option itself and one other product.
        lam = self.dissimilarity
        scaled = utility / lam
        log_sum = torch.logaddexp(scaled, scaled.index_select(-1, partner))
        return scaled + (lam - 1) * log_sum

    def log_probs(self, utility):
        return self.log_numerator(utility, self.brand).log_softmax(-1)


if __name__ == "__main__":
    from replicate import recover

    recover(NestedLogit)
