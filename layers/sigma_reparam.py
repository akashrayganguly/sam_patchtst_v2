"""
sigma_reparam.py
================
σReparam linear layer (Zhai et al., ICML 2023 — "Stabilizing Transformer Training
by Preventing Attention Entropy Collapse"). This is the stabilizer SAMformer
applies to its Q and K projections, and it is what prevents rank/entropy
collapse of the attention matrix under SAM optimization.

Mathematically, σReparam reparametrizes a weight matrix W as

        W_eff = γ * (W / σ_max(W))

where σ_max(W) is the largest singular value (estimated by power iteration) and
γ is a single learnable scalar initialised to 1.

Implementation notes
--------------------
* We use ``torch.nn.utils.parametrizations.spectral_norm`` (the modern, non-
  deprecated API) to get W / σ_max(W). One power-iteration step per forward
  pass is sufficient and matches the original paper.
* Power iteration runs in training mode only; in eval mode the cached vector
  is reused. SAM's first and second forward passes both happen in training
  mode, so the buffer is updated twice per optimizer step — this is harmless
  and matches the apple/ml-sigma-reparam reference behavior.
* γ is broadcast over the output dimension; a single scalar is sufficient
  per the paper. We expose ``per_output_gamma`` as a knob for future
  experiments but leave it off by default.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm


class SigmaReparamLinear(nn.Module):
    """A drop-in replacement for nn.Linear with σReparam applied to the weight.

    Args:
        in_features: input dim
        out_features: output dim
        bias: include bias term
        n_power_iterations: power iterations per forward (1 is standard)
        per_output_gamma: if True, γ has shape ``[out_features]`` instead of
            scalar. Default False (paper).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        n_power_iterations: int = 1,
        per_output_gamma: bool = False,
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        spectral_norm(self.linear, name="weight", n_power_iterations=n_power_iterations)

        if per_output_gamma:
            self.gamma = nn.Parameter(torch.ones(out_features))
        else:
            self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # self.linear.weight is W / sigma_max(W) thanks to the parametrization
        out = self.linear(x)
        return self.gamma * out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.linear.in_features}, "
            f"out_features={self.linear.out_features}, "
            f"sigma_reparam=True"
        )
