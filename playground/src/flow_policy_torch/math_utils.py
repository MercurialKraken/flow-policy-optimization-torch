"""PyTorch port of math_utils.py — running statistics and distributions."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass
class RunningStats:
    """Running statistics using Welford's online algorithm."""

    count: float
    mean: Tensor   # (*shape,)
    var_sum: Tensor  # (*shape,)
    std: Tensor    # (*shape,)

    @staticmethod
    def init(shape: tuple[int, ...], device: torch.device | str = "cpu") -> RunningStats:
        device = torch.device(device)
        return RunningStats(
            count=0.0,
            mean=torch.zeros(shape, device=device),
            var_sum=torch.zeros(shape, device=device),
            std=torch.ones(shape, device=device),
        )

    def update(self, x: Tensor) -> RunningStats:
        """Update running stats with a new batch of observations.

        Args:
            x: (*batch_dims, *shape)
        """
        batch_ndims = x.ndim - self.mean.ndim
        assert x.shape[batch_ndims:] == self.mean.shape, (
            f"Shape mismatch: x={x.shape}, mean={self.mean.shape}"
        )
        batch_dims = list(range(batch_ndims))
        batch_size = float(np.prod(x.shape[:batch_ndims]))

        new_count = self.count + batch_size
        diff_to_old_mean = x - self.mean
        new_mean = self.mean + diff_to_old_mean.sum(dim=batch_dims) / new_count
        new_var_sum = self.var_sum + (diff_to_old_mean * (x - new_mean)).sum(dim=batch_dims)
        var_clipped = (new_var_sum / new_count).clamp(1e-12, 1e12)
        return RunningStats(
            count=new_count,
            mean=new_mean,
            var_sum=new_var_sum,
            std=var_clipped.sqrt(),
        )

    def to(self, device: torch.device | str) -> RunningStats:
        device = torch.device(device)
        return RunningStats(
            count=self.count,
            mean=self.mean.to(device),
            var_sum=self.var_sum.to(device),
            std=self.std.to(device),
        )


@dataclass
class NormalDistribution:
    """Elementwise normal distribution."""

    loc: Tensor
    scale: Tensor

    def sample(self) -> Tensor:
        return torch.randn_like(self.loc) * self.scale + self.loc

    def log_prob(self, x: Tensor) -> Tensor:
        log_unnorm = -0.5 * ((x - self.loc) / self.scale) ** 2
        log_norm = 0.5 * math.log(2.0 * math.pi) + self.scale.log()
        return log_unnorm - log_norm

    def entropy(self) -> Tensor:
        log_norm = 0.5 * math.log(2.0 * math.pi) + self.scale.log()
        return (0.5 + log_norm) * torch.ones_like(self.loc)


def tanh_log_det_jacobian(x: Tensor) -> Tensor:
    return 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))