"""Stable, mathematically equivalent von Mises NLL for backbone fine tuning.

The upstream piecewise Bessel polynomial evaluates both branches of where;
the unused large-x branch overflows at small concentration during backward.
Use log(I0(x)) = log(i0e(x)) + abs(x), without modifying model predictions.
"""
import math
import torch
from torch import nn


class StableVonMisesNLLLoss(nn.Module):
    def __init__(self, eps=1e-6, reduction='none'):
        super().__init__()
        self.eps, self.reduction = eps, reduction

    def forward(self, pred, target):
        loc, conc = pred.chunk(2, dim=-1)
        conc = conc.clamp_min(self.eps)
        nll = -conc * torch.cos(target - loc) + math.log(2 * math.pi)
        nll = nll + torch.special.i0e(conc).log() + conc.abs()
        if self.reduction == 'none':
            return nll
        if self.reduction == 'mean':
            return nll.mean()
        if self.reduction == 'sum':
            return nll.sum()
        raise ValueError(self.reduction)
