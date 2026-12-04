"""Recompute attention activations to fit full scenes; no actor truncation."""
import types
import torch
from torch.utils.checkpoint import checkpoint
from layers.attention_layer import AttentionLayer
from modules.donut_layer import DonutLayer


def _forward(self, *args, **kwargs):
    if self.training and torch.is_grad_enabled():
        return checkpoint(self._uncheckpointed_forward, *args, use_reentrant=False,
                          preserve_rng_state=True, **kwargs)
    return self._uncheckpointed_forward(*args, **kwargs)


def enable_attention_checkpointing(model):
    count = 0
    for module in model.modules():
        if isinstance(module, (AttentionLayer, DonutLayer)) and not hasattr(module, '_uncheckpointed_forward'):
            module._uncheckpointed_forward = module.forward
            module.forward = types.MethodType(_forward, module)
            count += 1
    return count
