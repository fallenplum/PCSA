"""The single N40 revision: a fixed-temperature routing response.

Both static and dynamic gates use T=.1. Every initialized parameter is copied
exactly from its original N40 counterpart; no expert training or extra labels.
"""
import torch
from .model import DualRefinementDecoder
from src.models.n39_joint_decoder.model import coordinate_features


class TemperedDualRefinementDecoder(DualRefinementDecoder):
    def gates(self, pooled, positions):
        if self.dynamic:
            context = torch.tanh(self.router.history(pooled)[:,None,:]
                + self.router.time(coordinate_features(positions))[None,:,:])
            return (self.router.logits(context) / .1).softmax(-1)
        return (self.static_logits / .1).softmax(-1)[None,None,:].expand(
            pooled.shape[0],positions.numel(),2)
