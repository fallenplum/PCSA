from __future__ import annotations

import torch

from src.models.bmf_encoder_pretraining.model import ENCODER_PREFIXES
from src.models.hyper_degradation_batterymformer.model import Model as HyperModel


class Model(HyperModel):
    """Hyper-BMF with source-pretrained native input encoder weights."""

    def __init__(self, configs) -> None:
        super().__init__(configs)
        self.encoder_pretrain_finetune = bool(configs.encoder_pretrain_finetune)
        if self.freeze_backbone and self.encoder_pretrain_finetune:
            for name, parameter in self.named_parameters():
                if name.startswith(ENCODER_PREFIXES):
                    parameter.requires_grad = True

    def load_pretrained_encoder(self, checkpoint_path: str, strength: float) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint["encoder_state_dict"]
        current = self.state_dict()
        missing = [key for key in state if key not in current]
        if missing:
            raise RuntimeError(f"Unknown pretrained encoder tensors: {missing[:5]}")
        blended = {
            key: current[key] + float(strength) * (value - current[key])
            for key, value in state.items()
        }
        self.load_state_dict(blended, strict=False)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_backbone and self.encoder_pretrain_finetune:
            self.intra_embed.train(True)
            self.intra_MLP.train(True)
            self.soc_patch_encoder.train(True)
            self.feature_embed.train(True)
            self.source_norm.train(True)
        return self
