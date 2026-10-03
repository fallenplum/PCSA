from __future__ import annotations

from src.models.n1_history_query import N1HistoryQueryModel

from .baseline_preserving_encoder import BaselinePreservingCycleEncoder


class N2SModel(N1HistoryQueryModel):
    def __init__(self, variant: str, **kwargs) -> None:
        super().__init__("N1-C0_DIRECT", **kwargs)
        original = self.cycle_encoder
        encoder = BaselinePreservingCycleEncoder(variant)
        # Build the identical base graph, then replace only the cycle encoder.
        encoder.curve.load_state_dict(original.curve.state_dict())
        encoder.projection.load_state_dict(original.projection.state_dict())
        self.cycle_encoder = encoder
        self.variant = variant


def build_model(variant: str, config: dict):
    kwargs = {key: config[key] for key in ("d_model", "history_layers", "n_heads", "hidden_dim", "dropout", "query_count", "context_cycles", "horizon")}
    if variant == "N2S-S0_BASE":
        return N1HistoryQueryModel("N1-C0_DIRECT", **kwargs)
    return N2SModel(variant, **kwargs)


def parameter_counts(model) -> dict:
    active_prefixes = ("cycle_encoder", "position", "history_blocks", "history_norm", "direct_head")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    active = sum(p.numel() for n, p in model.named_parameters() if n.startswith(active_prefixes))
    return {"total_instantiated_parameters": total, "trainable_parameters": trainable, "active_forward_path_parameters": active}
