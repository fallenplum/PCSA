from src.models.n1_history_query import N1HistoryQueryModel
from .dual_global_encoder import DualGlobalEncoder


class N2RGlobalConvModel(N1HistoryQueryModel):
    def __init__(self, variant, **kwargs):
        super().__init__("N1-C0_DIRECT", **kwargs)
        self.variant = variant
        if variant == "N2R-R1_GCONV_DUALABS":
            encoder = DualGlobalEncoder(adaptive=False)
            encoder.control_absolute = True
            encoder.deformation = False
            self.cycle_encoder = encoder
        elif variant == "N2R-R2_GCONV_AD":
            encoder = DualGlobalEncoder(adaptive=False)
            encoder.control_absolute = False
            encoder.deformation = True
            self.cycle_encoder = encoder
        elif variant == "N2R-R3_GCONV_AMF":
            encoder = DualGlobalEncoder(adaptive=True)
            encoder.control_absolute = False
            encoder.deformation = True
            self.cycle_encoder = encoder
        else:
            raise ValueError(variant)


def build_model(variant, config):
    kwargs = {key: config[key] for key in ("d_model", "history_layers", "n_heads", "hidden_dim", "dropout", "query_count", "context_cycles", "horizon")}
    if variant == "N2R-R0_BASE":
        return N1HistoryQueryModel("N1-C0_DIRECT", **kwargs)
    return N2RGlobalConvModel(variant, **kwargs)


def parameter_counts(model):
    prefixes = ("cycle_encoder", "position", "history_blocks", "history_norm", "direct_head")
    return {"total_instantiated_parameters": sum(p.numel() for p in model.parameters()), "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad), "active_forward_path_parameters": sum(p.numel() for n, p in model.named_parameters() if n.startswith(prefixes))}
