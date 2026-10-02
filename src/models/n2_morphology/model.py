"""Replace the cycle encoder, inherit N1's exact C0 history and direct decoder."""
from src.models.n1_history_query import N1HistoryQueryModel
from .local_patch_encoder import AbsoluteCycleEncoder
from .dual_morphology_encoder import DualMorphologyEncoder


class N2MorphologyModel(N1HistoryQueryModel):
    def __init__(self, variant, **kwargs):
        super().__init__('N1-C0_DIRECT', **kwargs)
        self.variant = variant
        dropout = kwargs.get('dropout', 0.1)
        if variant == 'N2-C1_LEPE':
            self.cycle_encoder = AbsoluteCycleEncoder(dropout)
        elif variant in ('N2-C2R_DUALABS', 'N2-C2_ADME', 'N2-C3_AMF'):
            self.cycle_encoder = DualMorphologyEncoder(variant == 'N2-C2R_DUALABS', variant == 'N2-C3_AMF', dropout)
        else:
            raise ValueError(variant)


def build_model(variant, config):
    kwargs = {k: config[k] for k in ('d_model', 'history_layers', 'n_heads', 'hidden_dim', 'dropout', 'query_count', 'context_cycles', 'horizon')}
    return N1HistoryQueryModel('N1-C0_DIRECT', **kwargs) if variant == 'N2-C0_BASE' else N2MorphologyModel(variant, **kwargs)


def parameter_counts(model):
    prefixes = ('cycle_encoder', 'position', 'history_blocks', 'history_norm', 'direct_head')
    return {
        'total_instantiated_parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'active_forward_path_parameters': sum(p.numel() for n, p in model.named_parameters() if n.startswith(prefixes)),
    }
