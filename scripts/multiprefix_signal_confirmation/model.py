"""Parameter-preserving prefix interfaces for the two registered structures.

Pooled time translation changes the old head's origin, not the label grid.
The observer retains the original T-MULTI-U constructor and computational
graph on finite supported inputs. Neither interface adds a learned parameter.
"""
from __future__ import annotations

import torch

from scripts.signal_only_4lodo_epo.model import SignalOnlyMamba, parameter_hash
from scripts.state_dynamics_shared_flow.model import build as legacy_build


CUTOFFS = (40, 60, 80, 100)
ARMS = ('P-SINGLE', 'O-SINGLE', 'O-MULTI', 'P-MULTI')


def prefix_support(raw, point_mask, cutoff):
    """Validate only permitted observations and mask before any learned layer."""
    if cutoff not in CUTOFFS:
        raise ValueError('REGISTERED_CUTOFF_40_60_80_100_REQUIRED')
    if raw.ndim != 5 or tuple(raw.shape[1:]) != (100, 2, 150, 3):
        raise ValueError('NORMALIZED_RAW_B_100_2_150_3_REQUIRED')
    if point_mask.shape != raw.shape[:-1] or point_mask.dtype != torch.bool:
        raise ValueError('BOOLEAN_OBSERVED_POINT_MASK_REQUIRED')
    allowed = torch.arange(100, device=raw.device)[None, :, None, None] < cutoff
    support = point_mask & allowed
    if not bool(torch.isfinite(raw[support]).all()):
        raise ValueError('FINITE_OBSERVED_PREFIX_VIQ_REQUIRED')
    return support


class PooledPrefixAdapter(SignalOnlyMamba):
    """Original C0 parameters and pooling, with a nonparametric time origin."""

    def __init__(self, seed=42):
        super().__init__('B0', seed)
        self.fair_arm = 'B0-FAIR'

    def forward(self, raw, point_mask, query_records=None, cutoff=100,
                return_context=False):
        support = prefix_support(raw, point_mask, cutoff)
        clean = torch.where(support[..., None], raw, 0.)
        actual = (self.query_cycles if query_records is None
                  else torch.as_tensor(query_records, device=raw.device))
        if (actual.ndim != 1 or not bool(torch.isfinite(actual).all())
                or not bool((actual >= cutoff).all())):
            raise ValueError('KNOWN_QUERY_AT_OR_AFTER_CUTOFF_REQUIRED')
        # No clipping: K40 permits internal query 5060 for actual record 5000.
        # The original query buffer remains the actual 101..5000 label grid.
        internal = actual + (100-cutoff)
        return super().forward(clean, support, query_cycles=internal,
                               return_context=return_context)


def observer_input_guard(module, args, kwargs):
    """Finite-input contract only; no parameter, buffer or random operation."""
    raw = kwargs['raw'] if 'raw' in kwargs else args[0]
    mask = kwargs['point_mask'] if 'point_mask' in kwargs else args[1]
    cutoff = kwargs.get('cutoff', args[3] if len(args) > 3 else 100)
    prefix_support(raw, mask, cutoff)


def build(arm, seed=42):
    if arm not in ARMS:
        raise ValueError('ONLY_FOUR_REGISTERED_CONFIRMATION_ARMS')
    if arm.startswith('P-'):
        network = PooledPrefixAdapter(seed)
        legacy = 'C0'
    else:
        legacy = 'T-MULTI-U' if arm == 'O-MULTI' else 'C-MU'
        network, _ = legacy_build(legacy, seed, 'M')
        # Keep the exact legacy module and state_dict. The guard rejects an
        # unsupported numerical input before its old forward is evaluated.
        network.register_forward_pre_hook(observer_input_guard, with_kwargs=True)
    return network, dict(
        arm=arm, seed=int(seed), legacy_arm=legacy,
        parameters=sum(p.numel() for p in network.parameters()),
        active_parameters=sum(p.numel() for p in network.parameters() if p.requires_grad),
        initial_state_sha256=parameter_hash(network),
        new_trainable_parameters=0,
        state_dictionary_names_preserved=True,
        observed_soh_input=False, metadata_input=False,
        output_scale='encoded', allowed_cutoffs=list(CUTOFFS),
        pooled_internal_query='actual_query+100-cutoff' if arm.startswith('P-') else None,
        finite_prefix_input_guard=True,
        input_guard_changes_valid_computational_graph=False,
    )
