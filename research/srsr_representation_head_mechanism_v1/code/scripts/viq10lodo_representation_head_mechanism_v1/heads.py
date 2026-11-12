"""Fresh future readouts for a frozen 128-dimensional SRSR history summary.

The selected encoder and its original anchor are external frozen inputs.  A
head owns its future state/condition maps, never an old selected latent map.
"""
from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn


HEADS = ("FLOW", "DIRECT", "QUERY")
SEEDS = (31415, 2024, 1234)
HEAD_PARAMETERS = {"FLOW": 17864, "DIRECT": 16512, "QUERY": 17856}
FROZEN_CORE_PARAMETERS = 97773
DIRECT_HEAD_SEED_TAG = "pcsa_official_mamba3_direct_v1_residual_128"
QUERY_HEAD_SEED_TAG = "pm16_shared_query_50_22_v1"
SOURCE_MODULES = ("state_projection", "condition_pool", "generator_f")


def head_name(head):
    if head in HEADS:
        return head
    pieces = str(head).split("-")
    if len(pieces) == 3 and pieces[0] == "B" and all(piece in HEADS for piece in pieces[1:]):
        return pieces[-1]
    raise ValueError("REGISTERED_FROZEN_READOUT_HEAD_REQUIRED")


class BHead(nn.Module):
    """Use cached summary/anchor tensors and train only a fresh future head."""

    def __init__(self, head, *, state_projection=None, condition_pool=None,
                 generator_f=None, decoder=None, direct_head=None):
        super().__init__()
        self.head_kind = head_name(head)
        self.arm = head
        self.fair_arm = "B0-FAIR"
        self.native_output = False
        if self.head_kind == "DIRECT":
            if direct_head is None or any(module is not None for module in
                                          (state_projection, condition_pool, generator_f, decoder)):
                raise ValueError("DIRECT_REQUIRES_ONLY_THE_ACTIVE_128_QUERY_HEAD")
            self.direct_head = direct_head
        else:
            modules = (state_projection, condition_pool, generator_f, decoder)
            if direct_head is not None or any(module is None for module in modules):
                raise ValueError("FLOW_QUERY_REQUIRE_FRESH_STATE_CONDITION_GENERATOR_DECODER")
            self.state_projection = state_projection
            self.condition_pool = condition_pool
            self.generator_f = generator_f
            self.decoder = decoder
        self.register_buffer(
            "query_records", torch.linspace(101., 5000., 128, dtype=torch.float64).round().long())
        count = sum(parameter.numel() for parameter in self.parameters())
        if count != HEAD_PARAMETERS[self.head_kind]:
            raise ValueError("FROZEN_FUTURE_HEAD_PARAMETER_COUNT_MISMATCH")
        if not all(parameter.requires_grad for parameter in self.parameters()):
            raise ValueError("ALL_NEW_HEAD_PARAMETERS_MUST_BE_TRAINABLE")

    def forward(self, summary, anchor, cutoff=100, query_records=None):
        if cutoff not in (40, 60, 80, 100):
            raise ValueError("REGISTERED_PREFIX_REQUIRED")
        if summary.ndim != 2 or summary.shape[1] != 128 or anchor.shape != summary.shape[:1]:
            raise ValueError("FROZEN_SUMMARY128_AND_SCALAR_ANCHOR_REQUIRED")
        if summary.dtype != torch.float32 or anchor.dtype != torch.float32:
            raise ValueError("FROZEN_READOUT_FP32_INPUT_REQUIRED")
        if summary.device != anchor.device or not bool(torch.isfinite(summary).all()
                                                       and torch.isfinite(anchor).all()):
            raise ValueError("FINITE_SAME_DEVICE_FROZEN_INPUT_REQUIRED")
        if summary.requires_grad or anchor.requires_grad:
            raise ValueError("FROZEN_ENCODER_AND_ANCHOR_INPUTS_REQUIRED")
        query = self.query_records if query_records is None else torch.as_tensor(
            query_records, device=summary.device)
        if query.ndim != 1 or not bool(torch.isfinite(query).all()) or not bool((query >= cutoff).all()):
            raise ValueError("KNOWN_FUTURE_QUERY_REQUIRED")
        if self.head_kind == "DIRECT":
            matches = query[:, None] == self.query_records[None]
            if not bool(matches.any(-1).all()):
                raise ValueError("DIRECT_HEAD_USES_FIXED_128_QUERY_COORDINATES")
            residual = self.direct_head(summary)
            prediction = anchor[:, None] + residual[:, matches.to(torch.int64).argmax(-1)]
        else:
            condition = self.condition_pool(summary)
            state = self.state_projection(summary).tanh()
            theta = self.generator_f(condition)
            if self.head_kind == "QUERY":
                from scripts.pm16_flow_vs_query.model import SharedTimeQuery
                prediction = SharedTimeQuery.readout(self, state, anchor, theta, query, cutoff)
            else:
                from scripts.state_dynamics_shared_flow.model import flow
                tau = (query.to(summary.dtype) - cutoff) / 1000.
                future = flow(state[:, None], tau[None, :, None],
                              (theta[0][:, None], theta[1][:, None]))
                correction = self.decoder(future).squeeze(-1) - self.decoder(state).squeeze(-1)[:, None]
                correction = torch.where((query == cutoff)[None], 0., correction)
                prediction = anchor[:, None] + correction
        return dict(queries=prediction, anchor=anchor)


def build(head, seed, *, require_canonical=True):
    """Restore one authenticated untrained Flow, then retain only head modules.

    The old untrained archives provide state/condition/generator/Flow-decoder
    values. Direct and Query use their registered original isolated seed keys.
    Encoder provenance has no influence on the new-head initialization.
    """
    kind = head_name(head)
    if int(seed) not in SEEDS:
        raise ValueError("REGISTERED_THREE_SEED_REQUIRED")
    from scripts.viq10lodo_factorial_extension import model as reference
    from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
    from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed

    original, metadata = reference.build("SR-111", int(seed), require_canonical=require_canonical)
    original_hash = parameter_hash(original)
    if original_hash != metadata["initial_state_sha256"]:
        raise ValueError("AUTHENTICATED_UNTRAINED_FLOW_STATE_CHANGED")
    if sum(parameter.numel() for parameter in original.parameters()) != 100525:
        raise ValueError("ORIGINAL_PM16_FLOW_PARAMETER_IDENTITY_REQUIRED")
    identity_fields = ("original_PM16_archive_sha256", "original_PM16_initial_state_sha256")
    if require_canonical and any(not isinstance(metadata.get(key), str)
                                 or len(metadata[key]) != 64 for key in identity_fields):
        raise ValueError("AUTHENTICATED_UNTRAINED_FLOW_ARCHIVE_REQUIRED")
    if kind == "DIRECT":
        with isolated_cpu_seed(_seed(int(seed), DIRECT_HEAD_SEED_TAG)):
            direct = nn.Linear(128, 128)
        network = BHead(head, direct_head=direct)
        initialization_key = DIRECT_HEAD_SEED_TAG
        source_modules = []
    else:
        modules = {name: deepcopy(getattr(original, name)) for name in SOURCE_MODULES}
        if kind == "FLOW":
            decoder = deepcopy(original.decoder)
            initialization_key = "authenticated_untrained_PM16_state_condition_generator_decoder"
        else:
            from scripts.pm16_flow_vs_query.model import HEAD_SEED_TAG
            if HEAD_SEED_TAG != QUERY_HEAD_SEED_TAG:
                raise ValueError("REGISTERED_ORIGINAL_QUERY_INITIALIZATION_KEY_CHANGED")
            with isolated_cpu_seed(_seed(int(seed), HEAD_SEED_TAG)):
                decoder = nn.Sequential(nn.Linear(50, 22), nn.GELU(), nn.Linear(22, 1, bias=False))
                nn.init.normal_(decoder[-1].weight, mean=0.0, std=0.01)
            initialization_key = HEAD_SEED_TAG
        network = BHead(head, decoder=decoder, **modules)
        source_modules = list(SOURCE_MODULES) + (["decoder"] if kind == "FLOW" else [])
    if parameter_hash(original) != original_hash:
        raise ValueError("UNTRAINED_SOURCE_MODEL_MODIFIED_DURING_HEAD_BUILD")
    details = dict(head=kind, seed=int(seed), parameters=HEAD_PARAMETERS[kind],
        active_parameters=sum(parameter.numel() for parameter in network.parameters() if parameter.requires_grad),
        frozen_deployment_core_parameters=FROZEN_CORE_PARAMETERS,
        deployment_total_parameters=FROZEN_CORE_PARAMETERS + HEAD_PARAMETERS[kind],
        initial_state_sha256=parameter_hash(network), head_initialization_key=initialization_key,
        authenticated_untrained_flow_state_sha256=original_hash,
        original_untrained_archive_identity={key: metadata.get(key) for key in identity_fields},
        source_modules_copied_from_untrained=source_modules,
        selected_latent_parameters_loaded=False, encoder_provenance_used_for_initialization=False,
        anchor_trainable=False, cached_summary_dimension=128, output_space="encoded",
        initial_modules_sha256={name: parameter_hash(module) for name, module in network.named_children()},
        parameter_sharing_change="fresh_future_state_condition_maps_separate_from_frozen_original_anchor_maps")
    return network, details
