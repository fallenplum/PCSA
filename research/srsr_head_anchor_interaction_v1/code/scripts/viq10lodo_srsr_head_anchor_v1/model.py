"""Dispatch the six fixed head/anchor experiments with initializer identity."""
from __future__ import annotations

import torch


ARMS = (
    "SR111-DIRECT", "SR000-DIRECT", "SR000-QUERY", "RLinear-VIQ",
    "SR111-AnchorRaw", "SR111-AnchorDeep",
)
SEEDS = (31415, 2024, 1234)
PARAMETERS = {
    "SR111-DIRECT": 114285, "SR000-DIRECT": 114285,
    "SR000-QUERY": 100517, "RLinear-VIQ": 16630,
    "SR111-AnchorRaw": 101070, "SR111-AnchorDeep": 101070,
}
ROUTING_ARMS = {
    "SR111-DIRECT": "SR-111", "SR000-DIRECT": "SR-000",
    "SR000-QUERY": "SR-000", "SR111-AnchorRaw": "SR-111",
    "SR111-AnchorDeep": "SR-111",
}


def _parameter_hash(model):
    from scripts.signal_only_4lodo_epo.model import parameter_hash
    return parameter_hash(model)


def _check_canonical_metadata(metadata, require_canonical):
    # The factorial builder always restores the archived PM16 state and checks
    # its full hash. Its public require_canonical argument does not itself
    # implement this contract, so require the resulting authentication fields.
    if require_canonical:
        fields = ("original_PM16_archive_sha256", "original_PM16_initial_state_sha256")
        if any(not isinstance(metadata.get(field), str) or len(metadata[field]) != 64
               for field in fields):
            raise ValueError("HEAD_ANCHOR_AUTHENTICATED_PM16_METADATA_REQUIRED")


def build(arm, seed, *, require_canonical=True):
    if arm not in ARMS:
        raise ValueError("UNREGISTERED_HEAD_ANCHOR_ARM")
    if seed not in SEEDS:
        raise ValueError("UNREGISTERED_HEAD_ANCHOR_SEED")
    if arm == "RLinear-VIQ":
        from . import rlinear_model, rlinear_official
        network = rlinear_model.build(seed)
        source_identity = rlinear_official.verify_sources()
        metadata = {
            "underlying_builder": "rlinear_model.build",
            "underlying_canonical_arm": None,
            "initialization_key": network.initialization_key,
            "initialization_seed": network.initialization_seed,
            "official_source_identity": source_identity,
            "configuration": dict(network.config),
            "future_forward_implementation": "original_RLinear_shared_temporal_100_to_129_plus_SOH_readout",
            "SOH_readout_parameters": 1201,
        }
    else:
        from . import head_model
        if arm in (*head_model.DIRECT_ARMS, *head_model.QUERY_ARMS):
            network, metadata = head_model.build(
                arm, seed, require_canonical=require_canonical)
            metadata = dict(metadata)
        else:
            from . import anchor_model
            # This exact builder/class is also used by head_model. Its common
            # initializer delegates 2024 to the base archive and the other two
            # registered seeds to the authenticated seed-extension archives.
            network, metadata = head_model.reference.build(
                "SR-111", seed, require_canonical=require_canonical)
            metadata = dict(metadata)
            _check_canonical_metadata(metadata, require_canonical)
            if _parameter_hash(network) != metadata["initial_state_sha256"]:
                raise ValueError("HEAD_ANCHOR_BASE_INITIAL_STATE_MISMATCH")
            network, addition = anchor_model.build(network, arm, seed)
            metadata.update(addition)
        _check_canonical_metadata(metadata, require_canonical)
        expected_routing = ROUTING_ARMS[arm]
        if getattr(network, "sr_arm", None) != expected_routing:
            raise ValueError("HEAD_ANCHOR_ROUTING_IDENTITY_MISMATCH")
        metadata["underlying_builder"] = "scripts.viq10lodo_factorial_extension.model.build"
        metadata["underlying_canonical_arm"] = expected_routing
        metadata["routing_arm"] = expected_routing
        metadata["canonical_initializer_archives_required"] = bool(require_canonical)

    parameters = sum(parameter.numel() for parameter in network.parameters())
    active = sum(parameter.numel() for parameter in network.parameters() if parameter.requires_grad)
    if parameters != PARAMETERS[arm] or active != parameters:
        raise ValueError("HEAD_ANCHOR_PARAMETER_CONTRACT_MISMATCH_" + arm)
    full_hash = _parameter_hash(network)
    if "initial_state_sha256" in metadata and metadata["initial_state_sha256"] != full_hash:
        raise ValueError("HEAD_ANCHOR_INITIAL_STATE_HASH_MISMATCH")
    network.arm = arm
    network.experiment_arm = arm
    network.native_output = False
    metadata.update(
        arm=arm, seed=int(seed), builder_arm=arm, loss_arm=arm,
        builder="scripts.viq10lodo_srsr_head_anchor_v1.model.build",
        parameters=parameters, active_parameters=active,
        initial_state_sha256=full_hash, output_space="encoded",
        query_outputs=128, native_output=False,
        no_observed_SOH_or_metadata_input=True,
        pretrained_selected_weights_loaded=False,
        source_only_checkpoint_selection=True,
        input_coordinate="provided_record",
    )
    return network, metadata


def _gradient_norm(parameters):
    values = [parameter.grad.detach().double().square().sum()
              for parameter in parameters if parameter.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


def training_mechanism(model, update=None):
    groups = {}
    for name, attribute in (
        ("frontend", "frontend"), ("local", "local"),
        ("history", "condition_blocks"), ("condition_pool", "condition_pool"),
        ("state_projection", "state_projection"), ("generator_f", "generator_f"),
        ("anchor", "anchor_head"), ("decoder", "decoder"),
        ("direct_head", "direct_head"), ("anchor_residual", "anchor_residual"),
        ("SOH_readout", "soh_readout"),
    ):
        module = getattr(model, attribute, None)
        if module is not None:
            groups[name] = _gradient_norm(module.parameters())
    if getattr(model, "arm", None) == "RLinear-VIQ":
        groups["RLinear_temporal"] = _gradient_norm(model.core.Linear.parameters())
        groups["RevIN_affine"] = _gradient_norm(model.core.rev.parameters())

    projection = getattr(getattr(getattr(model, "local", None), "mixer", None), "in_proj", None)
    projection_norms = {}
    if projection is not None:
        gradient = projection.weight.grad
        slices = {"z": (0, 64), "x": (64, 128), "B": (128, 132),
                  "C": (132, 136), "delta": (136, 140)}
        projection_norms = {
            name: float(gradient[left:right].detach().double().norm())
            if gradient is not None else 0.0
            for name, (left, right) in slices.items()
        }
    activation = {}
    residual = getattr(model, "anchor_residual", None)
    if residual is not None:
        activation = {
            "hidden_gradient_norm": _gradient_norm(residual[0].parameters()),
            "output_gradient_norm": _gradient_norm(residual[-1].parameters()),
            "hidden_parameter_norm": float(torch.cat([
                parameter.detach().flatten().double() for parameter in residual[0].parameters()
            ]).norm()),
            "output_parameter_norm": float(torch.cat([
                parameter.detach().flatten().double() for parameter in residual[-1].parameters()
            ]).norm()),
        }
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    finite = all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
    return {
        "optimizer_update": update,
        "arm": getattr(model, "arm", None),
        "routing_arm": getattr(model, "sr_arm", None),
        "gradient_scope": "effective_batch_before_clip",
        "norms": groups,
        "projection_gradient_norms": projection_norms,
        "anchor_residual_activation": activation,
        "total_gradient_norm": _gradient_norm(model.parameters()),
        "parameter_tensors_with_gradient": len(gradients),
        "parameter_tensors_with_nonzero_gradient": sum(bool(gradient.any()) for gradient in gradients),
        "all_recorded_gradients_finite": finite,
        "RLinear_anchor_and_query_share_SOH_readout": getattr(model, "arm", None) == "RLinear-VIQ",
    }
