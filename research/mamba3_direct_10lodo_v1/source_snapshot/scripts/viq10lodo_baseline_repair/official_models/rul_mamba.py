"""Pinned official RUL-Mamba core with an explicit VIQ trajectory task adapter.

Paper DOI 10.1016/j.est.2025.116376, official USTC-AI4EEE/RUL-Mamba.
The original task consumes a capacity history and predicts the next capacity.
This wrapper preserves the original class bodies of VarEncoder, feature
attention, Mamba encoder/decoder, and GRN. It changes only the feature count
and final linear output width for the fixed VIQ-only PCSA task. It is named
RUL-Mamba-VIQ-adapted, rather than an original-task reproduction.

One NASA official preset is fixed before training. Its single decoder avoids
silently repairing the official two-decoder forward loop, whose intermediate
outputs are overwritten. No original core loop is rewritten here.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import math
from pathlib import Path
import sys
from urllib.request import urlopen

import torch
from einops import einsum, rearrange, repeat
from torch import nn
from torch.nn import functional as F


OFFICIAL_REPOSITORY = "USTC-AI4EEE/RUL-Mamba"
OFFICIAL_COMMIT = "54d21ba8fc22dadbee9e709e6065f36214f02918"
DEFAULT_SOURCE_ROOT = Path(__file__).resolve().parents[1] / "official_source_cache" / "RUL-Mamba"
FORECASTING_REPOSITORY = "sktime/pytorch-forecasting"
FORECASTING_COMMIT = "7f67513a8e9a7985de831b3269d4f7692cdf3380"
DEFAULT_FORECASTING_SOURCE_ROOT = DEFAULT_SOURCE_ROOT.parent / "pytorch-forecasting-v0.10.3"
FORECASTING_HASHES = {
    "pytorch_forecasting/optim.py": "3bba5beb112d69b4d93538400a257ce480252a8a22329a8deb9d1e3df2a6c1c3",
    "pytorch_forecasting/models/base_model.py": "edc42540df0eb842b22dcb7055bf46a8a91c5d71043fb2984b1de3adb4e2000e",
    "pytorch_forecasting/metrics/point.py": "1b7c81d88185e5192c6f316c33f30912ee09f13f8d115a88f12ca862e130b720",
    "LICENSE": "e75d3121f6503346fba50d12b5f1937550d520a70bdeaf8f341e86f4b60c6799",
}
SOURCE_HASHES = {
    "Models/RULMamba.py": "6ed1c93566c5e4cfbac07885938ac27cbefe3baf2d623733b7bdb80843ba96b5",
    "Models/MambaSimple.py": "0f3cc88341773ffbc730db6ed1b07029e895c31cdc7ddf1faa2668ecffb8fbbc",
    "Configs/NASA/Univariable/RULMamba.yaml": "9f7246cb099f2532d6bfef05e7675d3704eaced1626cc983be0fd7283529f44e",
    "Configs/NASA/Univariable/Base.yaml": "e188e9340e0f58cfb04b01c5dcb04ead7e73b9facf6435278d6303240ef08229",
    "Scripts/NASA_Univariable_RUL_Prediction/Train_NASA_Univariable.py": "e5632c47c3e4dc68b5c67916bb1d32d7ea40df6d2828df54d0fa797ec4028d9c",
    "requirements.txt": "e503d23cd0b7311d7617464c255ca7262f383043e2b6724ca24794cf5abfbb48",
    "README.md": "f1b9ecc0827002420164e9b869929ab806458bd331b6625919190b6135dcc53f",
}


def _authenticated_bytes(source_root, relative):
    payload = (Path(source_root) / relative).read_bytes()
    if hashlib.sha256(payload).hexdigest() != SOURCE_HASHES[relative]:
        raise RuntimeError("RUL_MAMBA_OFFICIAL_SOURCE_HASH_MISMATCH_" + relative)
    return payload


def bootstrap_official_sources(source_root=DEFAULT_SOURCE_ROOT):
    """Explicitly fetch pinned public sources. Model construction never downloads."""
    source_root = Path(source_root)
    for relative, expected in SOURCE_HASHES.items():
        path = source_root / relative
        if not path.exists():
            url = "https://raw.githubusercontent.com/" + OFFICIAL_REPOSITORY + "/" + OFFICIAL_COMMIT + "/" + relative
            with urlopen(url, timeout=90) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise RuntimeError("RUL_MAMBA_DOWNLOAD_HASH_MISMATCH_" + relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        _authenticated_bytes(source_root, relative)
    return source_root


def bootstrap_forecasting_sources(source_root=DEFAULT_FORECASTING_SOURCE_ROOT):
    """Fetch the MIT-licensed exact dependency files without installing the package."""
    source_root = Path(source_root)
    for relative, expected in FORECASTING_HASHES.items():
        path = source_root / relative
        if not path.exists():
            url = "https://raw.githubusercontent.com/" + FORECASTING_REPOSITORY + "/" + FORECASTING_COMMIT + "/" + relative
            with urlopen(url, timeout=90) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise RuntimeError("FORECASTING_DOWNLOAD_HASH_MISMATCH_" + relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("FORECASTING_SOURCE_HASH_MISMATCH_" + relative)
    return source_root


def official_config():
    """NASA YAML plus pinned pytorch-forecasting 0.10.3 defaults.

    The official train script passes SMAPE and learning_rate to BaseModel.
    It does not override the dependency's default Ranger optimizer. The
    ReduceLROnPlateau scheduler has patience 1000 and cooldown 1000, exceeding
    the 200-epoch budget. The PCSA source-selection metric is set by the
    experiment harness and must be disclosed separately from native val_loss.
    """
    return {
        "name": "RUL-Mamba-VIQ-adapted",
        "official_preset": "Configs/NASA/Univariable/RULMamba.yaml",
        "official_base_config": "Configs/NASA/Univariable/Base.yaml",
        "official_seq_len": 16,
        "official_pred_len": 1,
        "official_enc_in": 1,
        "seq_len": 100,
        "pred_len": 128,
        "enc_in": 1200,
        "output_num": 129,
        "d_model": 48,
        "n_dec_layer": 1,
        "dropout": 0.1,
        "expand": 2,
        "d_inner": 96,
        "dt_rank": 3,
        "d_ff": 96,
        "d_conv": 4,
        "optimizer": "Ranger",
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "optimizer_betas": [0.95, 0.999],
        "optimizer_epsilon": 1e-5,
        "optimizer_lookahead_alpha": 0.5,
        "optimizer_lookahead_k": 6,
        "optimizer_N_sma_threshhold": 5,
        "optimizer_step_requires_closure": True,
        "optimizer_restore_compatibility": "restore_missing_Ranger_attributes_in___setstate___only_step_rule_unchanged",
        "train_epochs": 200,
        "patience": 20,
        "native_early_stop_min_delta": 1e-5,
        "global_batch_size": 16,
        "gradient_clip_val": 0.2,
        "shuffle_train": True,
        "drop_last_train": True,
        "native_primary_loss": "SMAPE",
        "native_smape_formula": "2*abs(pred-target)/(abs(pred)+abs(target)+1e-8)",
        "native_smape_percent_multiplier": 1.0,
        "adapted_loss_reduction": "query_and_anchor_each_use_complete_effective_batch_valid_support_denominator",
        "native_selection_metric": "val_loss",
        "scheduler": "ReduceLROnPlateau",
        "scheduler_factor": 0.5,
        "scheduler_patience": 1000,
        "scheduler_cooldown": 1000,
        "scheduler_min_lr": 1e-5,
        "optimizer_default_origin": "pytorch-forecasting==0.10.3 BaseModel.configure_optimizers",
        "source_checkpoint_metric": "native_point_weighted_MAPE_task_protocol_override",
        "output_space": "native_soh",
        "auxiliary_prefixes": [],
        "auxiliary_losses": [],
        "input_adapter": "per_record_900_standardized_VIQ_then_300_boolean_point_mask",
        "readout_adapter": "replace_official_Linear48_to_1_with_Linear48_to_129_anchor_first",
        "target_normalizer": "not_used_no_history_or_future_SOH_deployment_inputs",
    }


def forecasting_identity(source_root=DEFAULT_FORECASTING_SOURCE_ROOT):
    for relative, expected in FORECASTING_HASHES.items():
        if hashlib.sha256((Path(source_root) / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError("FORECASTING_SOURCE_HASH_MISMATCH_" + relative)
    return {"repository": FORECASTING_REPOSITORY, "version": "0.10.3",
            "commit": FORECASTING_COMMIT, "files": dict(FORECASTING_HASHES)}


def build_optimizer(parameters, *, source_root=DEFAULT_FORECASTING_SOURCE_ROOT):
    """Execute the exact standalone official Ranger file with no package imports.

    Its original step method unconditionally calls closure(). A trainer that
    has already accumulated gradients must supply a no-op closure, for example
    optimizer.step(lambda: None). Calling optimizer.step() is not supported by
    this exact historical implementation. No implementation line is patched.
    """
    forecasting_identity(source_root)
    module_name = "_pcsa_pytorch_forecasting_0103_optim"
    if module_name not in sys.modules:
        path = Path(source_root) / "pytorch_forecasting/optim.py"
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[module_name] = module
    module = sys.modules[module_name]
    if not hasattr(module, "StateCompatibleRanger"):
        class StateCompatibleRanger(module.Ranger):
            """Restore old Ranger state through current torch Optimizer loading."""

            def __setstate__(self, state):
                restored = dict(state)
                groups = restored.get("param_groups", [])
                group = groups[0] if groups else {}
                restored.setdefault("radam_buffer", [[None, None, None] for _ in range(10)])
                restored.setdefault("alpha", group.get("alpha", 0.5))
                restored.setdefault("k", group.get("k", 6))
                restored.setdefault("N_sma_threshhold", group.get("N_sma_threshhold", 5))
                super().__setstate__(restored)

        StateCompatibleRanger.__module__ = module_name
        StateCompatibleRanger.__qualname__ = "StateCompatibleRanger"
        module.StateCompatibleRanger = StateCompatibleRanger
    config = official_config()
    return module.StateCompatibleRanger(
        parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"])


def build_scheduler(optimizer):
    """Match the original BaseModel float-learning-rate scheduler configuration."""
    config = official_config()
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config["scheduler_factor"],
        patience=config["scheduler_patience"], cooldown=config["scheduler_cooldown"],
        min_lr=config["scheduler_min_lr"])


def smape_terms(prediction, target, mask):
    """Return masked SMAPE sum/count for independent full-batch denominators.

    The exact native point formula adds 1e-8 to the denominator. It does not
    clamp the denominator and does not multiply by 100. Compute query and
    anchor terms separately and divide by their effective-batch support counts.
    """
    if prediction.shape != target.shape or mask.shape != target.shape or mask.dtype != torch.bool:
        raise ValueError("MATCHED_PREDICTION_TARGET_BOOLEAN_MASK_REQUIRED")
    if not bool(torch.isfinite(target[mask]).all()):
        raise ValueError("FINITE_SUPPORTED_SOURCE_LABEL_REQUIRED")
    clean_target = torch.where(mask, target.float(), 0.0)
    clean_prediction = torch.where(mask, prediction.float(), 0.0)
    point_loss = 2 * (clean_prediction - clean_target).abs() / (
        clean_prediction.abs() + clean_target.abs() + 1e-8)
    return point_loss.sum(), int(mask.sum())


def verify_official_sources(source_root=DEFAULT_SOURCE_ROOT):
    for relative in SOURCE_HASHES:
        _authenticated_bytes(source_root, relative)
    return {
        "repository": OFFICIAL_REPOSITORY,
        "commit": OFFICIAL_COMMIT,
        "paper_doi": "10.1016/j.est.2025.116376",
        "files": dict(SOURCE_HASHES),
        "configuration": official_config(),
        "core_execution": "unchanged_authenticated_class_ASTs",
    }


def _official_core(source_root):
    namespace = {
        "__name__": "_pcsa_official_rul_mamba",
        "torch": torch,
        "nn": nn,
        "F": F,
        "math": math,
        "einsum": einsum,
        "rearrange": rearrange,
        "repeat": repeat,
    }
    selections = [
        ("Models/MambaSimple.py", ("MambaBlock",)),
        ("Models/RULMamba.py", ("MyGLU", "GRN", "VarEncoder", "DecoderBlock", "AttentionSE2D", "RULMamba")),
    ]
    for relative, class_names in selections:
        source = _authenticated_bytes(source_root, relative).decode("utf-8-sig")
        tree = ast.parse(source, filename=relative)
        classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        if not all(name in classes for name in class_names):
            raise RuntimeError("RUL_MAMBA_OFFICIAL_CLASS_MISSING_" + relative)
        selected = ast.Module(body=[classes[name] for name in class_names], type_ignores=[])
        exec(compile(selected, relative, "exec"), namespace)
        if relative == "Models/MambaSimple.py":
            namespace["Mamba"] = namespace["MambaBlock"]
    return namespace["RULMamba"]


def _record_features(raw, point_mask):
    if raw.ndim != 5 or tuple(raw.shape[1:]) != (100, 2, 150, 3):
        raise ValueError("RAW_B_100_2_150_3_REQUIRED")
    if raw.dtype != torch.float32:
        raise ValueError("FP32_RAW_REQUIRED")
    if point_mask.dtype != torch.bool or point_mask.shape != raw.shape[:-1]:
        raise ValueError("BOOLEAN_POINT_MASK_REQUIRED")
    if point_mask.device != raw.device:
        raise ValueError("INPUT_MASK_DEVICE_MISMATCH")
    if not bool(torch.isfinite(raw[point_mask]).all()):
        raise ValueError("FINITE_SUPPORTED_INPUT_REQUIRED")
    clean = torch.where(point_mask[..., None], raw, 0.0)
    return torch.cat((clean.flatten(2), point_mask.flatten(2).to(raw.dtype)), dim=-1)


class RULMambaVIQ(nn.Module):
    """VIQ-only deployment wrapper with the unchanged official FAN/Mamba/GRN."""

    native_output = True

    def __init__(self, source_root=DEFAULT_SOURCE_ROOT):
        super().__init__()
        self.config = official_config()
        self.source_identity = verify_official_sources(source_root)
        self.model_name = self.config["name"]
        self.base = _official_core(source_root)(
            enc_in=self.config["enc_in"],
            d_model=self.config["d_model"],
            n_dec_layer=self.config["n_dec_layer"],
            dropout=self.config["dropout"],
            expand=self.config["expand"],
        )
        original_projection = self.base.proj
        self.base.proj = nn.Linear(original_projection.in_features, self.config["output_num"])
        self.register_buffer("query_records", torch.linspace(101, 5000, 128, dtype=torch.float64).round().long())

    def forward(self, raw, point_mask, query_records=None, cutoff=100):
        if cutoff != 100:
            raise ValueError("NATIVE_K100_ONLY_NO_AUXILIARY_PREFIXES")
        if query_records is not None:
            supplied = torch.as_tensor(query_records, device=self.query_records.device)
            if supplied.shape != self.query_records.shape or not torch.equal(supplied, self.query_records):
                raise ValueError("FIXED_QUERY_COORDINATES_REQUIRED")
        features = _record_features(raw, point_mask)
        output = self.base(features, x_dec=None)[:, 0, :]
        return {"anchor": output[:, 0], "queries": output[:, 1:]}

    def training_auxiliary(self, result, supervision):
        """The selected original model has no source-only auxiliary objective."""
        if not self.training:
            raise RuntimeError("SOURCE_AUXILIARY_FORBIDDEN_IN_EVAL")
        return {}


def build(name="RUL-Mamba", *, seed=None, source_root=DEFAULT_SOURCE_ROOT):
    if name not in ("RUL-Mamba", "RULMamba", "RUL-Mamba-VIQ-adapted"):
        raise ValueError("UNKNOWN_OFFICIAL_RUL_MAMBA_MODEL")
    if seed is None:
        return RULMambaVIQ(source_root)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        return RULMambaVIQ(source_root)
