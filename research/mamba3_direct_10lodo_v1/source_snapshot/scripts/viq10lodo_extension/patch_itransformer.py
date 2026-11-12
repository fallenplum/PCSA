"""Authenticated BatteryLife PatchTST/iTransformer for fixed VIQ trajectories.

Only the original scalar projection is replaced with 129 supervised native-SOH
rows. All selected original class bodies are executed unchanged. No data loader,
label input, metadata input, history-SOH reconstruction or auxiliary loss is used.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_ROOT = ROOT / ".cache" / "viq10lodo_extension" / "source_authentication" / "patch_itransformer"
OFFICIAL_REPOSITORY = "Ruifeng-Tan/BatteryLife"
OFFICIAL_COMMIT = "3b17bb53202e10711deae0448c91f84144bb3dd9"
SOURCE_HASHES = {
    "ds_config_zero2_baseline.json": "4967ad9ba8aa4f490605ae928e54c1469293d0ebc96727d9c6c80f10681efdac",
    "LICENSE": "b5ffd8a62e89de4ee5be1f38537b512e1207e162015aaed295cabbc8b3720675",
    "README.md": "b01552fa99a397295e663e0dc6e54dad3eb87cb561cf0a0142e517cb65ce82e7",
    "utils/masking.py": "b1cd54c8b85920abaaa133767397090aa89159567aba3fb5523cc4646ffcd285",
    "layers/Embed.py": "93f4ffc9c3cc610a9e27ec994f593aa3282da9afae261a74ade8e531764ffc48",
    "layers/SelfAttention_Family.py": "e7676f4946f1be74086730085eaa1a38f77d387dd7976ef66de04335113a4e0d",
    "layers/Transformer_EncDec.py": "983b596c8135acd2918fe4a858e8a916ab031b73672988681519afc2ecea56ea",
    "models/PatchTST.py": "1ba297cab68d1deb03e277ede155486f585988411d040f1bd4b1809488e4536e",
    "models/iTransformer.py": "d92c023e124884ed91622bff92c69ba75256ff60f2f07a3e2c44fb5657f5ef8c",
    "train_eval_scripts/PatchTST.sh": "581bdc4adf09c08ef042d76addffa9ff6120dbad62c91f196386e6f48e718285",
    "train_eval_scripts/iTransformer.sh": "a01f8db5fc7b1feed576959613242587ed1460f777b54bfe9c51f67d0f0ff9bf",
    "run_main.py": "a90a5e39bd3ed26b7dad20b42f2ffaa0d18b78a9cbb76788dfbc3a36357ea216",
    "utils/tools.py": "6f4bee1839e95bbb952f9c4803bd8d3aa22a689a45724357b7f2ddc58b65c6bc",
}


def _authenticated_bytes(source_root, relative):
    path = Path(source_root) / relative
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_HASHES[relative]:
        raise RuntimeError("OFFICIAL_SOURCE_HASH_MISMATCH_" + relative)
    return data


def bootstrap_official_sources(source_root=DEFAULT_SOURCE_ROOT):
    """Explicitly fetch exact public bytes. Construction never downloads files."""
    source_root = Path(source_root)
    for relative, expected in SOURCE_HASHES.items():
        path = source_root / relative
        if not path.exists():
            url = "https://raw.githubusercontent.com/" + OFFICIAL_REPOSITORY + "/" + OFFICIAL_COMMIT + "/" + relative
            with urlopen(url, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise RuntimeError("OFFICIAL_SOURCE_DOWNLOAD_HASH_MISMATCH_" + relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        _authenticated_bytes(source_root, relative)
    return source_root


def verify_official_sources(source_root=DEFAULT_SOURCE_ROOT):
    """Authenticate model, training budget and provenance before construction."""
    manifest_path = Path(__file__).with_name("patch_itransformer_official_sources.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    declared = {relative: row["sha256"] for relative, row in manifest["files"].items()}
    if manifest["commit"] != OFFICIAL_COMMIT or declared != SOURCE_HASHES:
        raise RuntimeError("OFFICIAL_SOURCE_MANIFEST_IDENTITY_MISMATCH")
    for relative in SOURCE_HASHES:
        _authenticated_bytes(source_root, relative)
    license_bytes = Path(__file__).with_name("BATTERYLIFE_PATCH_ITRANSFORMER_LICENSE.txt").read_bytes()
    if hashlib.sha256(license_bytes).hexdigest() != SOURCE_HASHES["LICENSE"]:
        raise RuntimeError("OFFICIAL_LICENSE_IDENTITY_MISMATCH")
    return manifest


def _official_model_class(name, source_root):
    namespace = {
        "torch": torch, "nn": nn, "F": F, "np": np, "math": math,
        "sqrt": math.sqrt, "__name__": "_viq10lodo_extension_" + name,
    }
    selections = [
        ("utils/masking.py", ("TriangularCausalMask",)),
        ("layers/Embed.py", ("PositionalEmbedding", "PatchEmbedding", "DataEmbedding_inverted")),
        ("layers/SelfAttention_Family.py", ("FullAttention", "AttentionLayer")),
        ("layers/Transformer_EncDec.py", ("EncoderLayer", "Encoder")),
        ("models/" + name + ".py", ("Transpose", "FlattenHead", "Model") if name == "PatchTST" else ("Model",)),
    ]
    for relative, names in selections:
        source = _authenticated_bytes(source_root, relative).decode("utf-8-sig")
        tree = ast.parse(source, filename=relative)
        classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        if not all(item in classes for item in names):
            raise RuntimeError("OFFICIAL_CLASS_MISSING_" + relative)
        selected = ast.Module(body=[classes[item] for item in names], type_ignores=[])
        exec(compile(selected, relative, "exec"), namespace)
    return namespace["Model"]


def official_config(name):
    """Return one complete pinned shell configuration shared by all folds/seeds.

    Both scripts launch two processes with one accumulation step. Global batch
    is their per-process batch times two. Adam defaults and least_epochs=5 come
    from run_main.py. Its default encoder activation is relu. No architecture
    values are borrowed from another model or inferred from the target domain.
    """
    if name not in ("PatchTST", "iTransformer"):
        raise ValueError("UNKNOWN_OFFICIAL_MODEL")
    config = {
        "task_name": "classification", "seq_len": 1, "pred_len": 128,
        "early_cycle_threshold": 100, "charge_discharge_length": 300,
        "enc_in": 3, "factor": 3, "activation": "relu", "embed": "timeF", "freq": "h",
        "d_layers": 2, "output_num": 129, "optimizer": "Adam", "learning_rate": 0.001,
        "weight_decay": 0.0, "train_epochs": 100, "patience": 5, "least_epochs": 5,
        "scheduler": "constant", "official_processes": 2, "accumulation_steps": 1,
        "output_space": "native_soh", "auxiliary_prefixes": [],
        "budget_origin": "complete_pinned_official_battery_adaptation_shell_and_parser_defaults",
    }
    if name == "PatchTST":
        config.update({
            "d_model": 64, "d_ff": 64, "e_layers": 2, "n_heads": 4,
            "dropout": 0.1, "patch_len": 150, "stride": 150,
            "official_per_process_batch_size": 16, "global_batch_size": 32,
        })
    else:
        config.update({
            "d_model": 128, "d_ff": 256, "e_layers": 6, "n_heads": 8,
            "dropout": 0.0, "official_per_process_batch_size": 32, "global_batch_size": 64,
        })
    return config


def curves_and_record_mask(raw, point_mask):
    """Preserve fixed record/phase/point/channel order and erase unsupported VIQ."""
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
    curves = clean.permute(0, 1, 4, 2, 3).reshape(len(raw), 100, 3, 300).contiguous()
    records = point_mask.flatten(2).any(-1)
    # The original PatchTST mask otherwise leaves all attention keys at -inf.
    # One zero-valued placeholder record keeps an empty prefix numerically valid.
    safe_records = records.clone()
    safe_records[~safe_records.any(-1), 0] = True
    return curves, safe_records


class OfficialTransformerVIQ(nn.Module):
    """Original-author battery encoder and native 129-row linear task readout."""

    def __init__(self, name, source_root=DEFAULT_SOURCE_ROOT):
        super().__init__()
        self.config = official_config(name)
        verify_official_sources(source_root)
        self.model_name = name
        self.base = _official_model_class(name, source_root)(SimpleNamespace(**self.config))
        original_projection = self.base.projection
        self.base.projection = nn.Linear(original_projection.in_features, 129)
        self.register_buffer("query_records", torch.linspace(101, 5000, 128, dtype=torch.float64).round().long())

    def forward(self, raw, point_mask, query_records=None, cutoff=100):
        if cutoff != 100:
            raise ValueError("NATIVE_K100_ONLY_NO_AUXILIARY_PREFIXES")
        if query_records is not None:
            supplied = torch.as_tensor(query_records, device=self.query_records.device)
            if supplied.shape != self.query_records.shape or not torch.equal(supplied, self.query_records):
                raise ValueError("FIXED_QUERY_COORDINATES_REQUIRED")
        curves, records = curves_and_record_mask(raw, point_mask)
        output = self.base(curves, records.to(curves.dtype))
        return {"anchor": output[:, 0], "queries": output[:, 1:]}

    def training_auxiliary(self, result, supervision):
        """The original battery classification models have no auxiliary loss."""
        if not self.training:
            raise RuntimeError("SOURCE_AUXILIARY_FORBIDDEN_IN_EVAL")
        return {}


def build(name, *, seed=None, source_root=DEFAULT_SOURCE_ROOT):
    """Construct a fresh CPU model with an optional isolated initialization RNG."""
    if seed is None:
        return OfficialTransformerVIQ(name, source_root)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        return OfficialTransformerVIQ(name, source_root)
