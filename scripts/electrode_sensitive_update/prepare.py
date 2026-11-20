"""Build source-only electrode observation caches with provenance and masks."""
from __future__ import annotations

import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..shared_degradation_state_v1.data import ROOT, PRIVATE as ORIGINAL_PRIVATE, array_sha, load_physical, read, sha, write
from ..voltage_state_mamba.train import FOLDS, atomic_archive
from ..voltage_state_mamba.voltage import held_voltage_blocks
from .electrode import KEYS, extract, prior_bank


TAG = "electrode_sensitive_update_v1"
PRIVATE, REPORT, PUBLIC = ROOT/".cache"/TAG, ROOT/"research"/TAG, ROOT/"results"/TAG
FEATURES = PRIVATE/"features"
SOURCE_VIEWS = (("train", "train_blocks"), ("val", "full"), ("val", "evaluation_blocks"))
BINDING = ORIGINAL_PRIVATE/"BINDING_PRIVATE.json"


def identity(ids, fold, role, mode, held, binding_sha, prior_sha):
    return dict(fold=fold, role=role, mode=mode, cells=len(ids),
                ordered_cells_sha256=array_sha(np.asarray(ids).astype(str)),
                hidden_voltage_sha256=None if held is None else array_sha(held.cpu().numpy()),
                physical_binding_sha256=binding_sha, mohtat_artifact_sha256=prior_sha,
                code_sha256={name:sha(Path(__file__).with_name(name)) for name in ("electrode.py", "prepare.py")})


def load_cached(folder, expected):
    receipt = read(folder/"receipt.json")
    asset = folder/"features.npz"
    if receipt["identity"] != expected or receipt["archive_sha256"] != sha(asset):
        raise ValueError("Electrode cache identity differs")
    with np.load(asset, allow_pickle=False) as data:
        values = {key:torch.from_numpy(data[key]) for key in KEYS}
    n = expected["cells"]
    shapes = ((n,100,3),(n,100,3,3),(n,100,3,3),(n,100))
    for (key,value), shape in zip(values.items(),shapes):
        expected_dtype = torch.bool if key == "electrode_valid" else torch.float32
        if tuple(value.shape) != shape or value.dtype != expected_dtype or not torch.isfinite(value).all():
            raise ValueError("Electrode feature shape, dtype or finiteness differs")
    return values, receipt


def build_cached(folder, expected, pack, held, device, bank):
    if (folder/"receipt.json").is_file():
        return load_cached(folder, expected)
    clock = perf_counter()
    values, stats = extract(pack, held, device, bank)
    asset = folder/"features.npz"
    atomic_archive(asset, **{key:value.numpy() for key,value in values.items()})
    result = dict(status="COMPLETE", identity=expected, archive_sha256=sha(asset), counts=stats,
                  seconds=perf_counter()-clock)
    write(folder/"receipt.json", result)
    print("OBSERVATION_READY", expected["fold"], expected["role"], expected["mode"], stats, flush=True)
    return values, result


def source_features(device):
    binding = read(BINDING)
    if binding["physical_units"] != ["V", "A", "Ah"]:
        raise ValueError("Original physical coordinate changed")
    bind_sha, (bank, prior_sha) = sha(BINDING), prior_bank(device)
    source_ids = dict(train="source_train_ids", val="source_validation_ids")
    declared = {}
    for fold in FOLDS:
        for role in ("train","val"):
            names = binding["folds"][fold][source_ids[role]]
            if set(names) & set(binding["folds"][fold]["target_ids"]):
                raise ValueError("Fold source overlaps registered target")
            raw, point_mask = zip(*(load_physical(name, binding["cells"][name]) for name in names))
            pack = dict(ids=np.asarray(names), physical=np.stack(raw), point_mask=np.stack(point_mask))
            del raw, point_mask
            for _,mode in (entry for entry in SOURCE_VIEWS if entry[0] == role):
                m = torch.from_numpy(pack["point_mask"])
                held = held_voltage_blocks(m, mode) if mode != "full" else None
                expected = identity(pack["ids"],fold,role,mode,held,bind_sha,prior_sha)
                _, result = build_cached(FEATURES/fold/role/mode,expected,pack,held,device,bank)
                declared[f"{fold}/{role}/{mode}"] = result
            del pack
            gc.collect()
    write(REPORT/"SOURCE_OBSERVATION_CACHES.json",dict(status="COMPLETE", source_roles=declared,
          all_roles_per_fold=True, source_future_SOH_reads=0, target_array_reads=0, SOH_optimizer_updates=0))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    source_features(torch.device("cuda"))
