"""Prepare the ten source roles and certify the inherited model before updating."""
import argparse
from hashlib import sha256
import shutil

import numpy as np
import torch

from . import common as c, io
from .model import initialized_model
from .train import configuration


def register():
    specification = dict(parent_commit=c.BASE, branch=c.BRANCH, model="F_phys",
                         original_cohort=576, domain_counts=c.DOMAIN_COUNTS,
                         benchmark_seeds=list(c.SEEDS), mechanism_seeds=[11, 22, 33],
                         historical_benchmark_seed_selection=True, historical_domain_exposure=True,
                         default_new_fits=30, expected_reuse=120, maximum_successful_updates=120000,
                         F0_recovery_only_fits_cap=30, additional_model_search=0,
                         target_scored_after_complete_source_seal=True,
                         input="VIQ_and_mask_first_100_provided_records",
                         parameters=110701, objective=configuration("F"),
                         primary_metric="native_cell_MAPE_then_seed_then_domain_equal",
                         query_records=c.QUERY.tolist())
    c.write(c.CONFIG / "SPEC.json", specification)
    c.write(c.CONFIG / "UNITS.json",
            [dict(name=f"{fold}_F_seed{seed}", fold=fold, seed=seed, arm="F",
                  max_successful_updates=4000) for seed in c.SEEDS for fold in c.FOLDS])


def stage_initializers():
    manifest = c.read(c.REPORT / "BENCHMARK_SOURCE_AUTHENTICATION.json")
    historical = c.path_setting("PCSA_V4_BENCHMARK")
    for entry in manifest["original_initializers"]:
        source = historical / entry["relative"]
        if c.sha(source) != entry["sha256"]:
            raise ValueError("Historical untrained initializer digest differs")
        target = c.PRIVATE / "initializations" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
        if c.sha(target) != entry["sha256"]:
            raise ValueError("Staged initializer digest differs")


def accept(fold, device):
    folder = c.PRIVATE / "data" / fold
    with np.load(folder / "val.npz", allow_pickle=False) as data:
        eligible = np.flatnonzero(data["physical_mask"].reshape(len(data["ids"]), -1).any(1))
        if not len(eligible):
            raise ValueError(f"No supported source-validation battery for finite qualification: {fold}")
        rows = eligible[:2]
        x = io.inputs(data, rows, device)
    checked = []
    for seed in c.SEEDS:
        model, identity = initialized_model(dict(arm="F", seed=seed))
        assert torch.count_nonzero(model.physical_adapter.weight) == 0
        assert torch.count_nonzero(model.fusion.weight) == 0
        assert torch.count_nonzero(model.fusion.bias) == 0
        model.eval().to(device)
        with torch.no_grad():
            for cutoff in (40, 60, 80, 100):
                modified = {name: tensor.clone() for name, tensor in x.items()}
                for name in ("raw", "reference", "physical_features"):
                    modified[name][:, cutoff:] = float("nan")
                y = model(**x, cutoff=cutoff)
                changed = model(**modified, cutoff=cutoff)
                for name in ("anchor", "queries"):
                    assert torch.equal(y[name], changed[name]) and torch.isfinite(y[name]).all()
            model.physical_adapter.weight.fill_(.01)
            model.fusion.weight[:, 64:].fill_(.01)
            no_support = torch.zeros_like(x["physical_mask"])
            residual = model._physical_tokens(x["physical_features"], no_support, x["point_mask"])
            assert torch.count_nonzero(residual) == 0
            baseline = model(**dict(x, physical_mask=no_support))
            cv = x["point_mask"] & ~x["physical_mask"]
            if cv.any():
                raw = x["raw"].clone()
                raw[cv] += .3
                modified = model(**dict(x, raw=raw, physical_mask=no_support))
                assert not torch.equal(modified["queries"], baseline["queries"])
            changed = {name: tensor.clone() for name, tensor in x.items()}
            for name in ("raw", "reference", "physical_features"):
                changed[name][:, 40:] = float("nan")
            active = model(**x, cutoff=40)
            altered = model(**changed, cutoff=40)
            assert torch.equal(active["queries"], altered["queries"])
        checked.append(dict(seed=seed, initial_state_sha256=identity["initial_state_sha256"],
                            cutoffs=[40, 60, 80, 100], zero_initial_adapter=True,
                            zero_empty_support=True, R_path_nonphysical_support_checked=bool(cv.any())))
    return checked


def prepare(device):
    if (c.REPORT / "EXPERIMENT_LOCK.json").exists():
        return c.verify_lock()
    stage_initializers()
    roles, acceptance = {}, {}
    for fold in c.FOLDS:
        for role in ("train", "val"):
            roles[f"{fold}/{role}"] = io.prepare_role(fold, role)
            print("SOURCE_ROLE_READY", fold, role, flush=True)
        acceptance[fold] = accept(fold, device)
    c.write(c.REPORT / "SOURCE_ACCEPTANCE.json", dict(status="PASS", folds=acceptance,
            optimizer_updates=0, target_label_decodes=0, device=device))
    inherited = c.path_setting("PCSA_V4_ORIGINAL") / "research/sr111_physical_view_v1/report/EXPERIMENT_LOCK.json"
    historical = c.read(inherited)["code_sha256"]
    paths = set(historical)
    paths.update(path.relative_to(c.ROOT).as_posix() for path in
                 (c.ROOT / "scripts" / c.TAG).glob("*.py")
                 if path.stem in {"common", "io", "model", "prepare", "train", "run"})
    paths.add("scripts/sr111_physical_value_v3/train.py")
    paths.update(path.relative_to(c.ROOT).as_posix() for path in
        (c.CONFIG / "SPEC.json", c.CONFIG / "UNITS.json",
         c.REPORT / "BENCHMARK_SOURCE_AUTHENTICATION.json", c.REPORT / "SOURCE_ACCEPTANCE.json"))
    code = {name: c.sha(c.ROOT / name) for name in sorted(paths)}
    if any(code[name] != value for name, value in historical.items()):
        raise ValueError("V1 inherited implementation bytes changed")
    lock = dict(status="SOURCE_EXECUTION_FROZEN", units=c.units(), maximum_successful_updates=120000,
                code_sha256=code, source_roles=roles, source_acceptance_folds=len(acceptance),
                initializations={str(seed): initialized_model(dict(arm="F", seed=seed))[1]
                                 for seed in c.SEEDS})
    c.write(c.REPORT / "EXPERIMENT_LOCK.json", lock)
    print("EXECUTION_LOCK_READY", c.sha(c.REPORT / "EXPERIMENT_LOCK.json"), flush=True)
    return c.verify_lock()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    register() if args.register else prepare(args.device)
