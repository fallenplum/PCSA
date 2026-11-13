"""Finite original-budget training, atomic gradient replay and sealed evaluation."""
import argparse
from copy import deepcopy
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
import torch

from . import data
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.signal_only_4lodo_epo import metrics
from scripts.signal_only_4lodo_epo.train import rng_state, restore_rng, seed_training
from scripts.signal_only_4lodo_epo.model import parameter_hash


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def save_array(path, **value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **value)
    os.replace(temporary, path)


def tensor_pack(pack, device):
    keys = ("raw", "point_mask", "reference", "features", "target_encoded", "loss_mask",
            "anchor_label_encoded", "anchor_capacity_state", "capacity_state")
    return {key: torch.as_tensor(np.array(pack[key], copy=True), device=device) for key in keys}


def inputs(tensors, index):
    return {key: tensors[key][index] for key in ("raw", "point_mask", "reference", "features")}


@torch.no_grad()
def predict(model, tensors, microbatch=8):
    model.eval()
    values, anchors = [], []
    start = time.perf_counter()
    for left in range(0, len(tensors["raw"]), microbatch):
        output = model(**inputs(tensors, slice(left, left+microbatch)))
        values.append(output["queries"].cpu().numpy().astype(np.float64))
        anchors.append(output["anchor"].cpu().numpy().astype(np.float64))
    queries, anchor = np.concatenate(values), np.concatenate(anchors)
    if not np.isfinite(queries).all() or not np.isfinite(anchor).all():
        raise RuntimeError("NONFINITE_PREDICTION")
    return dict(queries=queries, learned_anchor=anchor,
                prediction=metrics.dense_from_queries(queries),
                inference_seconds=np.asarray(time.perf_counter()-start))


def loss(output, target, mask, anchor, anchor_mask, query_denominator, anchor_denominator):
    return fair.batch_losses(output, target, mask, anchor, anchor_mask,
                             query_denominator, anchor_denominator)[0]


def soft_constraint(output):
    increase = output["queries"][:, 1:] - output["queries"][:, :-1]
    return increase.clamp_min(0.).square().sum() / max(increase.numel(), 1)


def gradient_report(model):
    groups = {}
    for name, parameter in model.named_parameters():
        group = name.split(".")[0]
        row = groups.setdefault(group, dict(parameters=0, missing_gradient_parameters=0,
                                            finite=True, squared_norm=0., nonzero_parameters=0))
        row["parameters"] += parameter.numel()
        if parameter.grad is None:
            row["missing_gradient_parameters"] += parameter.numel()
        else:
            row["finite"] &= bool(torch.isfinite(parameter.grad).all())
            row["squared_norm"] += float(parameter.grad.detach().double().square().sum())
            row["nonzero_parameters"] += int((parameter.grad != 0).sum())
    for row in groups.values():
        row["norm"] = row.pop("squared_norm") ** .5
    projection = model.local.mixer.in_proj.weight.grad
    groups["local_projection_slices"] = {
        name: dict(status="MISSING" if projection is None else "PRESENT",
                   norm=None if projection is None else float(projection[a:b].norm()))
        for name, a, b in (("z",0,64),("x",64,128),("B",128,132),("C",132,136),("delta",136,140))}
    return groups


def initialize_environment():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def initializer(binding, seed):
    row = binding["initializers"][str(seed)]
    path = Path(binding["existing_root"]) / row["relative_path"]
    assert data.sha(path) == row["sha256"], "AUTHENTICATED_UNTRAINED_ARCHIVE_SHA"
    return path


def authenticate(binding, spec_path):
    lock = data.read(binding["execution_lock"])
    assert data.sha(spec_path) == lock["spec_sha256"]
    root = Path(binding["runtime_root"])
    amendment_path=root/"INITIALIZATION_RESTORE_AMENDMENT.json"
    amendment=data.read(amendment_path) if amendment_path.exists() else None
    if amendment is not None:
        assert amendment["base_execution_lock_sha256"]==data.sha(binding["execution_lock"])
    for relative, digest in lock["code_sha256"].items():
        if amendment is not None and relative in amendment["code_override_sha256"]:
            digest=amendment["code_override_sha256"][relative]
        assert data.sha(root / relative) == digest, ("FROZEN_CODE_CHANGED", relative)
    return data.sha(binding["execution_lock"])


def restore_registered_initialization(binding,model,metadata,arm,seed):
    lock=data.read(binding["execution_lock"])
    expected=lock["initializations"][arm+"/"+str(seed)]["initial_state_sha256"]
    constructor_hash=parameter_hash(model)
    metadata["runtime_constructor_state_sha256"]=constructor_hash
    if constructor_hash!=expected:
        root=Path(binding["runtime_root"])
        amendment=data.read(root/"INITIALIZATION_RESTORE_AMENDMENT.json")
        entry=amendment["registered_initialization_archives"][arm+"/"+str(seed)]
        archive=root/entry["relative_path"]
        assert data.sha(archive)==entry["archive_sha256"]
        saved=torch.load(archive,map_location="cpu",weights_only=True)
        assert saved["untrained"] is True and saved["arm"]==arm and saved["seed"]==seed
        model.load_state_dict(saved["model"],strict=True)
    metadata["initial_state_sha256"]=parameter_hash(model)
    metadata["registered_full_initialization_restored"]=constructor_hash!=expected
    assert metadata["initial_state_sha256"]==expected
    return metadata


def fit(binding, spec, spec_path, unit, device):
    from .model import build
    invocation_began = time.perf_counter()
    initialize_environment()
    lock_sha = authenticate(binding, spec_path)
    assert_registered_unit(binding, spec, unit)
    private, public = Path(binding["private_root"]), Path(binding["public_root"])
    root = private / "fits" / unit["name"]
    receipt_path = public / "fits" / (unit["name"]+".json")
    if receipt_path.exists():
        receipt = data.read(receipt_path)
        assert receipt["status"] == "DONE_WITH_EVIDENCE" and receipt["lock_sha256"] == lock_sha
        assert data.sha(root/"selected.pt") == receipt["selected_checkpoint_sha256"]
        for filename, key in (("last.pt","resume_checkpoint_sha256"),
                              ("source_validation.npz","validation_archive_sha256"),
                              ("history.json","history_sha256"),("updates.jsonl","updates_sha256")):
            assert data.sha(root/filename) == receipt[key], ("DONE_RECEIPT_ARTIFACT_SHA",filename)
        return receipt
    root.mkdir(parents=True, exist_ok=True)
    train = data.load(binding, unit["context"], unit["fold"], "train")
    val = data.load(binding, unit["context"], unit["fold"], "val")
    original_train = train
    train, negative_train = data.negative_features(train, original_train, unit["arm"])
    val, negative_val = data.negative_features(val, original_train, unit["arm"])
    tt, vt = tensor_pack(train, device), tensor_pack(val, device)
    model, metadata = build(unit["arm"], unit["seed"], initializer(binding, unit["seed"]))
    metadata=restore_registered_initialization(binding,model,metadata,unit["arm"],unit["seed"])
    execution_lock = data.read(binding["execution_lock"])
    assert metadata["initial_state_sha256"] == execution_lock["initializations"][unit["arm"]+"/"+str(unit["seed"])]["initial_state_sha256"]
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01,
                                 betas=(.9,.999), eps=1e-8)
    seed_training(unit["seed"])
    state = dict(update=0, attempt=0, epoch=1, cursor=0, samples=0,
                 auxiliary_samples=0, best_score=float("inf"), best_update=None,
                 stale=0, last_validated=0, history=[], training_seconds=0.,
                 validation_seconds=0., gradient_diagnostics=[], recovered_updates=0)

    def checkpoint(path):
        save(path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
             rng=rng_state(), state=deepcopy(state), unit=unit, lock_sha256=lock_sha,
             initial_state_sha256=metadata["initial_state_sha256"]))

    if (root/"last.pt").exists():
        previous = torch.load(root/"last.pt", map_location=device, weights_only=False)
        assert previous["unit"] == unit and previous["lock_sha256"] == lock_sha
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        restore_rng(previous["rng"])
        state = previous["state"]
        recovered = 0
        steps = {}
        if (root/"updates.jsonl").exists():
            for line in (root/"updates.jsonl").read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                steps[row["update"]] = row
        for path in sorted((root/"journal").glob("*.pt")):
            journal = torch.load(path, map_location="cpu", weights_only=False)
            steps[journal["record"]["update"]] = journal["record"]
            if journal["next_state"]["update"] <= state["update"]:
                continue
            assert journal["previous_update"] == state["update"]
            named = list(model.named_parameters())
            assert [n for n,p in named] == [n for n,g in journal["gradients"]]
            for (_, parameter), (_, gradient) in zip(named, journal["gradients"]):
                parameter.grad = None if gradient is None else gradient.to(device)
            optimizer.step()
            restore_rng(journal["rng_after_forward"])
            state = journal["next_state"]
            recovered += 1
        state["recovered_updates"] += recovered
        assert set(steps) == set(range(1,state["update"]+1)), "RECOVERED_UPDATE_LEDGER_GAP"
        temporary_log = root/"updates.jsonl.tmp"
        temporary_log.write_text("".join(json.dumps(steps[i])+"\n" for i in sorted(steps)),encoding="utf-8")
        temporary_log.replace(root/"updates.jsonl")
        data.write(root/"RECOVERY.json", dict(logical_gradient_replays=recovered,
                   new_label_reads_for_replay=0, new_forward_for_replay=0))
    else:
        assert not (root/"BEGIN.json").exists(), "MISSING_RECOVERY_STATE"
        data.write(root/"BEGIN.json", dict(unit=unit, lock_sha256=lock_sha, build=metadata,
                   initialization_restore_amendment_sha256=data.sha(Path(binding["runtime_root"])/"INITIALIZATION_RESTORE_AMENDMENT.json"),
                   negative_train=negative_train, negative_val=negative_val,
                   target_accessed=False, environment=dict(python=platform.python_version(),
                   torch=torch.__version__, cuda=torch.version.cuda, platform=platform.system(),
                   gpu=torch.cuda.get_device_name() if device.startswith("cuda") else None)))
        checkpoint(root/"last.pt")
    query_index = torch.as_tensor(data.QUERY - 1, device=device)
    future_truth = tt["target_encoded"][:, query_index]
    future_mask = tt["loss_mask"][:, query_index]
    main_anchor_mask = tt["anchor_capacity_state"] == 1
    cfg = fair.configuration("B0-FAIR")
    started = time.perf_counter()
    while True:
        if state["update"] > state["last_validated"] and state["update"] % 100 == 0:
            tic = time.perf_counter()
            output = predict(model, vt)
            aggregate, _ = metrics.score(output["prediction"], val["target_encoded"], val["score_mask"], val["domains"], val["ids"])
            value = aggregate["full"]["point_MAPE"]
            state["best_score"], state["best_update"], state["stale"], improved = fair.update_selection(
                value, state["update"], state["best_score"], state["best_update"], state["stale"], cfg)
            state["last_validated"] = state["update"]
            state["validation_seconds"] += time.perf_counter()-tic
            state["history"].append(dict(update=state["update"], source_validation=aggregate,
                selected=improved, stale=state["stale"], sample_presentations=state["samples"]))
            data.write(root/"history.json", state["history"])
            if improved:
                checkpoint(root/"selected.pt")
                save_array(root/"source_validation.npz", **output, ids=val["ids"], domains=val["domains"],
                           target_encoded=val["target_encoded"], score_mask=val["score_mask"])
            checkpoint(root/"last.pt")
            for path in (root/"journal").glob("*.pt"):
                if int(path.stem) <= state["update"]:
                    path.unlink()
            data.write(public/"progress"/(unit["name"]+".json"), dict(status="SOURCE_TRAINING", unit=unit,
                successful_updates=state["update"], selected_update=state["best_update"],
                best_source_MAPE=state["best_score"], elapsed_seconds=time.perf_counter()-started))
            print("VALIDATION", unit["name"], state["update"], value, state["best_update"], flush=True)
        if state["update"] >= 4000 or (state["update"] > 1500 and state["stale"] >= 10):
            break
        tic = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        order = fair.epoch_order(len(train["ids"]), unit["seed"], state["epoch"])
        batch_np = order[state["cursor"]:state["cursor"]+32]
        batch = torch.as_tensor(batch_np, device=device)
        query_denominator = int(future_mask[batch].sum())
        anchor_denominator = int(main_anchor_mask[batch].sum())
        auxiliary_cutoff = (40, 60, 80)[state["update"] % 3]
        auxiliary_anchor_mask = tt["capacity_state"][:, auxiliary_cutoff-1] == 1
        auxiliary_denominator = int(auxiliary_anchor_mask[batch].sum())
        detached_loss = 0.
        for left in range(0, len(batch), 8):
            ix = batch[left:left+8]
            inp = inputs(tt, ix)
            output = model(**inp)
            primary = loss(output, future_truth[ix], future_mask[ix], tt["anchor_label_encoded"][ix],
                           main_anchor_mask[ix], query_denominator, anchor_denominator)
            auxiliary = model(**inp, cutoff=auxiliary_cutoff)
            additional = loss(auxiliary, future_truth[ix], future_mask[ix],
                tt["target_encoded"][ix, auxiliary_cutoff-1], auxiliary_anchor_mask[ix],
                query_denominator, auxiliary_denominator)
            objective = primary + .25*additional
            if unit["arm"].startswith("F"):
                weight = spec["P3"]["F1_soft_monotonic_weight"] * len(ix)/len(batch)
                objective = objective + weight*(soft_constraint(output)+.25*soft_constraint(auxiliary))
            if not bool(torch.isfinite(objective)):
                raise RuntimeError("NONFINITE_TRAINING_LOSS")
            objective.backward()
            detached_loss += float(objective.detach())
        if not fair.finite_gradients(model):
            raise RuntimeError("NONFINITE_FP32_GRADIENT")
        if state["update"] in (0,1,9) or (state["update"]+1)%100 == 0:
            state["gradient_diagnostics"].append(dict(update=state["update"]+1, groups=gradient_report(model)))
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        if not np.isfinite(norm):
            raise RuntimeError("NONFINITE_CLIP_NORM")
        next_state = deepcopy(state)
        next_state["update"] += 1
        next_state["attempt"] += 1
        next_state["samples"] += len(batch)
        next_state["auxiliary_samples"] += len(batch)
        next_state["cursor"] += len(batch)
        if next_state["cursor"] == len(train["ids"]):
            next_state["epoch"] += 1
            next_state["cursor"] = 0
        next_state["training_seconds"] += time.perf_counter()-tic
        record = dict(update=next_state["update"], samples=len(batch), auxiliary_cutoff=auxiliary_cutoff,
            query_denominator=query_denominator, anchor_denominator=anchor_denominator,
            auxiliary_anchor_denominator=auxiliary_denominator, objective=detached_loss, gradient_norm=norm,
            batch_sha256=hashlib.sha256(batch_np.astype(np.int64).tobytes()).hexdigest())
        gradients = [(name, None if p.grad is None else p.grad.detach().cpu().clone())
                     for name,p in model.named_parameters()]
        journal_path = root/"journal"/f"{next_state['update']:07}.pt"
        save(journal_path, dict(previous_update=state["update"], next_state=next_state,
             gradients=gradients, rng_after_forward=rng_state(), record=record))
        optimizer.step()
        state = next_state
        with (root/"updates.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record)+"\n")
    selected = torch.load(root/"selected.pt", map_location="cpu", weights_only=False)
    assert selected["state"]["update"] == state["best_update"]
    receipt = dict(status="DONE_WITH_EVIDENCE", unit=unit, lock_sha256=lock_sha, build=metadata,
        successful_updates=state["update"], selected_update=state["best_update"],
        selected_checkpoint_sha256=data.sha(root/"selected.pt"),
        resume_checkpoint_sha256=data.sha(root/"last.pt"),
        validation_archive_sha256=data.sha(root/"source_validation.npz"),
        history_sha256=data.sha(root/"history.json"), updates_sha256=data.sha(root/"updates.jsonl"),
        sample_presentations=state["samples"], auxiliary_input_presentations=state["auxiliary_samples"],
        training_seconds=state["training_seconds"], validation_seconds=state["validation_seconds"],
        wall_seconds_this_invocation=time.perf_counter()-invocation_began,
        training_timer_scope="forward_backward_clip;optimizer_and_journal_are_in_invocation_wall_time",
        invocation_wall_scope="data_authentication_loading_constructor_training_validation_and_checkpoint_IO",
        initialization_restore_amendment_sha256=data.sha(Path(binding["runtime_root"])/"INITIALIZATION_RESTORE_AMENDMENT.json"),
        recovered_logical_updates=state["recovered_updates"], target_used_for_selection=False,
        gradient_diagnostics=state["gradient_diagnostics"],
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if device.startswith("cuda") else None,
        peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved() if device.startswith("cuda") else None,
        selected_source_validation=next(row["source_validation"] for row in state["history"] if row["update"]==state["best_update"]))
    data.write(receipt_path, receipt)
    print("COMPLETE", unit["name"], state["update"], flush=True)
    del model, optimizer, tt, vt, train, val
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return receipt


def evaluate(binding, spec_path, unit, role, device):
    from .model import build
    initialize_environment()
    lock_sha = authenticate(binding, spec_path)
    spec=data.read(spec_path)
    assert_registered_unit(binding,spec,unit)
    assert role in ("val","inner","test")
    private, public = Path(binding["private_root"]), Path(binding["public_root"])
    target = role == "test"
    if target:
        seal = data.read(public/"ALL_SOURCE_SELECTIONS_SEALED.json")
        assert seal["status"] == "DONE_WITH_EVIDENCE" and seal["lock_sha256"] == lock_sha
        assert len(seal["new_source_selections"]) == 108
        for row in seal["new_source_selections"]:
            assert data.sha(public/"fits"/(row["name"]+".json")) == row["fit_receipt_sha256"]
            assert data.sha(private/"fits"/row["name"]/"selected.pt") == row["selected_checkpoint_sha256"]
        assert data.sha(public/"P2_SOURCE_SEALED.json") == seal["P2_source_seal_sha256"]
    pack = data.load(binding, unit["context"], unit["fold"], role, target_allowed=target)
    train = data.load(binding, unit["context"], unit["fold"], "train") if unit["arm"] in ("N1","N2") else pack
    pack, donor = data.negative_features(pack, train, unit["arm"])
    model, _ = build(unit["arm"], unit["seed"], initializer(binding, unit["seed"]))
    selected_path = private/"fits"/unit["name"]/"selected.pt"
    saved = torch.load(selected_path, map_location="cpu", weights_only=False)
    assert saved["unit"] == unit and saved["lock_sha256"] == lock_sha
    model.load_state_dict(saved["model"], strict=True)
    model.to(device)
    output = predict(model, tensor_pack(pack,device))
    aggregates, cells = metrics.score(output["prediction"], pack["target_encoded"], pack["score_mask"], pack["domains"], pack["ids"])
    directory = private/"evaluations"/unit["name"]
    directory.mkdir(parents=True,exist_ok=True)
    save_array(directory/(role+".npz"), **output, ids=pack["ids"], domains=pack["domains"],
               target_encoded=pack["target_encoded"], score_mask=pack["score_mask"],
               anchor_label_encoded=pack["anchor_label_encoded"], anchor_capacity_state=pack["anchor_capacity_state"])
    data.write(directory/(role+"_cells.json"), cells)
    receipt = dict(status="DONE_WITH_EVIDENCE", unit=unit, role=role, aggregate=aggregates,
        selected_checkpoint_sha256=data.sha(selected_path), selected_update=saved["state"]["update"],
        prediction_archive_sha256=data.sha(directory/(role+".npz")),
        per_cell_metrics_sha256=data.sha(directory/(role+"_cells.json")),
        donor_intervention=donor, new_training_updates=0, target_used_for_selection=False,
        lock_sha256=lock_sha)
    data.write(public/"evaluations"/(unit["name"]+"__"+role+".json"),receipt)
    return receipt


def assert_registered_unit(binding,spec,unit):
    units=spec["development_units"]+spec["fixed_confirmation_units"]
    if unit in units:
        return
    path=Path(binding["public_root"])/"P3_CANDIDATE_LOCK.json"
    if path.exists():
        candidate=data.read(path)
        assert candidate["source_only"] is True and candidate["selected_arm"] in spec["P3_confirmation"]["candidates"]
        assert unit in candidate["confirmation_units"]
        return
    raise AssertionError("UNREGISTERED_TRAINING_OR_EVALUATION_UNIT")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "fit", "evaluate"])
    parser.add_argument("--binding", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--unit")
    parser.add_argument("--role", default="inner")
    parser.add_argument("--device", default="cuda")
    args=parser.parse_args()
    binding, spec = data.read(args.binding), data.read(args.spec)
    unit=json.loads(args.unit) if args.unit else None
    try:
        if args.mode=="prepare":
            data.prepare(args.binding,args.spec)
        elif args.mode=="fit":
            fit(binding,spec,args.spec,unit,args.device)
        else:
            evaluate(binding,args.spec,unit,args.role,args.device)
    except BaseException as error:
        if unit:
            path=Path(binding["public_root"])/"failures"/(unit["name"]+"__"+args.mode+".json")
            data.write(path,dict(status="FAILED_RETAINED",unit=unit,mode=args.mode,
                       exception_type=type(error).__name__, message=str(error), traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
