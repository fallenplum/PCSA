"""Compare separate task gradients at the 36 sealed v1 source checkpoints."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import uuid

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREVIOUS_ROOT = ROOT.parent / "_sr111_physical_observable_record100_v1"
PUBLIC = ROOT / "results/sr111_fusion_attribution_v2"
PRIVATE = ROOT / ".cache/sr111_fusion_attribution_v2/source_gradient_diagnostics"
OLD_PRIVATE = Path(".cache/sr111_physical_view_v1")
OLD_REPORT = Path("research/sr111_physical_view_v1/report")
OLD_PUBLIC = Path("results/sr111_physical_view_v1")
OLD_LOCK_HASH = "15593f25bc00b3520897b8a8bf43b82812005ef745c7bcb225859813c6959fee"
OLD_SEAL_HASH = "14821a9cbd87e55e7c14dd6585e688f120167512934f8b9b2ebd1971b2d6dc12"
SELECTION_PREFIX = "sr111-fusion-attribution-v2-sourcegrad|"
DIAGNOSTIC_ARMS = ("O_D", "F_D", "R_D")
AUXILIARY_CUTOFFS = (40, 60, 80)
GROUP_PREFIXES = {
    "frontend_local": ("frontend.", "local.", "cycle_projection.", "fusion."),
    "cross_record_stack": ("condition_blocks.", "condition_norm."),
    "physical_adapter": ("physical_adapter.",),
}
FIELDS = (
    "ids", "query_records", "raw", "point_mask", "reference", "physical_features",
    "physical_mask", "target_encoded", "loss_mask", "anchor_label_encoded",
    "anchor_capacity_state", "capacity_state", "diagnostic_target", "diagnostic_mask",
)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")
    temp.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def require_digest(path, expected, identity):
    actual = sha(path)
    if actual != expected:
        raise RuntimeError(f"{identity} SHA-256 mismatch")
    return actual


def original_modules(previous, lock):
    # An isolated partial checkout can import the authenticated historical sources
    # from its sibling worktree without moving/copying any source arrays.
    import scripts
    if str(previous / "scripts") not in scripts.__path__:
        scripts.__path__.append(str(previous / "scripts"))
    if str(previous) not in sys.path:
        sys.path.append(str(previous))
    from scripts.sr111_physical_view_v1 import io, losses, model
    from scripts.signal_only_4lodo_epo.model import parameter_hash

    identities = {}
    for module in (io, losses, model, sys.modules[parameter_hash.__module__],
                   sys.modules[losses.batch_losses.__module__]):
        relative = module.__name__.replace(".", "/") + ".py"
        identities[relative] = require_digest(Path(module.__file__), lock["code_sha256"][relative], relative)
    return io, losses, model, parameter_hash, identities


def original_bindings(previous):
    lock_path = previous / OLD_REPORT / "EXPERIMENT_LOCK.json"
    seal_path = previous / OLD_REPORT / "SOURCE_SELECTIONS_SEALED.json"
    require_digest(lock_path, OLD_LOCK_HASH, "v1 experiment lock")
    require_digest(seal_path, OLD_SEAL_HASH, "v1 source selection seal")
    lock, seal = read(lock_path), read(seal_path)
    units = [unit for unit in lock["units"] if unit["arm"] in DIAGNOSTIC_ARMS]
    if (seal["status"] != "ALL_72_SOURCE_SELECTIONS_SEALED" or seal["lock_sha256"] != OLD_LOCK_HASH
            or len(units) != 36 or len({unit["name"] for unit in units}) != 36):
        raise RuntimeError("Expected 36 diagnostic units in the original sealed matrix")
    return lock, seal, units


def source_batch(previous, fold, lock):
    relative = OLD_PRIVATE / "data" / fold / "val.npz"
    archive_sha = require_digest(previous / relative, lock["artifact_sha256"][relative.as_posix()],
                                 f"{fold} source-validation inputs")
    with np.load(previous / relative, allow_pickle=False) as archive:
        ids = archive["ids"].astype(str)
        if len(set(ids.tolist())) != len(ids):
            raise RuntimeError(f"Duplicate battery identifiers in {fold} source validation")
        hashes = [hashlib.sha256((SELECTION_PREFIX + name).encode()).hexdigest() for name in ids]
        take = sorted(range(len(ids)), key=lambda index: hashes[index])[:32]
        pack = {key: archive[key][take] for key in FIELDS if key != "query_records"}
        pack["query_records"] = archive["query_records"]
    expected_queries = np.linspace(101, 5000, 128).round().astype(np.int64)
    if not np.array_equal(pack["query_records"], expected_queries):
        raise RuntimeError(f"{fold} source-validation query identity mismatch")
    if not take:
        raise RuntimeError(f"{fold} source-validation batch is empty")
    batch_sha = hashlib.sha256("\n".join(pack["ids"].astype(str)).encode()).hexdigest()
    return pack, dict(source_validation_pack_sha256=archive_sha, source_validation_cells=len(ids),
                      batch_cells=len(take), ordered_batch_ids_sha256=batch_sha)


def load_network(previous, unit, lock, seal, model, parameter_hash, device):
    name = unit["name"]
    receipt_path = previous / OLD_PUBLIC / "fits" / (name + ".json")
    receipt_sha = require_digest(receipt_path, seal["fit_receipt_sha256"][name], f"{name} fit receipt")
    receipt = read(receipt_path)
    if (receipt["status"] != "COMPLETE" or receipt["lock_sha256"] != OLD_LOCK_HASH
            or receipt["unit"] != unit or not receipt["source_only"] or receipt["target_label_reads"] != 0):
        raise RuntimeError(f"{name} has an invalid source-selected receipt")
    selected = previous / OLD_PRIVATE / "fits" / name / "selected.pt"
    selected_sha = require_digest(selected, receipt["selected_checkpoint_sha256"], f"{name} checkpoint")
    checkpoint = torch.load(selected, map_location="cpu", weights_only=False)
    if (checkpoint["unit"] != unit or checkpoint["lock_sha256"] != OLD_LOCK_HASH
            or checkpoint["state"]["update"] != receipt["selected_update"]):
        raise RuntimeError(f"{name} checkpoint metadata does not match its receipt")
    seed = unit["seed"]
    relative = OLD_PRIVATE / "initializations" / f"PM16_seed{seed}.pt"
    require_digest(previous / relative, lock["artifact_sha256"][relative.as_posix()], "PM16 initializer")
    initializer = torch.load(previous / relative, map_location="cpu", weights_only=True)
    if initializer["seed"] != seed or initializer["arm"] != "PM16" or not initializer["untrained"]:
        raise RuntimeError("Expected the original untrained PM16 initializer")
    network, _ = model.build(unit["arm"], seed, base_state=initializer["model"])
    expected = lock["initializations"][f"{unit['arm']}/{seed}"]
    if isinstance(expected, dict):
        expected = expected["initial_state_sha256"]
    if parameter_hash(network) != expected or checkpoint["initial_state_sha256"] != expected:
        raise RuntimeError(f"{name} initializer mismatch")
    network.load_state_dict(checkpoint["model"], strict=True)
    network = network.to(device).eval()
    if any(parameter.dtype != torch.float32 for parameter in network.parameters()):
        raise RuntimeError("FP32 checkpoint parameters required")
    return network, dict(checkpoint_sha256=selected_sha, fit_receipt_sha256=receipt_sha,
                         selected_update=receipt["selected_update"])


def grouped_parameters(network):
    grouped = defaultdict(list)
    excluded_prefixes = ("condition_pool.", "generator_f.", "state_projection.",
                         "anchor_head.", "decoder.", "diagnostic_head.")
    for name, parameter in network.named_parameters():
        groups = [group for group, prefixes in GROUP_PREFIXES.items() if name.startswith(prefixes)]
        if len(groups) > 1 or (not groups and not name.startswith(excluded_prefixes)):
            raise RuntimeError(f"Unclassified shared/exclusive parameter {name}")
        if groups:
            grouped[groups[0]].append((name, parameter))
    if (not grouped["frontend_local"] or not grouped["cross_record_stack"]
            or bool(grouped["physical_adapter"]) != hasattr(network, "physical_adapter")):
        raise RuntimeError("Expected complete, disjoint shared parameter groups")
    return [entry for group in GROUP_PREFIXES for entry in grouped[group]], grouped


def tensor_pack(pack, start, end, device):
    index = slice(start, end)

    def tensor(values):
        return torch.as_tensor(np.ascontiguousarray(values[index]), device=device)

    queries = np.asarray(pack["query_records"], dtype=np.int64) - 1
    query_target = pack["target_encoded"][:, queries]
    query_mask = pack["loss_mask"][:, queries]
    active_anchor = {100: pack["anchor_capacity_state"] == 1}
    active_anchor.update({key: pack["capacity_state"][:, key - 1] == 1 for key in AUXILIARY_CUTOFFS})
    anchor_target = {100: pack["anchor_label_encoded"]}
    anchor_target.update({key: pack["target_encoded"][:, key - 1] for key in AUXILIARY_CUTOFFS})
    denominator = {key: int(value.sum()) for key, value in active_anchor.items()}
    return dict(query_target=tensor(query_target), query_mask=tensor(query_mask),
                query_denominator=int(query_mask.sum()), anchor_denominators=denominator,
                anchor_target={key: tensor(value) for key, value in anchor_target.items()},
                anchor_mask={key: tensor(value) for key, value in active_anchor.items()},
                diagnostic_target=tensor(pack["diagnostic_target"]).float(),
                diagnostic_mask=tensor(pack["diagnostic_mask"]).bool(),
                diagnostic_denominator=int(pack["diagnostic_mask"].any(axis=(1, 2, 3, 4)).sum()))


def accumulate(loss, parameters, destination, counter, *, retain_graph=False):
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("Nonfinite probe objective")
    counter["autograd_calls"] += 1
    calculated = torch.autograd.grad(loss, parameters, allow_unused=True, retain_graph=retain_graph)
    for gradient, total in zip(calculated, destination):
        if gradient is not None:
            total.add_(gradient.detach())


def probe(network, pack, io, losses, device, microbatch, counter):
    named, groups = grouped_parameters(network)
    parameters = [parameter for _, parameter in named]
    main_gradients = [torch.zeros_like(parameter) for parameter in parameters]
    diagnostic_gradients = [torch.zeros_like(parameter) for parameter in parameters]
    contributions = defaultdict(float)
    for start in range(0, len(pack["ids"]), microbatch):
        end = min(start + microbatch, len(pack["ids"]))
        inputs = io.inputs(pack, slice(start, end), device)
        batch = tensor_pack(pack, start, end, device)
        with torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
            for cutoff in (100, *AUXILIARY_CUTOFFS):
                counter["forward_calls"] += 1
                output = network(**inputs, cutoff=cutoff)
                term, _, _ = losses.batch_losses(
                    output, batch["query_target"], batch["query_mask"], batch["anchor_target"][cutoff],
                    batch["anchor_mask"][cutoff], batch["query_denominator"],
                    batch["anchor_denominators"][cutoff])
                weight = 1. if cutoff == 100 else losses.AUXILIARY_WEIGHT / len(AUXILIARY_CUTOFFS)
                contributions[f"loss_K{cutoff}"] += float(term.detach())
                accumulate(weight * term, parameters, main_gradients, counter, retain_graph=cutoff == 100)
                if cutoff == 100:
                    diagnostic = losses.DIAGNOSTIC_WEIGHT * losses.diagnostic_huber(
                        output["diagnostic"], batch["diagnostic_target"], batch["diagnostic_mask"],
                        batch["diagnostic_denominator"])
                    contributions["diagnostic_weighted_loss"] += float(diagnostic.detach())
                    accumulate(diagnostic, parameters, diagnostic_gradients, counter)
                    del diagnostic
                del output, term

    native = {name: (main.detach().cpu().double().flatten(), diag.detach().cpu().double().flatten())
              for (name, _), main, diag in zip(named, main_gradients, diagnostic_gradients)}
    rows = []
    for group in GROUP_PREFIXES:
        member_names = [name for name, _ in groups[group]]
        row = dict(group=group, applicable=bool(member_names), parameter_count=0, main_norm=None,
                   diagnostic_norm=None, dot_product=None, norm_ratio=None, cosine=None)
        if member_names:
            main = torch.cat([native[name][0] for name in member_names])
            diagnostic = torch.cat([native[name][1] for name in member_names])
            if not bool(torch.isfinite(main).all() and torch.isfinite(diagnostic).all()):
                raise RuntimeError(f"Nonfinite shared task gradients in {group}")
            main_norm = float(torch.linalg.vector_norm(main))
            diag_norm = float(torch.linalg.vector_norm(diagnostic))
            dot = float(torch.dot(main, diagnostic))
            row.update(parameter_count=main.numel(), main_norm=main_norm, diagnostic_norm=diag_norm,
                       dot_product=dot, norm_ratio=diag_norm / (main_norm + 1e-12),
                       cosine=dot / (main_norm * diag_norm) if main_norm and diag_norm else None)
        rows.append(row)
    if any(parameter.grad is not None for parameter in network.parameters()):
        raise RuntimeError("Task probes must leave parameter .grad fields empty")
    contributions["main_probe_loss"] = contributions["loss_K100"] + losses.AUXILIARY_WEIGHT * sum(
        contributions[f"loss_K{cutoff}"] for cutoff in AUXILIARY_CUTOFFS) / len(AUXILIARY_CUTOFFS)
    return rows, dict(contributions), dict(
        query_denominator=batch["query_denominator"],
        **{f"anchor_denominator_K{key}": value for key, value in batch["anchor_denominators"].items()},
        diagnostic_denominator=batch["diagnostic_denominator"]), {
            group: [name for name, _ in groups[group]] for group in GROUP_PREFIXES}


def run_diagnostics(previous_root=DEFAULT_PREVIOUS_ROOT, *, device="cpu", microbatch=4,
                    first_only=False, cpu_threads=2):
    if not 1 <= microbatch <= 8 or cpu_threads < 1:
        raise ValueError("microbatch must be 1..8 and cpu_threads must be at least 1")
    previous = Path(previous_root).resolve(strict=True)
    device = torch.device(device)
    torch.set_num_threads(cpu_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env = dict(system=platform.system(), python=platform.python_version(), torch=str(torch.__version__),
               cpu_threads=cpu_threads, microbatch=microbatch, device=str(device), torch_cuda=torch.version.cuda)
    if device.type == "cuda":
        env["GPU"] = torch.cuda.get_device_name(device)
    lock, seal, units = original_bindings(previous)
    io, losses, model, parameter_hash, code_identities = original_modules(previous, lock)
    if first_only:
        # Run the first registered unit at the same budget and reuse its receipt.
        units = units[:1]
    batches = {}
    output_rows = []
    results = []
    contract = dict(code_sha256=sha(Path(__file__)), old_lock_sha256=OLD_LOCK_HASH,
                    old_seal_sha256=OLD_SEAL_HASH, original_code_identities=code_identities,
                    precision="FP32", model_mode="eval", effective_batch_limit=32,
                    selection_prefix=SELECTION_PREFIX, auxiliary_cutoffs=list(AUXILIARY_CUTOFFS),
                    auxiliary_mean_weight=losses.AUXILIARY_WEIGHT, diagnostic_weight=losses.DIAGNOSTIC_WEIGHT,
                    group_prefixes={key: list(value) for key, value in GROUP_PREFIXES.items()},
                    target_label_reads=0, optimizer_constructions=0, optimizer_updates=0)
    for unit in units:
        fold = unit["fold"]
        if fold not in batches:
            batches[fold] = source_batch(previous, fold, lock)
        pack, batch_binding = batches[fold]
        path = PRIVATE / "units" / (unit["name"] + ".json")
        if path.exists():
            record = read(path)
            if (record["contract"] != contract or record["unit"] != unit or record["batch_binding"] != batch_binding
                    or record["execution_environment"] != env or record["status"] != "COMPLETE"):
                raise RuntimeError(f"Incompatible existing gradient result for {unit['name']}")
            require_digest(previous / OLD_PRIVATE / "fits" / unit["name"] / "selected.pt",
                           record["checkpoint_sha256"], "resumed gradient checkpoint identity")
            print("SHARED_GRADIENT_RESUMED", unit["name"], flush=True)
        else:
            started = time.perf_counter()
            counter = dict(forward_calls=0, autograd_calls=0)
            try:
                network, checkpoint = load_network(previous, unit, lock, seal, model, parameter_hash, device)
                before = parameter_hash(network)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                rows, contributions, denominators, membership = probe(
                    network, pack, io, losses, device, microbatch, counter)
                if before != parameter_hash(network):
                    raise RuntimeError("A diagnostic modified sealed model state")
                expected_chunks = (len(pack["ids"]) + microbatch - 1) // microbatch
                if counter != dict(forward_calls=4 * expected_chunks, autograd_calls=5 * expected_chunks):
                    raise RuntimeError("Task probe forward/autograd count mismatch")
                record = dict(status="COMPLETE", contract=contract,
                              unit=unit, source_role="source_validation", batch_binding=batch_binding,
                              measured_cells=len(pack["ids"]), rows=rows, loss_terms=contributions,
                              denominators=denominators, parameter_group_membership=membership,
                              execution_environment=env, state_preserved=True, weight_state_sha256=before,
                              wall_seconds=time.perf_counter() - started, completed_utc=utc_now(),
                              peak_GPU_allocated_bytes=(torch.cuda.max_memory_allocated(device)
                                                        if device.type == "cuda" else None),
                              **checkpoint, **counter)
                write(path, record)
                del network
                print("SHARED_GRADIENT_COMPLETE", unit["name"], counter["forward_calls"],
                      round(record["wall_seconds"], 3), flush=True)
            except Exception as exc:
                write(PRIVATE / "failed_attempts" / f"{unit['name']}_{uuid.uuid4().hex}.json",
                      dict(unit=unit, error_type=type(exc).__name__, error=str(exc),
                           wall_seconds=time.perf_counter() - started, environment=env,
                           completed_utc=utc_now(), optimizer_updates=0, **counter))
                raise
        results.append(record)
        common = {key: unit[key] for key in ("fold", "arm", "seed")}
        common.update(**batch_binding, **record["denominators"], **record["loss_terms"],
                      checkpoint_sha256=record["checkpoint_sha256"], selected_update=record["selected_update"],
                      forward_calls=record["forward_calls"], autograd_calls=record["autograd_calls"],
                      wall_seconds=record["wall_seconds"], peak_GPU_allocated_bytes=record["peak_GPU_allocated_bytes"])
        output_rows.extend(dict(common, **row) for row in record["rows"])
    if first_only:
        return results[0]

    csv_path = PUBLIC / "SHARED_TASK_GRADIENTS.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: "NA" if value is None else value for key, value in row.items()}
                         for row in output_rows)
    temporary.replace(csv_path)
    summary = []
    for arm in DIAGNOSTIC_ARMS:
        for group in GROUP_PREFIXES:
            rows = [row for row in output_rows if row["arm"] == arm and row["group"] == group]
            cosine = [row["cosine"] for row in rows if row["cosine"] is not None]
            ratios = [row["norm_ratio"] for row in rows if row["norm_ratio"] is not None]
            summary.append(dict(arm=arm, group=group, applicable_units=sum(row["applicable"] for row in rows),
                                evaluated_cosines=len(cosine), negative_cosines=sum(value < 0 for value in cosine),
                                median_cosine=float(np.median(cosine)) if cosine else None,
                                cosine_range=[min(cosine), max(cosine)] if cosine else None,
                                median_norm_ratio=float(np.median(ratios)) if ratios else None,
                                norm_ratio_range=[min(ratios), max(ratios)] if ratios else None))
    failures = [read(path) for path in (PRIVATE / "failed_attempts").glob("*.json")]
    failed_cost = {"attempts": len(failures), **{
        key: sum(row[key] for row in failures) for key in ("wall_seconds", "forward_calls", "autograd_calls")}}
    result = dict(status="COMPLETE", units=len(results), rows=len(output_rows), contract=contract,
                  source_batches={fold: binding for fold, (_, binding) in batches.items()},
                  execution_environment=env, table_sha256=sha(csv_path), summary=summary,
                  parameter_group_membership={arm: next(
                      row["parameter_group_membership"] for row in results if row["unit"]["arm"] == arm)
                      for arm in DIAGNOSTIC_ARMS},
                  failed_attempt_cost=failed_cost, **{
                      key: sum(row[key] for row in results)
                      for key in ("forward_calls", "autograd_calls", "wall_seconds")},
                  interpretation="Selected-checkpoint local alignment on fixed source-validation batches")
    write(PUBLIC / "SHARED_TASK_GRADIENTS_RECEIPT.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-root", type=Path, default=DEFAULT_PREVIOUS_ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--first-only", action="store_true")
    args = parser.parse_args()
    result = run_diagnostics(args.previous_root, device=args.device, microbatch=args.microbatch,
                             first_only=args.first_only, cpu_threads=args.cpu_threads)
    print(result["status"], flush=True)


if __name__ == "__main__":
    main()
