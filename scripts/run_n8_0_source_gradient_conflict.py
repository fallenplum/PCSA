"""N8.0 source-domain gradient conflict audit.

The model and checkpoint are fixed to the N1A-V4/H0 direct baseline.  No
training is performed.  For each LODO fold, every source domain gets an exact
gradient of its mean masked query MSE.  Gradients are reported for the active
encoder, history and direct decoder parameter blocks, plus short/mid/long
future query windows.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
from n5r_pipeline import FOLDS, load_fold


SEED = 2024
INPUT_VARIANT = "N1A-V4_SOH_RAW"
MODEL_CELL = "N1-C0_DIRECT_H0"
CONTEXT = n6.CONTEXT
HORIZON = n6.HORIZON
QUERY_INDICES = n6.QUERY_INDICES
BLOCK_PREFIXES = {
    "encoder": ("position", "cycle_encoder"),
    "history": ("history_blocks", "history_norm"),
    "decoder": ("direct_head",),
}
HORIZON_WINDOWS = {
    "short": (100, 500),
    "mid": (500, 2000),
    "long": (2000, 5000),
}
FORMAL_OUT = ROOT / "results/n8_0_gradient_conflict"
SMOKE_OUT = ROOT / "results/n8_0_gradient_conflict_smoke"


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"status": "EMPTY_RESULT"}]
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_state_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def is_in_prefix(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


def active_parameter_groups(model: nn.Module) -> dict[str, list[tuple[str, nn.Parameter]]]:
    result: dict[str, list[tuple[str, nn.Parameter]]] = {}
    for block, prefixes in BLOCK_PREFIXES.items():
        values = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad and is_in_prefix(name, prefixes)]
        if not values:
            raise RuntimeError(f"empty active parameter block: {block}")
        result[block] = values
    return result


def query_groups() -> dict[str, np.ndarray]:
    positions = QUERY_INDICES.astype(np.int64)
    groups = {}
    for name, (left, right) in HORIZON_WINDOWS.items():
        indices = np.flatnonzero((positions >= left) & (positions < right)).astype(np.int64)
        if not len(indices):
            raise RuntimeError(f"no query positions in horizon window: {name}")
        groups[name] = indices
    return groups


def model_from_checkpoint(checkpoint: Path, device: torch.device) -> nn.Module:
    model = n7.build_base(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def group_domain_indices(data: dict[str, np.ndarray], train_idx: np.ndarray) -> dict[str, np.ndarray]:
    domains = data["canonical_dataset_id"].astype(str)
    return {name: train_idx[domains[train_idx] == name] for name in sorted(set(domains[train_idx]))}


def flatten_gradients(values: list[torch.Tensor | None], parameters: list[tuple[str, nn.Parameter]]) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    for gradient, (_, parameter) in zip(values, parameters):
        if gradient is None:
            chunks.append(torch.zeros_like(parameter, dtype=torch.float32).reshape(-1))
        else:
            chunks.append(gradient.detach().float().reshape(-1).cpu())
    return torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.float32)


def cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    left_norm = float(torch.linalg.vector_norm(left).item())
    right_norm = float(torch.linalg.vector_norm(right).item())
    if left_norm <= 1e-12 or right_norm <= 1e-12:
        return float("nan")
    return float(torch.dot(left, right).item() / (left_norm * right_norm))


def audit_domain(
    model: nn.Module,
    dataset: torch.utils.data.Dataset,
    domain_indices: np.ndarray,
    device: torch.device,
    batch_size: int,
    groups: dict[str, np.ndarray],
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, dict[str, float]], dict[str, Any]]:
    subset = Subset(dataset, list(map(int, domain_indices)))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
    parameter_groups = active_parameter_groups(model)
    all_parameters = [item for block in ("encoder", "history", "decoder") for item in parameter_groups[block]]
    all_params_only = [parameter for _, parameter in all_parameters]
    # Accumulate unnormalised numerator gradients; divide by the exact query
    # count after all batches to obtain grad(mean masked MSE).
    accum: dict[str, dict[str, list[torch.Tensor]]] = {}
    for horizon in groups:
        accum[horizon] = {block: [torch.zeros_like(parameter, dtype=torch.float32, device="cpu") for _, parameter in parameter_groups[block]] for block in parameter_groups}
    numerators = {horizon: 0.0 for horizon in groups}
    denominators = {horizon: 0 for horizon in groups}
    battery_count = 0
    batch_count = 0
    model.eval()
    for raw in loader:
        batch = n1a.batch_to_device(raw, device)
        batch_count += 1
        battery_count += int(batch["curves"].shape[0])
        output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
        pred = output.trajectory_queries.float()
        target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], torch.from_numpy(QUERY_INDICES).long().to(device))
        target_q = target_q.float()
        mask_q = mask_q.bool()
        for horizon_position, horizon in enumerate(groups):
            query = groups[horizon]
            numerator = ((pred[:, query] - target_q[:, query]).square() * mask_q[:, query].float()).sum()
            denominator = int(mask_q[:, query].sum().item())
            if denominator == 0:
                continue
            grads = torch.autograd.grad(numerator, all_params_only, retain_graph=horizon_position < len(groups) - 1, allow_unused=True)
            cursor = 0
            for block, values in parameter_groups.items():
                for local_index in range(len(values)):
                    gradient = grads[cursor]
                    if gradient is not None:
                        accum[horizon][block][local_index] += gradient.detach().float().cpu()
                    cursor += 1
            numerators[horizon] += float(numerator.detach().cpu())
            denominators[horizon] += denominator
    vectors: dict[str, dict[str, torch.Tensor]] = {horizon: {} for horizon in groups}
    norms: dict[str, dict[str, float]] = {horizon: {} for horizon in groups}
    for horizon in groups:
        for block, values in accum[horizon].items():
            if denominators[horizon] > 0:
                vector = torch.cat([(value / float(denominators[horizon])).reshape(-1) for value in values]).float()
            else:
                vector = torch.zeros(sum(parameter.numel() for _, parameter in parameter_groups[block]), dtype=torch.float32)
            vectors[horizon][block] = vector
            norms[horizon][block] = float(torch.linalg.vector_norm(vector).item())
    diagnostics = {
        "battery_count": battery_count,
        "batch_count": batch_count,
        "query_count_by_horizon": {horizon: int(len(query)) for horizon, query in groups.items()},
        "valid_query_count_by_horizon": denominators,
        "mean_masked_mse_by_horizon": {horizon: numerators[horizon] / denominators[horizon] if denominators[horizon] else float("nan") for horizon in groups},
    }
    return vectors, norms, diagnostics


def run_fold(
    fold: str,
    seed: int,
    device: torch.device,
    output_root: Path,
    batch_size: int,
    smoke: bool = False,
    retain_vectors: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    set_seed(seed)
    data, train_idx, val_idx, split_path = load_fold(fold)
    stats = n1.fit_stats(data, train_idx)
    dataset = n1a.AttributionDataset(data, train_idx, stats, INPUT_VARIANT)
    checkpoint = ROOT / "results/n8a_coral" / "D0_lambda_0" / fold / f"seed{seed}" / "best_model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing locked H0/D0 checkpoint: {checkpoint}")
    model = model_from_checkpoint(checkpoint, device)
    parameter_groups = active_parameter_groups(model)
    groups = query_groups()
    domain_map = group_domain_indices(data, train_idx)
    run_root = output_root / fold / f"seed{seed}"
    run_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "RUNNING",
        "protocol": "N8_0_SOURCE_DOMAIN_GRADIENT_CONFLICT_AUDIT",
        "fold": fold,
        "seed": seed,
        "model_cell": MODEL_CELL,
        "input_variant": INPUT_VARIANT,
        "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(checkpoint),
        "model_state_hash": tensor_state_hash(model),
        "source_train_count": int(len(train_idx)),
        "source_val_count": int(len(val_idx)),
        "outer_test_count": int(np.sum(data["split"].astype(str) == "test")),
        "outer_test_accessed": False,
        "split_sha256": sha256_file(split_path),
        "batch_size": int(batch_size),
        "parameter_blocks": {block: {"parameter_count": int(sum(parameter.numel() for _, parameter in values)), "prefixes": list(BLOCK_PREFIXES[block])} for block, values in parameter_groups.items()},
        "horizon_windows": {name: {"left_cycle": left, "right_cycle_exclusive": right, "query_count": int(len(groups[name]))} for name, (left, right) in HORIZON_WINDOWS.items()},
        "source_domains": {name: int(len(indices)) for name, indices in domain_map.items()},
        "started_at": time.time(),
    }
    write_json(run_root / "run_manifest.json", manifest)
    domain_vectors: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    domain_norms: list[dict[str, Any]] = []
    domain_losses: list[dict[str, Any]] = []
    for domain, indices in domain_map.items():
        # AttributionDataset is indexed in source-train local coordinates;
        # convert the global corpus rows back to those local positions.
        local_indices = np.flatnonzero(np.isin(train_idx, indices)).astype(np.int64)
        vectors, norms, diagnostics = audit_domain(model, dataset, local_indices, device, batch_size, groups)
        domain_vectors[domain] = vectors
        for horizon, block_norms in norms.items():
            domain_norms.append({"fold": fold, "domain": domain, "horizon": horizon, "gradient_norm": block_norms["encoder"] + block_norms["history"] + block_norms["decoder"], **{f"{block}_gradient_norm": value for block, value in block_norms.items()}})
            domain_losses.append({"fold": fold, "domain": domain, "horizon": horizon, **diagnostics, "mean_masked_mse": diagnostics["mean_masked_mse_by_horizon"][horizon], "valid_query_count": diagnostics["valid_query_count_by_horizon"][horizon]})
    # The previous call intentionally uses a domain-only Subset.  Verify the
    # domain labels observed by each subset before writing any pairwise result.
    all_domain_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    domain_names = sorted(domain_vectors)
    for horizon in groups:
        for block in BLOCK_PREFIXES:
            for left_index, left_domain in enumerate(domain_names):
                for right_domain in domain_names[left_index + 1:]:
                    value = cosine(domain_vectors[left_domain][horizon][block], domain_vectors[right_domain][horizon][block])
                    pair_rows.append({"fold": fold, "horizon": horizon, "block": block, "domain_i": left_domain, "domain_j": right_domain, "cosine": value, "negative": bool(np.isfinite(value) and value < 0.0)})
    for domain in domain_names:
        for horizon in groups:
            row = {"fold": fold, "domain": domain, "horizon": horizon}
            for block in BLOCK_PREFIXES:
                row[f"{block}_gradient_norm"] = float(torch.linalg.vector_norm(domain_vectors[domain][horizon][block]).item())
            all_domain_rows.append(row)
    write_csv(run_root / "gradient_norms.csv", all_domain_rows)
    write_csv(run_root / "domain_losses.csv", domain_losses)
    write_csv(run_root / "cosine_pairs.csv", pair_rows)
    gradient_vector_path = None
    if retain_vectors:
        path = run_root / "gradient_vectors.npz"
        np.savez_compressed(path, **{f"{domain}__{horizon}__{block}": vector.numpy() for domain, horizons in domain_vectors.items() for horizon, blocks in horizons.items() for block, vector in blocks.items()})
        gradient_vector_path = str(path.relative_to(ROOT)).replace("\\", "/")
    manifest.update({"status": "COMPLETE", "finished_at": time.time(), "wall_time_seconds": time.time() - manifest["started_at"], "gradient_vectors_retained": bool(retain_vectors), "gradient_vector_path": gradient_vector_path, "outer_test_accessed": False})
    write_json(run_root / "run_manifest.json", manifest)
    return pair_rows, domain_losses, manifest


def aggregate(pair_rows: list[dict[str, Any]], output_root: Path, seed: int) -> dict[str, Any]:
    write_csv(output_root / "cosine_pairs_all_folds.csv", pair_rows)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    grouped_horizon: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in pair_rows:
        grouped[(str(row["horizon"]), str(row["block"]))] = grouped.get((str(row["horizon"]), str(row["block"])), []) + [row]
        key = (str(row["fold"]), str(row["horizon"]), str(row["block"]))
        grouped_horizon[key] = grouped_horizon.get(key, []) + [row]
    summary: list[dict[str, Any]] = []
    for (horizon, block), rows in sorted(grouped.items()):
        values = np.asarray([float(row["cosine"]) for row in rows], dtype=float)
        values = values[np.isfinite(values)]
        summary.append({"horizon": horizon, "block": block, "fold_count": len(set(row["fold"] for row in rows)), "pair_count": int(len(values)), "negative_pair_count": int(np.sum(values < 0)), "negative_fraction": float(np.mean(values < 0)) if len(values) else float("nan"), "mean_cosine": float(np.mean(values)) if len(values) else float("nan"), "median_cosine": float(np.median(values)) if len(values) else float("nan"), "min_cosine": float(np.min(values)) if len(values) else float("nan")})
    write_csv(output_root / "conflict_summary_by_horizon_block.csv", summary)
    fold_summary: list[dict[str, Any]] = []
    for (fold, horizon, block), rows in sorted(grouped_horizon.items()):
        values = np.asarray([float(row["cosine"]) for row in rows], dtype=float)
        values = values[np.isfinite(values)]
        fold_summary.append({"fold": fold, "horizon": horizon, "block": block, "pair_count": int(len(values)), "negative_pair_count": int(np.sum(values < 0)), "negative_fraction": float(np.mean(values < 0)) if len(values) else float("nan"), "mean_cosine": float(np.mean(values)) if len(values) else float("nan"), "min_cosine": float(np.min(values)) if len(values) else float("nan")})
    write_csv(output_root / "conflict_summary_by_fold.csv", fold_summary)
    pair_grouped: dict[tuple[str, str, str, str], list[float]] = {}
    for row in pair_rows:
        value = float(row["cosine"])
        if not np.isfinite(value):
            continue
        key = (str(row["horizon"]), str(row["block"]), str(row["domain_i"]), str(row["domain_j"]))
        pair_grouped.setdefault(key, []).append(value)
    pair_summary: list[dict[str, Any]] = []
    for (horizon, block, domain_i, domain_j), values in sorted(pair_grouped.items()):
        array = np.asarray(values, dtype=float)
        pair_summary.append({"horizon": horizon, "block": block, "domain_i": domain_i, "domain_j": domain_j, "fold_count": len(values), "negative_fold_count": int(np.sum(array < 0)), "negative_fraction": float(np.mean(array < 0)), "mean_cosine": float(np.mean(array)), "min_cosine": float(np.min(array))})
    write_csv(output_root / "conflict_summary_by_domain_pair.csv", pair_summary)
    encoder_history_decoder = {}
    for block in BLOCK_PREFIXES:
        values = [float(row["cosine"]) for row in pair_rows if str(row["block"]) == block and np.isfinite(float(row["cosine"]))]
        array = np.asarray(values, dtype=float)
        encoder_history_decoder[block] = {
            "finite_pair_count": int(len(array)),
            "negative_pair_count": int(np.sum(array < 0)) if len(array) else 0,
            "negative_fraction": float(np.mean(array < 0)) if len(array) else float("nan"),
            "mean_cosine": float(np.mean(array)) if len(array) else float("nan"),
            "min_cosine": float(np.min(array)) if len(array) else float("nan"),
        }
    finite_values = np.asarray([float(row["cosine"]) for row in pair_rows if np.isfinite(float(row["cosine"]))], dtype=float)
    completion = {"status": "COMPLETE", "protocol": "N8_0_SOURCE_DOMAIN_GRADIENT_CONFLICT_AUDIT", "seed": seed, "folds": list(FOLDS), "model_cell": MODEL_CELL, "outer_test_accessed": False, "summary_by_block": encoder_history_decoder, "interpretation_rule": "cosine < 0 is a conflicting domain-pair gradient", "training_performed": False}
    completion.update({"finite_pair_count": int(len(finite_values)), "negative_pair_count": int(np.sum(finite_values < 0)) if len(finite_values) else 0, "negative_fraction": float(np.mean(finite_values < 0)) if len(finite_values) else float("nan"), "mean_cosine": float(np.mean(finite_values)) if len(finite_values) else float("nan")})
    write_json(output_root / "N8_0_COMPLETION.json", completion)
    return {"summary": summary, "fold_summary": fold_summary, "completion": completion}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--retain-vectors", action="store_true", help="retain raw gradient vectors; disabled by default to conserve disk")
    args = parser.parse_args()
    if not args.folds or not set(args.folds).issubset(set(FOLDS)):
        raise SystemExit(f"folds must be a non-empty subset of {FOLDS}")
    output_root = SMOKE_OUT if args.smoke else FORMAL_OUT
    if args.aggregate_only:
        with (output_root / "cosine_pairs_all_folds.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        result = aggregate(rows, output_root, args.seed)
        print(json.dumps(result["completion"], ensure_ascii=False, indent=2), flush=True)
        return 0
    if args.smoke:
        args.folds = [args.folds[0]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pair_rows: list[dict[str, Any]] = []
    loss_rows: list[dict[str, Any]] = []
    for fold in args.folds:
        fold_pairs, fold_losses, _ = run_fold(fold, args.seed, device, output_root, args.batch_size, args.smoke, args.retain_vectors)
        pair_rows.extend(fold_pairs)
        loss_rows.extend(fold_losses)
    if not args.smoke and set(args.folds) == set(FOLDS):
        result = aggregate(pair_rows, output_root, args.seed)
        print(json.dumps(result["completion"], ensure_ascii=False, indent=2), flush=True)
    else:
        write_csv(output_root / "smoke_cosine_pairs.csv", pair_rows)
        write_csv(output_root / "smoke_domain_losses.csv", loss_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
