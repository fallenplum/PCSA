"""Diagnose masked state, forecast dependence and voltage components without refitting."""
import argparse
import csv
from collections import defaultdict

import numpy as np
import torch

from .data import FOLDS, PRIVATE, PUBLIC, RESEARCH, array_sha, read, sha, write
from .fit import WINDOWS, runtime_hashes, spec, units
from .model import INPUTS, PhysicalNet
from .observations import KNOTS


def load_inputs(device):
    """Combine byte-verified Linux features with the identical local physical arrays."""
    expected = read(PRIVATE / "ARRAY_IDENTITIES.json")
    replay = PRIVATE / "FEATURES_REPLAY.npz"
    inputs = {}
    with np.load(PRIVATE / "OBSERVATIONS.npz", allow_pickle=False) as local, np.load(
        replay, allow_pickle=False
    ) as server:
        for name, digest in expected.items():
            value = server[name] if name in server else local[name]
            if array_sha(value) != digest:
                raise RuntimeError(f"Input array differs from Linux replay: {name}")
            if name == "ids":
                ids = value.tolist()
            elif (
                name in INPUTS or name == "gt_voltage"
                or (name.split("/")[0] in ("full", "evaluation_blocks")
                    and name.split("/")[-1] in (*INPUTS, "voltage_mask"))
            ):
                inputs[name] = torch.from_numpy(value).to(device)
    if len(ids) != len(set(ids)) or len(ids) != sum(FOLDS.values()):
        raise ValueError("Input identities do not match the frozen cell count")
    return ids, inputs, len(expected)


def batch_input(store, view, idx):
    return {name: store[name if name in store else f"{view}/{name}"][idx] for name in INPUTS}


def forward_history_probe(model, full_inputs, queries, replacement=None, tied=False, voltage=False):
    """Replace only the history GRU inputs, leaving local forward and all weights intact."""
    captured = {}

    def before_history(_, args):
        state = args[0]
        captured["state"] = state
        if replacement is None:
            return None
        damage, gamma = replacement
        changed = state.clone()
        changed[..., 0] = damage
        if tied:
            changed[..., 1] = gamma[:, None] * damage
        return (changed,)

    handle = model.history.register_forward_pre_hook(before_history)
    try:
        output = model(full_inputs, queries, voltage=voltage)
    finally:
        handle.remove()
    return output, captured["state"]


def reference_voltage(inputs, potential, coordinate):
    """Evaluate the frozen piecewise-linear reference potential."""
    start = inputs["ref_q"][..., 0][:, None, :, None]
    span = (inputs["ref_q"][..., -1] - inputs["ref_q"][..., 0])[:, None, :, None]
    index = ((coordinate - start) * (KNOTS - 1) / span.clamp_min(1e-8)).clamp(0, KNOTS - 1)
    lo = index.floor().long().clamp_max(KNOTS - 2)
    curve = potential[:, None].expand(-1, coordinate.shape[1], -1, -1)
    return torch.lerp(curve.gather(-1, lo), curve.gather(-1, lo + 1), index - lo)


def voltage_components(inputs, output, history):
    potential = output["reference_potential"]
    q0 = inputs["q"]
    q_d = q0 / (1 - output["damage"][..., None, None])
    ref = reference_voltage(inputs, potential, q0)
    stretched = reference_voltage(inputs, potential, q_d)
    shifted = reference_voltage(inputs, potential, output["charge_coordinate"])
    r0 = history[..., -2, None, None]
    current = inputs["current"]
    film = -current * output["film"][..., None, None]
    terms = {
        "reference_baseline": ref,
        "base_ohmic": -current * r0,
        "film": film,
        "polarization": -output["polarization"],
        "charge_offset": shifted - stretched,
        "charge_stretch": stretched - ref,
    }
    residual = (sum(terms.values()) - output["voltage"]).abs()
    torch.testing.assert_close(sum(terms.values()), output["voltage"], rtol=0, atol=2e-6)
    return terms, float(residual.max())


def matrix(tensor):
    return tensor.detach().cpu().numpy()


def state_rows(meta, full, masked, full_inputs, masked_inputs):
    # All cells, including those lacking a supported held-out voltage block.
    same_ref = matrix(full_inputs["ref_idx"] == masked_inputs["ref_idx"])
    damage_change = matrix(masked["damage"] - full["damage"])
    film_change = matrix(masked["film"] - full["film"]) * 1e3
    gamma_change = matrix(masked["gamma"] - full["gamma"]) * 1e3
    for j, row in enumerate(meta):
        yield dict(row, reference_slot_equal=int(same_ref[j]),
                   full_d100=float(full["damage"][j, -1]), masked_d100=float(masked["damage"][j, -1]),
                   masked_minus_full_d100=float(damage_change[j, -1]),
                   abs_d100_delta=float(abs(damage_change[j, -1])),
                   mean_abs_d_history_delta=float(np.abs(damage_change[j]).mean()),
                   full_film100_mOhm=float(full["film"][j, -1] * 1e3),
                   masked_film100_mOhm=float(masked["film"][j, -1] * 1e3),
                   abs_film100_delta_mOhm=float(abs(film_change[j, -1])),
                   abs_gamma_delta_mOhm=float(abs(gamma_change[j])))


def history_rows(meta, original, changed, label, queries, d_delta):
    anchor_change = matrix(changed["anchor"] - original["anchor"])
    future_delta = matrix(changed["soh"] - original["soh"])
    change_delta = future_delta - anchor_change[:, None]
    relative_delta = matrix(changed["soh"] / changed["anchor"][:, None]
                            - original["soh"] / original["anchor"][:, None])
    d_delta = matrix(d_delta)
    for window, (left, right) in WINDOWS.items():
        take = (queries >= left) & (queries <= right)
        for j, row in enumerate(meta):
            yield dict(row, operation=label, window=window, queries=int(take.sum()),
                       history_d100_delta=float(d_delta[j]),
                       anchor_delta=float(anchor_change[j]), abs_anchor_delta=float(abs(anchor_change[j])),
                       mean_abs_forecast_delta=float(np.abs(future_delta[j, take]).mean()),
                       mean_abs_change_from_anchor_delta=float(np.abs(change_delta[j, take]).mean()),
                       mean_abs_fraction_of_anchor_delta=float(np.abs(relative_delta[j, take]).mean()),
                       mean_signed_forecast_delta=float(future_delta[j, take].mean()))


def component_rows(meta, view, output, terms, measured, support):
    error = output["voltage"] - measured
    quantities = {"prior_voltage_MAE_mV": error.abs()}
    for name, delta in terms.items():
        quantities[f"{name}_signed_mV"] = delta
        if name != "reference_baseline":
            quantities[f"{name}_abs_mV"] = delta.abs()
            quantities[f"remove_{name}_MAE_delta_mV"] = (error - delta).abs() - error.abs()
    x = torch.stack(tuple(quantities.values()))
    phase_masks = {"both": support, "charge": support.clone(), "discharge": support.clone()}
    phase_masks["charge"][:, :, 1] = False
    phase_masks["discharge"][:, :, 0] = False
    for phase, mask in phase_masks.items():
        count = matrix(mask.flatten(1).sum(-1))
        means = matrix(torch.where(mask[None], x, 0.0).flatten(2).sum(-1)) * 1e3
        for j, row in enumerate(meta):
            if count[j]:
                yield dict(row, view=view, phase=phase, points=int(count[j]), **{
                    key: float(means[i, j] / count[j]) for i, key in enumerate(quantities)
                })


def dump_csv(path, rows):
    names = list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, dimensions, exclude=()):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[name] for name in dimensions)
        groups[key].append(row)
    for dims, records in groups.items():
        by_cell = defaultdict(list)
        for row in records:
            by_cell[row["cell"]].append(row)
        summary = dict(zip(dimensions, dims), batteries=len(by_cell), battery_seed_rows=len(records))
        if "points" in records[0]:
            summary["voltage_points_including_seed_reuse"] = sum(row["points"] for row in records)
        ignored = set(dimensions) | {"model", "fold", "cell", "seed", "points"} | set(exclude)
        for name in records[0].keys() - ignored:
            cell_means = np.asarray([np.mean([row[name] for row in part]) for part in by_cell.values()])
            summary[name] = float(cell_means.mean())
            if name.startswith(("abs_d100", "abs_anchor", "mean_abs_forecast")):
                summary[f"{name}_median"] = float(np.median(cell_means))
                summary[f"{name}_p90"] = float(np.quantile(cell_means, .9))
        yield dict(sorted(summary.items()))


@torch.inference_mode()
def run(device):
    source_seal = RESEARCH / "SOURCE_SELECTIONS_SEALED.json"
    seal = read(source_seal)
    lock = RESEARCH / "SOURCE_EXECUTION_LOCK.json"
    if seal["source_lock_sha256"] != sha(lock) or read(lock)["code"] != runtime_hashes():
        raise RuntimeError("Locked training implementation or source selection differs")
    ids, store, checks = load_inputs(device)
    binding = read(PRIVATE / "BINDING_PRIVATE.json")
    if binding["domain_counts"] != FOLDS or set(binding["cells"]) != set(ids):
        raise ValueError("Frozen domain membership differs")
    positions = {fold: [j for j, name in enumerate(ids) if binding["cells"][name]["domain"] == fold]
                 for fold in FOLDS}
    if any(len(positions[f]) != FOLDS[f] for f in FOLDS):
        raise ValueError("Frozen domain count differs")
    queries_np = np.asarray(spec()["queries"])
    queries = torch.as_tensor(queries_np, device=device, dtype=torch.float32)
    state, impacts, components = [], [], []
    max_reconstruction, max_forecast_replay = 0., 0.
    for unit in units():
        name, arm, fold = (unit[key] for key in ("name", "arm", "fold"))
        receipt = PUBLIC / "fits" / f"{name}.json"
        path = PRIVATE / "fits" / name / "selected.pt"
        receipt_sha = sha(receipt)
        fit = read(receipt)
        if (receipt_sha != seal["fit_receipts"][name] or sha(path) != fit["checkpoint_sha256"]
            or fit["unit"] != unit):
            raise ValueError(f"Selected unit differs: {name}")
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if checkpoint["unit"] != unit or checkpoint["lock"] != sha(lock):
            raise ValueError(f"Checkpoint metadata differs: {name}")
        model = PhysicalNet(arm).to(device).eval()
        model.load_state_dict(checkpoint["model"], strict=True)
        with np.load(PRIVATE / "evaluations" / f"{name}.npz", allow_pickle=False) as previous:
            original_predictions = dict(zip(previous["ids"].tolist(), previous["queries"]))
        tied = arm != "P-Uncoupled"
        for idx in torch.as_tensor(positions[fold], device=device).split(16):
            subset = [ids[j] for j in idx.cpu().tolist()]
            meta = [dict(model=arm, fold=fold, seed=unit["seed"], cell=cell) for cell in subset]
            full_x = batch_input(store, "full", idx)
            masked_x = batch_input(store, "evaluation_blocks", idx)
            full, full_history = forward_history_probe(model, full_x, queries, voltage=True)
            masked, masked_history = forward_history_probe(model, masked_x, queries, voltage=True)
            repeat = np.stack([original_predictions[cell] for cell in subset])
            predicted = matrix(full["soh"])
            np.testing.assert_allclose(predicted, repeat, rtol=1e-5, atol=5e-6)
            max_forecast_replay = max(max_forecast_replay, float(np.abs(predicted - repeat).max()))
            state.extend(state_rows(meta, full, masked, full_x, masked_x))
            d_full, d_mask = full["damage"], masked["damage"]
            d_change = d_mask[:, -1] - d_full[:, -1]
            operations = [
                ("full_to_masked_observations", masked, d_change),
                ("masked_d_only", forward_history_probe(model, full_x, queries,
                  (d_mask, full["gamma"]))[0], d_change),
                ("zero_d_with_tied_film" if tied else "zero_d_independent_film",
                 forward_history_probe(model, full_x, queries,
                  (torch.zeros_like(d_full), full["gamma"]), tied)[0], -d_full[:, -1]),
            ]
            if tied:
                operations.append(("masked_d_with_tied_film", forward_history_probe(model, full_x, queries,
                                   (d_mask, full["gamma"]), True)[0], d_change))
            for label, prediction, change in operations:
                impacts.extend(history_rows(meta, full, prediction, label, queries_np, change))
            held = store["evaluation_blocks/voltage_mask"][idx]
            for label, inputs, out, observed in (
                ("full", full_x, full, full_history), ("masked", masked_x, masked, masked_history)
            ):
                parts, residual = voltage_components(inputs, out, observed)
                max_reconstruction = max(max_reconstruction, residual)
                components.extend(component_rows(meta, label, out, parts, store["gt_voltage"][idx], held))
        print("CHECKPOINT_DIAGNOSTICS", name, len(positions[fold]), flush=True)
    if len(state) != sum(FOLDS.values()) * len(spec()["seeds"]) * 3:
        raise ValueError("Incomplete battery-by-seed diagnostic coverage")
    tables = {}
    for name, rows, axes in (
        ("STATE_DIAGNOSTICS", state, ()),
        ("HISTORY_INTERVENTION", impacts, ("operation", "window", "queries")),
        ("VOLTAGE_COMPONENTS", components, ("view", "phase")),
    ):
        path = PUBLIC / f"CHECKPOINT_{name}.csv"
        by_fold_and_seed = list(aggregate(rows, ("model", "fold", "seed", *axes)))
        by_fold = list(aggregate(rows, ("model", "fold", *axes)))
        pooled = list(aggregate(rows, ("model", *axes)))
        dump_csv(path, by_fold_and_seed + by_fold + pooled)
        dump_csv(PRIVATE / f"CHECKPOINT_{name}_PRIVATE.csv", rows)
        tables[path.name] = sha(path)
    write(RESEARCH / "CHECKPOINT_DIAGNOSTICS_RECEIPT.json", {
        "status": "COMPLETE",
        "source_seal_sha256": sha(source_seal),
        "selected_checkpoints_verified": len(units()),
        "inputs_verified_arrays": checks,
        "trained_updates": 0,
        "target_SOH_labels_read": 0,
        "battery_seed_rows": len(state),
        "max_forecast_replay_abs_SOH": max_forecast_replay,
        "max_voltage_component_reconstruction_abs_V": max_reconstruction,
        "voltage_support": "same registered evaluation block for both views; full view contains these voltage inputs",
        "voltage_terms": "exact decomposition under fixed fitted reference potential; charge offset evaluated after stretch",
        "history_replacement": "all d history slots replaced before GRU; paired full/held-block data; gamma from full view",
        "uncoupled_film": "independent film channel held constant in isolated d substitutions",
        "forecast_horizons": "fixed query-grid response; no longitudinal label or future-support read",
        "tables": tables,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(torch.device(args.device))
