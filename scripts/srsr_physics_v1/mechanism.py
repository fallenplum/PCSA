"""Finite source-validation P2 diagnostics for selected development R0--R4.

Only the four allowed deployment tensors enter the network.  Source labels are
used independently for fixed-model error measurement and gradient diagnostics.
No target role, optimizer, checkpoint selection or new training is implemented.
"""
from __future__ import annotations

import csv
import gc
import hashlib
from collections import defaultdict
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from . import data
from .operator_helpers import conditional_source_association, selection_kernel


RECORDS = (1, 5, 10, 20, 40, 60, 80, 100)
INTERVENTIONS = ("ORIGINAL", "REF_FEATURE_TRAIN_MEAN", "REF_FEATURE_DOMAIN_DONOR",
                 "N_VIEW_TRAIN_MEAN", "N_VIEW_DOMAIN_DONOR", "OPERATION_ABS_I_PLUS1SD")
INPUT_KEYS = ("raw", "point_mask", "reference", "features")
CAPTURE_KEYS = ("delta", "B", "C", "content", "gate", "valid", "kernel",
                "state_sequence", "write", "decay", "state_readout", "skip")


def _csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _finite_mean(values):
    array = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(array)
    return float(array[valid].mean()) if valid.any() else None


def _state_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _tensor_inputs(pack, index, device):
    return {key: torch.as_tensor(np.array(pack[key][index], copy=True), device=device)
            for key in INPUT_KEYS}


def _prefix_conditions(features):
    """Six absolute prefix averages, using the corresponding observation flags."""
    values, valid = features[..., :6], features[..., 6:12] > 0
    numerator = np.where(valid, values, 0.).sum(1, dtype=np.float64)
    denominator = valid.sum(1)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def _training_statistics(train):
    features = np.asarray(train["features"])
    reference = np.asarray(train["reference"])
    mask = np.asarray(train["point_mask"], dtype=bool)
    count = mask.sum(0)
    mean_reference = np.divide(np.where(mask[..., None], reference, 0.).sum(0, dtype=np.float64),
        count[..., None], out=np.zeros(reference.shape[1:], dtype=np.float64), where=count[..., None] > 0)
    means, observed_counts = [], []
    for column in range(6):
        observed = features[..., 18+column] > 0
        values = features[..., 12+column][observed]
        means.append(float(values.astype(np.float64).mean()) if len(values) else 0.)
        observed_counts.append(int(len(values)))
    current_sd = []
    for column in (4, 5):
        values = features[..., column][features[..., column+6] > 0]
        current_sd.append(float(values.astype(np.float64).std()) if len(values) else 0.)
    return dict(reference_mean=mean_reference.astype(np.float32), reference_support=count > 0,
                feature_mean=np.asarray(means, np.float32), feature_counts=observed_counts,
                current_sd=np.asarray(current_sd, np.float32), conditions=_prefix_conditions(features))


def _donor(train, recipient, recipient_index, statistics, family):
    """Nearest same-source compatible source-train donor, fixed ID-hash ties."""
    domain = str(recipient["domains"][recipient_index])
    cell_id = str(recipient["ids"][recipient_index])
    candidates = np.flatnonzero(np.asarray(train["domains"]).astype(str) == domain)
    wanted = (_prefix_conditions(np.asarray(recipient["features"])[recipient_index:recipient_index+1]))[0]
    ranked = []
    for index in candidates:
        donor_id = str(train["ids"][index])
        if donor_id == cell_id:
            continue
        if family == "feature":
            need = np.asarray(recipient["features"][recipient_index, :, 18:24]) > 0
            supported = np.asarray(train["features"][index, :, 18:24]) > 0
        else:
            need = np.asarray(recipient["point_mask"][recipient_index], dtype=bool)
            supported = np.asarray(train["point_mask"][index], dtype=bool)
        if np.any(need & ~supported):
            continue
        condition = statistics["conditions"][index]
        common = np.isfinite(wanted) & np.isfinite(condition)
        if not common.any():
            continue
        distance = float(np.mean((wanted[common] - condition[common])**2))
        ranked.append((distance, hashlib.sha256(donor_id.encode()).hexdigest(), int(index)))
    return min(ranked)[2] if ranked else None


def intervention_inputs(pack, train, statistics, name, arm):
    """Build a fixed intervention without consulting labels or future support."""
    changed = {key: np.array(pack[key], copy=True) for key in INPUT_KEYS}
    eligible = np.ones(len(pack["ids"]), dtype=bool)
    reason = ["DIAGNOSABLE"] * len(eligible)
    donors = [None] * len(eligible)
    if name == "ORIGINAL":
        return changed, eligible, reason, donors
    if arm == "R0" and (name.startswith("REF_FEATURE") or name.startswith("OPERATION")):
        eligible[:] = False
        return changed, eligible, ["EXPECTED_ABSENT_FEATURE_PATH"] * len(eligible), donors
    if name == "REF_FEATURE_TRAIN_MEAN":
        flags = changed["features"][..., 18:24] > 0
        changed["features"][..., 12:18] = np.where(flags, statistics["feature_mean"], 0.)
    elif name == "N_VIEW_TRAIN_MEAN":
        for index, mask in enumerate(changed["point_mask"]):
            if np.any(mask & ~statistics["reference_support"]):
                eligible[index], reason[index] = False, "SOURCE_MEAN_LACKS_REQUIRED_POINT_SUPPORT"
                continue
            changed["reference"][index] = np.where(mask[..., None], statistics["reference_mean"], 0.)
    elif name in ("REF_FEATURE_DOMAIN_DONOR", "N_VIEW_DOMAIN_DONOR"):
        family = "feature" if name.startswith("REF_FEATURE") else "view"
        for index in range(len(eligible)):
            donor = _donor(train, pack, index, statistics, family)
            if donor is None:
                eligible[index], reason[index] = False, "NO_SAME_SOURCE_COMPATIBLE_DONOR"
                continue
            donors[index] = str(train["ids"][donor])
            if family == "feature":
                flags = changed["features"][index, :, 18:24] > 0
                changed["features"][index, :, 12:18] = np.where(flags, train["features"][donor, :, 12:18], 0.)
            else:
                mask = changed["point_mask"][index]
                changed["reference"][index] = np.where(mask[..., None], train["reference"][donor], 0.)
    elif name == "OPERATION_ABS_I_PLUS1SD":
        for phase, column in enumerate((4, 5)):
            flags = changed["features"][..., column+6] > 0
            changed["features"][..., column] += flags * statistics["current_sd"][phase]
    else:
        raise ValueError("UNREGISTERED_P2_INTERVENTION")
    # The original raw view and every legal support bit are immutable.
    assert np.array_equal(changed["raw"], pack["raw"])
    assert np.array_equal(changed["point_mask"], pack["point_mask"])
    if name.startswith("N_VIEW"):
        assert np.array_equal(changed["features"], pack["features"])
    else:
        assert np.array_equal(changed["reference"], pack["reference"])
        permitted = np.zeros(48, bool)
        permitted[12:18] = name.startswith("REF_FEATURE")
        permitted[4:6] = name.startswith("OPERATION")
        assert np.array_equal(changed["features"][..., ~permitted], pack["features"][..., ~permitted])
    return changed, eligible, reason, donors


def _captured_forward(model, inputs, device, microbatch=4):
    predictions, anchors, operators, reconstruction = [], [], defaultdict(list), []
    model.eval()
    model.capture_selection, model.capture_operator_grad = True, False
    with torch.no_grad():
        for left in range(0, len(inputs["raw"]), microbatch):
            tensors = _tensor_inputs(inputs, slice(left, left+microbatch), device)
            output = model(**tensors)
            details = model.selection_details
            count = len(tensors["raw"])
            assert details["valid"].shape[:2] == (count * len(RECORDS) * 2, 15), "CAPTURE_RECORD_ORDER_MISMATCH"
            predictions.append(output["queries"].cpu().numpy())
            anchors.append(output["anchor"].cpu().numpy())
            independent = selection_kernel(details["delta"].double(), details["A"].double(),
                details["B"].double(), details["C"].double(), details["valid"])
            kernel_error = float((independent - details["kernel"].double()).abs().max())
            if kernel_error > 1e-9:
                raise RuntimeError(f"CAPTURED_KERNEL_INDEPENDENT_REPLAY_FAIL {kernel_error}")
            reconstruction.append(float(details["reconstruction_error"]))
            for key in CAPTURE_KEYS:
                value = details[key].detach().cpu().numpy()
                operators[key].append(value.reshape(count, len(RECORDS), 2, *value.shape[1:]))
            operators["A"] = [details["A"].detach().cpu().numpy()]
            operators["D"] = [details["D"].detach().cpu().numpy()]
    result = {key: (pieces[0] if key in ("A", "D") else np.concatenate(pieces))
              for key, pieces in operators.items()}
    result.update(queries=np.concatenate(predictions), anchor=np.concatenate(anchors))
    if not np.isfinite(result["queries"]).all() or not np.isfinite(result["anchor"]).all():
        raise RuntimeError("P2_NONFINITE_PREDICTION")
    result["maximum_state_reconstruction_error"] = np.asarray(max(reconstruction, default=0.))
    return result


def _operator_rows(operators, pack, unit, intervention, eligible):
    rows = []
    for cell, cell_id in enumerate(pack["ids"]):
        for position, record in enumerate(RECORDS):
            for phase in range(2):
                valid = operators["valid"][cell, position, phase].astype(bool)
                for head in range(4):
                    kernel = operators["kernel"][cell, position, phase, head]
                    row = dict(unit=unit["name"], context=unit["context"], arm=unit["arm"],
                        battery_id=str(cell_id), domain=str(pack["domains"][cell]), record=record,
                        phase=phase, head=head, intervention=intervention, valid_patches=int(valid.sum()),
                        diagnosable=bool(eligible[cell]))
                    if valid.any():
                        delta = operators["delta"][cell, position, phase, valid, head]
                        write = operators["write"][cell, position, phase, valid, head]
                        read = operators["state_readout"][cell, position, phase, valid, head]
                        gate = operators["gate"][cell, position, phase].reshape(15, 4, 16)[valid, head]
                        row.update(delta_mean=float(delta.mean()),
                            retention_mean=float(operators["decay"][cell, position, phase, valid, head].mean()),
                            write_norm_mean=float(np.linalg.norm(write.reshape(len(write), -1), axis=-1).mean()),
                            readout_norm_mean=float(np.linalg.norm(read, axis=-1).mean()),
                            gate_norm_mean=float(np.linalg.norm(gate, axis=-1).mean()),
                            B_norm_mean=float(np.linalg.norm(operators["B"][cell, position, phase, valid], axis=-1).mean()),
                            C_norm_mean=float(np.linalg.norm(operators["C"][cell, position, phase, valid], axis=-1).mean()),
                            kernel_frobenius=float(np.linalg.norm(kernel)),
                            negative_kernel_fraction=float((kernel[np.tril(valid[:, None] & valid[None, :])] < 0).mean()))
                    rows.append(row)
    return rows


def _cell_scores(operators, pack):
    from scripts.signal_only_4lodo_epo import metrics
    dense = metrics.dense_from_queries(operators["queries"])
    _, rows = metrics.score(dense, pack["target_encoded"], pack["score_mask"], pack["domains"], pack["ids"])
    return {row["battery_id"]: row for row in rows if row["window"] == "full"}


def _parameter_gradients(model, pack, device):
    """A fixed, hash-first four-cell source batch. No parameter update occurs."""
    from . import runtime
    model.zero_grad(set_to_none=True)
    model.eval()
    model.capture_selection, model.capture_operator_grad = True, True
    count = min(4, len(pack["ids"]))
    inputs = _tensor_inputs(pack, slice(0, count), device)
    output = model(**inputs)
    query_index = data.QUERY-1
    target = torch.as_tensor(np.array(pack["target_encoded"][:count, query_index], copy=True), device=device)
    mask = torch.as_tensor(np.array(pack["loss_mask"][:count, query_index], copy=True), device=device)
    anchor = torch.as_tensor(np.array(pack["anchor_label_encoded"][:count], copy=True), device=device)
    anchor_mask = torch.as_tensor(np.array(pack["anchor_capacity_state"][:count] == 1, copy=True), device=device)
    objective = runtime.loss(output, target, mask, anchor, anchor_mask, int(mask.sum()), int(anchor_mask.sum()))
    if not bool(torch.isfinite(objective)):
        raise RuntimeError("P2_NONFINITE_SOURCE_GRADIENT_OBJECTIVE")
    objective.backward()
    records = []
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        status = "DISCONNECTED_NONE_FAIL" if gradient is None else "NONFINITE_GRADIENT_FAIL"
        norm, nonzero = None, None
        if gradient is not None and bool(torch.isfinite(gradient).all()):
            nonzero = int(torch.count_nonzero(gradient))
            norm = float(gradient.detach().double().norm())
            status = "ACTIVE_NONZERO" if nonzero else "CONNECTED_ZERO"
        records.append(dict(scope="parameter", name=name, status=status, norm=norm,
                            elements=parameter.numel(), nonzero_elements=nonzero))
    projection = model.local.mixer.in_proj.weight.grad
    for name, start, end in (("z",0,64),("x",64,128),("B",128,132),("C",132,136),("delta",136,140)):
        gradient = None if projection is None else projection[start:end]
        finite = gradient is not None and bool(torch.isfinite(gradient).all())
        records.append(dict(scope="projection_slice", name=name,
            status="DISCONNECTED_NONE_FAIL" if gradient is None else ("NONFINITE_GRADIENT_FAIL" if not finite else (
                "ACTIVE_NONZERO" if bool((gradient != 0).any()) else "CONNECTED_ZERO")),
            norm=float(gradient.detach().double().norm()) if finite else None,
            nonzero_elements=None if gradient is None else int(torch.count_nonzero(gradient))))
    full = getattr(model, "selection_full", {})
    capture_index = full.get("capture_indices")
    for name in ("delta", "B", "C", "content", "gate", "mixed", "output"):
        tensor = full.get(name)
        gradient = None if tensor is None else tensor.grad
        if gradient is not None and capture_index is not None:
            gradient = gradient[capture_index]
        status = "DISCONNECTED_NONE_FAIL"
        if gradient is not None:
            status = "NONFINITE_GRADIENT_FAIL" if not bool(torch.isfinite(gradient).all()) else (
                "ACTIVE_NONZERO" if bool((gradient != 0).any()) else "CONNECTED_ZERO")
        records.append(dict(scope="actual_forward_intermediate", name=name, status=status,
            norm=float(gradient.detach().double().norm()) if gradient is not None and bool(torch.isfinite(gradient).all()) else None,
            nonzero_elements=None if gradient is None else int(torch.count_nonzero(gradient))))
    if model.feature_mode == "R0":
        records.append(dict(scope="feature_encoder", name="observable_feature_groups", status="EXPECTED_ABSENT", norm=None))
    model.capture_operator_grad = False
    gradient_digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        gradient_digest.update(name.encode())
        gradient_digest.update(b"None" if parameter.grad is None else parameter.grad.detach().cpu().contiguous().numpy().tobytes())
    return dict(source_cells=count, scalar_loss=float(objective.detach()), legal_query_points=int(mask.sum()),
                legal_anchor_points=int(anchor_mask.sum()), records=records,
                missing_is_zero=False, gradient_failures=sum(row["status"].endswith("FAIL") for row in records),
                gradient_vector_sha256=gradient_digest.hexdigest(), optimizer_updates=0)


def _repeated_gradients(model, pack, device):
    """Hash-first 0:4, then 4:8, then repeat 0:4 with unchanged parameters."""
    first = _parameter_gradients(model, pack, device)
    second = None
    if len(pack["ids"]) > 4:
        later = {key: (value if key == "query_records" else value[4:8]) for key, value in pack.items()}
        second = _parameter_gradients(model, later, device)
    repeated = _parameter_gradients(model, pack, device)
    first_records = {(row["scope"], row["name"]): row for row in first["records"]}
    norm_difference = []
    for row in repeated["records"]:
        original = first_records[(row["scope"], row["name"])]
        if original.get("norm") is not None and row.get("norm") is not None:
            norm_difference.append(abs(original["norm"]-row["norm"]))
    same_vector = first["gradient_vector_sha256"] == repeated["gradient_vector_sha256"]
    attempts = [first, *([second] if second is not None else []), repeated]
    return dict(source_cells=first["source_cells"]+(second["source_cells"] if second else 0),
        source_gradient_presentations=sum(value["source_cells"] for value in attempts),
        batch_rule="source_val_ID_SHA_order_first4_then_next4_then_repeat_first4", attempts=attempts,
        next4_status="EXECUTED" if second else "UNAVAILABLE_FEWER_THAN_FIVE_SOURCE_CELLS",
        repeated_gradient_vector_bitwise_equal=same_vector,
        repeated_norm_maximum_absolute_difference=max(norm_difference,default=None),
        gradient_failures=sum(value["gradient_failures"] for value in attempts)+int(not same_vector),
        failure_count_unit="diagnostic_row_attempts_plus_repeat_mismatch", missing_is_zero=False, optimizer_updates=0)


def _associations(rows, pack, scaler):
    """Cell/phase fixed effects absorb source differences in repeated records."""
    lookup = {str(cell_id): index for index, cell_id in enumerate(pack["ids"])}
    observations = defaultdict(list)
    for row in rows:
        if row["valid_patches"]:
            observations[(row["battery_id"], row["record"], row["phase"])].append(row)
    proxy, conditions, groups, cell_ids, domains = [], [], [], [], []
    operators = defaultdict(list)
    soh_available = []
    for (cell_id, record, phase), heads in observations.items():
        cell, position = lookup[cell_id], record-1
        feature = pack["features"][cell, position]
        if feature[18+phase] <= 0:
            continue
        proxy.append(float(feature[12+phase]) * scaler["scale"][6+phase] + scaler["mean"][6+phase])
        groups.append(f"{cell_id}__phase{phase}")
        cell_ids.append(cell_id)
        domains.append(str(pack["domains"][cell]))
        native_soh = .8+.2*float(pack["target_encoded"][cell, position])
        valid_soh = bool(pack["capacity_state"][cell, position] == 1 and np.isfinite(native_soh))
        soh_available.append(valid_soh)
        condition = [float(feature[4+phase]), float(feature[36+phase])]
        conditions.append([*condition, native_soh if valid_soh else np.nan])
        for key in ("retention_mean", "write_norm_mean", "readout_norm_mean", "kernel_frobenius"):
            operators[key].append(float(np.mean([row[key] for row in heads])))
    summaries = []
    for key, values in operators.items():
        for source in ("ALL_SOURCE", *sorted(set(domains))):
            source_support = np.ones(len(domains), bool) if source == "ALL_SOURCE" else np.asarray(domains) == source
            for use_soh in (False, True):
                nuisance = np.asarray(conditions, np.float64)[source_support]
                nuisance = nuisance if use_soh else nuisance[:, :2]
                names = ["absolute_I_magnitude", "valid_fraction"] + (["prefix_SOH_analysis_only"] if use_soh else [])
                scoped_groups = np.asarray(groups)[source_support]
                # A covariate already fixed by cell/phase is absorbed. Record its
                # removal before the full-rank partial-rank helper is called.
                finite = np.isfinite(nuisance).all(1)
                kept, absorbed = [], []
                from scipy.stats import rankdata
                group_labels = sorted(set(scoped_groups[finite].tolist()))
                design = np.column_stack([np.ones(int(finite.sum())), *[
                    (scoped_groups[finite] == label).astype(float) for label in group_labels[1:]]])
                rank = np.linalg.matrix_rank(design) if len(design) else 0
                for column, name in enumerate(names):
                    candidate = np.column_stack((design, rankdata(nuisance[finite, column])))
                    new_rank = np.linalg.matrix_rank(candidate) if len(candidate) else 0
                    if new_rank > rank:
                        kept.append(column)
                        design, rank = candidate, new_rank
                    else:
                        absorbed.append(name)
                association = conditional_source_association(np.asarray(proxy)[source_support][finite],
                    np.asarray(values)[source_support][finite], scoped_groups[finite], nuisance[finite][:, kept],
                    np.asarray(cell_ids)[source_support][finite])
                summaries.append(dict(operator=key, source=source, control_observed_prefix_SOH=use_soh,
                    condition_columns=[names[index] for index in kept], absorbed_or_collinear_columns=absorbed,
                    fixed_effect="cell_and_phase;source_is_absorbed", association=association,
                    prefix_SOH_available_rows=int(np.asarray(soh_available)[source_support].sum()),
                    scoped_rows=int(source_support.sum()), missing_condition_rows=int((~finite).sum()),
                    limitations="Descriptive repeated-record association. No causal or physical-state identification. Missing SOH/control support remains excluded and counted."))
    return summaries


def _aggregate_operators(rows):
    groups = defaultdict(list)
    for row in rows:
        if not row["diagnosable"]:
            continue
        key = tuple(row[key] for key in ("arm", "context", "domain", "intervention", "record", "phase"))
        groups[key].append(row)
    results = []
    for key, values in groups.items():
        row = dict(zip(("arm", "context", "domain", "intervention", "record", "phase"), key))
        row.update(cells=len(set(value["battery_id"] for value in values)), head_records=len(values),
                   valid_head_records=sum(value["valid_patches"] > 0 for value in values))
        for name in ("delta_mean", "retention_mean", "write_norm_mean", "readout_norm_mean", "gate_norm_mean",
                     "B_norm_mean", "C_norm_mean", "kernel_frobenius", "negative_kernel_fraction"):
            row[name] = _finite_mean([value.get(name, np.nan) for value in values])
        results.append(row)
    return results


def _unit(binding, spec, unit, device):
    from . import runtime
    from .model import build
    private, public = Path(binding["private_root"]), Path(binding["public_root"])
    receipt = data.read(public/"fits"/(unit["name"]+".json"))
    selected_path = private/"fits"/unit["name"]/"selected.pt"
    selected_sha = data.sha(selected_path)
    lock_sha = data.sha(binding["execution_lock"])
    assert receipt["status"] == "DONE_WITH_EVIDENCE" and receipt["selected_checkpoint_sha256"] == selected_sha
    assert receipt["lock_sha256"] == lock_sha
    root = private/"P2"/unit["name"]
    root.mkdir(parents=True, exist_ok=True)
    if (root/"COMPLETE.json").exists():
        completed = data.read(root/"COMPLETE.json")
        assert completed["selected_checkpoint_sha256"] == selected_sha and completed["lock_sha256"] == lock_sha
        assert completed["P2_runner_sha256"] == data.sha(__file__), "P2_DIAGNOSTIC_IDENTITY_CHANGED"
        return completed
    train = data.load(binding, unit["context"], unit["fold"], "train")
    val = data.load(binding, unit["context"], unit["fold"], "val")
    maximum = int(spec["P2"]["maximum_cells_per_context"])
    chosen = sorted(range(len(val["ids"])), key=lambda index: hashlib.sha256(str(val["ids"][index]).encode()).hexdigest())[:maximum]
    pack = {key: (value if key == "query_records" else np.array(value[chosen], copy=True)) for key, value in val.items()}
    subset_sha = hashlib.sha256("\n".join(str(value) for value in pack["ids"]).encode()).hexdigest()
    scaler = data.read(private/"data"/unit["context"]/"MANIFEST.json")["feature_scaler"]
    statistics = _training_statistics(train)
    model, metadata = build(unit["arm"], unit["seed"], runtime.initializer(binding, unit["seed"]))
    metadata = runtime.restore_registered_initialization(binding, model, metadata, unit["arm"], unit["seed"])
    selected = torch.load(selected_path, map_location="cpu", weights_only=False)
    assert selected["unit"] == unit and selected["lock_sha256"] == lock_sha
    model.load_state_dict(selected["model"], strict=True)
    model.to(device).eval()
    before = _state_hash(model)
    started = time.perf_counter()
    per_operator, per_cell, intervention_receipts, baseline = [], [], [], None
    for intervention in INTERVENTIONS:
        inputs, eligible, reason, donors = intervention_inputs(pack, train, statistics, intervention, unit["arm"])
        structural_absence = all(value == "EXPECTED_ABSENT_FEATURE_PATH" for value in reason)
        result = baseline if structural_absence else _captured_forward(model, inputs, device)
        if baseline is None:
            baseline = result
            original_scores = _cell_scores(baseline, pack)
        current_scores = original_scores if structural_absence else _cell_scores(result, pack)
        if not structural_absence:
            runtime.save_array(root/(intervention+".npz"), **result, ids=pack["ids"], domains=pack["domains"],
                diagnosable=eligible, reasons=np.asarray(reason), donor_ids=np.asarray([value or "" for value in donors]),
                observed_record_positions=np.asarray(RECORDS))
            rows = _operator_rows(result, pack, unit, intervention, eligible)
            per_operator.extend(rows)
            if intervention == "ORIGINAL":
                original_rows = rows
        pair_results = []
        for cell, cell_id in enumerate(pack["ids"]):
            native = (np.float32(.8)+np.float32(.2)*result["queries"][cell].astype(np.float32)).astype(np.float64)
            native_baseline = (np.float32(.8)+np.float32(.2)*baseline["queries"][cell].astype(np.float32)).astype(np.float64)
            difference = native-native_baseline
            reference_kernel = baseline["kernel"][cell]
            absolute_kernel_change = float(np.linalg.norm(result["kernel"][cell]-reference_kernel))
            observed = baseline["valid"][cell].astype(bool)
            def supported_operator_change(key):
                difference = result[key][cell]-baseline[key][cell]
                return float(np.abs(difference[observed]).mean()) if observed.any() else None
            row = dict(unit=unit["name"], arm=unit["arm"], context=unit["context"], domain=str(pack["domains"][cell]),
                battery_id=str(cell_id), intervention=intervention, diagnosable=bool(eligible[cell]), reason=reason[cell],
                donor_id=donors[cell], native_prediction_MAE_change=float(np.abs(difference).mean()),
                native_prediction_RMSE_change=float(np.sqrt(np.mean(difference**2))),
                native_anchor_change=float(.2*(result["anchor"][cell]-baseline["anchor"][cell])),
                kernel_absolute_change=absolute_kernel_change,
                kernel_epsilon_relative_change=absolute_kernel_change/(float(np.linalg.norm(reference_kernel))+1e-12),
                retention_absolute_change=supported_operator_change("decay"),
                write_absolute_change=supported_operator_change("write"),
                readout_absolute_change=supported_operator_change("state_readout"),
                source_future_MAPE_original=original_scores[str(cell_id)]["MAPE"],
                source_future_MAPE_intervened=current_scores[str(cell_id)]["MAPE"],
                source_future_MAPE_change=current_scores[str(cell_id)]["MAPE"]-original_scores[str(cell_id)]["MAPE"],
                source_future_MAE_original=original_scores[str(cell_id)]["MAE"],
                source_future_MAE_intervened=current_scores[str(cell_id)]["MAE"],
                source_future_RMSE_original=original_scores[str(cell_id)]["RMSE"],
                source_future_RMSE_intervened=current_scores[str(cell_id)]["RMSE"],
                source_future_MAE_change=current_scores[str(cell_id)]["MAE"]-original_scores[str(cell_id)]["MAE"])
            per_cell.append(row)
            if eligible[cell]:
                pair_results.append(row)
        paired_by_source = []
        for source in sorted(set(str(value) for value in pack["domains"])):
            supported = [row for row in pair_results if row["domain"] == source]
            paired_by_source.append(dict(source=source, diagnosed_cells=len(supported),
                improved_MAPE_cells=sum(row["source_future_MAPE_change"] < 0 for row in supported),
                worsened_MAPE_cells=sum(row["source_future_MAPE_change"] > 0 for row in supported),
                original_MAPE=_finite_mean([row["source_future_MAPE_original"] for row in supported]),
                intervened_MAPE=_finite_mean([row["source_future_MAPE_intervened"] for row in supported]),
                MAPE_change=_finite_mean([row["source_future_MAPE_change"] for row in supported]),
                MAE_change=_finite_mean([row["source_future_MAE_change"] for row in supported])))
        intervention_receipts.append(dict(intervention=intervention, total_cells=len(eligible),
            diagnosable_cells=int(eligible.sum()), unpaired_cells=int((~eligible).sum()),
            expected_absent=structural_absence, mask_changed=False, raw_changed=False,
            donor_uses_labels=False, future_support_used_for_matching=False,
            covariate_intervention_without_new_true_label=True,
            paired_by_source=paired_by_source,
            paired_mean={key: _finite_mean([row[key] for row in pair_results]) for key in (
                "native_prediction_MAE_change", "kernel_absolute_change", "retention_absolute_change",
                "write_absolute_change", "readout_absolute_change", "source_future_MAPE_change", "source_future_MAE_change")}))
    gradients = _repeated_gradients(model, pack, device)
    after = _state_hash(model)
    assert before == after, "P2_CHANGED_SELECTED_MODEL_OR_BUFFER"
    associations = _associations(original_rows, pack, scaler)
    data.write(root/"GRADIENTS.json", gradients)
    data.write(root/"ASSOCIATIONS.json", associations)
    _csv(root/"PER_CELL_INTERVENTIONS.csv", per_cell)
    _csv(root/"PER_RECORD_PHASE_HEAD_OPERATORS.csv", per_operator)
    aggregate_operators = _aggregate_operators(per_operator)
    _csv(public/"P2"/(unit["name"]+"__OPERATORS.csv"), aggregate_operators)
    # Remove cell fixed-effect support keys from public association summaries.
    public_associations = []
    for row in associations:
        clean = dict(row, association={key: value for key, value in row["association"].items() if key != "source_support"})
        public_associations.append(clean)
    completed = dict(status="DONE_WITH_EVIDENCE", unit=unit, selected_checkpoint_sha256=selected_sha,
        lock_sha256=lock_sha, P2_runner_sha256=data.sha(__file__), subset_sha256=subset_sha, selected_source_cells=len(pack["ids"]),
        records=list(RECORDS), source_role="source_validation_only", target_array_reads=0, optimizer_updates=0,
        model_state_before=before, model_state_after=after, model_unchanged=before == after,
        build=metadata, intervention_receipts=intervention_receipts, gradient_diagnostics=gradients,
        gradient_acceptance="PASS" if gradients["gradient_failures"] == 0 else "FAIL_RETAINED",
        source_associations=public_associations, seconds=time.perf_counter()-started,
        maximum_state_reconstruction_error=float(baseline["maximum_state_reconstruction_error"]),
        label_boundary="Source legal labels score fixed predictions and source-gradient objective only. Donor/scaler/model input use observed prefixes only.",
        limitations=["Feature and N replacement may be out of distribution.",
          "These fixed-weight interventions do not establish retrained ablation or electrochemical causality.",
          "Write/read norms depend on learned coordinates. Retention and effective kernel are reported alongside them.",
          "Repeated source records and historically exposed domains do not establish independent generalization."])
    data.write(root/"COMPLETE.json", completed)
    data.write(public/"P2"/(unit["name"]+".json"), completed)
    del model, train, val, pack, baseline
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return completed


def _behavior_gain_associations(binding, completed):
    """Preregistered source-only cross-arm links, retaining every paired cell."""
    private, public = Path(binding["private_root"]), Path(binding["public_root"])
    operators = ("retention_mean", "write_norm_mean", "readout_norm_mean", "kernel_frobenius")
    records = {}
    for result in completed:
        unit = result["unit"]
        root = private/"P2"/unit["name"]
        with (root/"PER_CELL_INTERVENTIONS.csv").open(encoding="utf-8-sig", newline="") as stream:
            risk = {row["battery_id"]: row for row in csv.DictReader(stream) if row["intervention"] == "ORIGINAL"}
        summaries = defaultdict(lambda: defaultdict(list))
        with (root/"PER_RECORD_PHASE_HEAD_OPERATORS.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["intervention"] == "ORIGINAL" and int(row["valid_patches"]) > 0:
                    for key in operators:
                        summaries[row["battery_id"]][key].append(float(row[key]))
        records[(unit["context"], unit["arm"])] = (risk, summaries)
    paired, analysis = [], []
    comparisons = (("R0", "R2"), ("R1", "R2"), ("R2", "R4"), ("R1", "R3"))
    for context in sorted(set(key[0] for key in records)):
        for control, candidate in comparisons:
            if (context, control) not in records or (context, candidate) not in records:
                continue
            base_risk, base_ops = records[(context, control)]
            new_risk, new_ops = records[(context, candidate)]
            cells = sorted(set(base_risk) & set(new_risk) & set(base_ops) & set(new_ops))
            values = []
            for cell in cells:
                row = dict(context=context, comparison=f"{control}_to_{candidate}", battery_id=cell,
                    domain=base_risk[cell]["domain"],
                    source_MAPE_gain=float(base_risk[cell]["source_future_MAPE_original"])-float(new_risk[cell]["source_future_MAPE_original"]))
                for key in operators:
                    row[key+"_change"] = float(np.mean(new_ops[cell][key])-np.mean(base_ops[cell][key]))
                paired.append(row)
                values.append(row)
            for key in operators:
                association = conditional_source_association([row[key+"_change"] for row in values],
                    [row["source_MAPE_gain"] for row in values], [row["domain"] for row in values],
                    cell_ids=[row["battery_id"] for row in values])
                analysis.append(dict(context=context, control=control, candidate=candidate, operator=key,
                    positive_gain_cells=sum(row["source_MAPE_gain"] > 0 for row in values),
                    negative_gain_cells=sum(row["source_MAPE_gain"] < 0 for row in values),
                    association=association, source_only=True,
                    interpretation="Descriptive association on selected source-validation models. Learned coordinates and repeated development exposure limit mechanism attribution."))
    _csv(private/"P2"/"PER_CELL_BEHAVIOR_GAIN_PAIRS.csv", paired)
    data.write(public/"P2_BEHAVIOR_GAIN_ASSOCIATIONS.json", dict(status="DONE_WITH_EVIDENCE", analyses=analysis,
        new_training_updates=0, target_array_reads=0, matching_uses_future_labels=False,
        interpretation="Source labels measure fixed-model risk after matching. They never select donors, feature replacements, models or thresholds."))
    return dict(paired_rows=len(paired), descriptive_analyses=len(analysis))


def run(binding, spec, units, device="cuda"):
    """Diagnose all twenty development checkpoints and retain every failure."""
    from . import runtime
    runtime.initialize_environment()
    selected = [unit for unit in units if unit["phase"] == "development" and unit["arm"] in ("R0","R1","R2","R3","R4")]
    expected = {(context["name"], arm) for context in spec["source_inner_contexts"] for arm in ("R0","R1","R2","R3","R4")}
    actual = {(unit["context"], unit["arm"]) for unit in selected}
    assert actual == expected and len(selected) == len(expected) == 20, "P2_REQUIRES_ALL_FIVE_ARMS_FOUR_CONTEXTS"
    assert tuple(spec["P2"]["records"]) == RECORDS
    completed, failures = [], []
    for unit in selected:
        try:
            result = _unit(binding, spec, unit, device)
            completed.append(result)
            print("P2_COMPLETE", unit["name"], flush=True)
        except Exception as error:
            failure = dict(status="FAILED_RETAINED", unit=unit, type=type(error).__name__,
                           message=str(error), traceback=traceback.format_exc(), optimizer_updates=0)
            failures.append(failure)
            data.write(Path(binding["private_root"])/"P2"/unit["name"]/"FAILURE.json", failure)
            data.write(Path(binding["public_root"])/"P2"/(unit["name"]+"__FAILURE.json"),
                       dict(status="FAILED_RETAINED", unit=unit, type=type(error).__name__,
                            detail="Retained in the private P2 failure ledger.", optimizer_updates=0))
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    behavior_gain = _behavior_gain_associations(binding, completed)
    summary = dict(status="DONE_WITH_EVIDENCE" if not failures else "PARTIAL_WITH_RETAINED_FAILURES",
        expected_models=20, completed_models=len(completed), failed_models=len(failures),
        source_only=True, target_array_reads=0, optimizer_updates=0,
        gradient_failures=sum(row["gradient_diagnostics"]["gradient_failures"] for row in completed),
        behavior_gain_analysis=behavior_gain,
        P2_code_sha256={name:data.sha(Path(__file__).with_name(name)) for name in ("mechanism.py","operator_helpers.py","model.py","data.py","runtime.py")},
        units=[dict(unit=row["unit"], subset_sha256=row["subset_sha256"],
                    selected_checkpoint_sha256=row["selected_checkpoint_sha256"]) for row in completed],
        failures=[dict(unit=row["unit"], type=row["type"], private_detail_retained=True) for row in failures],
        scientific_gate="descriptive_evidence_only;does_not_stop_authorized_P3")
    data.write(Path(binding["public_root"])/"P2_COMPLETE.json", summary)
    return summary
