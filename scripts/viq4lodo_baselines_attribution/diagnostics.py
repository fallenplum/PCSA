"""Frozen-model attribution only; no optimizer, reselection or target routing.

The old prediction/selection archives remain immutable. Public tables contain
domain aggregates; battery identifiers and label-using interventions stay local.
"""
from __future__ import annotations

from contextlib import contextmanager
import csv
import gc
from pathlib import Path
import types

import numpy as np
import torch

from . import common as c
from scripts.signal_only_4lodo_epo import metrics as old_metrics
from scripts.signal_only_4lodo_epo import model as old_model
from scripts.signal_only_4lodo_epo.train import make_tensors


ARMS = ("B0", "B1", "B3", "B4")
WINDOWS = {"full": (101, 5000), "near": (101, 200), "far1000": (501, 1000)}
ORACLE_LABEL = "LABEL_USING_DIAGNOSTIC_NOT_DEPLOYABLE"
P0_PRIVATE = c.PRIVATE / "diagnostics"


def _cache_identities(roles):
    from .data import verify_prior
    verify_prior()
    entries = []
    for fold in c.FOLDS:
        for role in roles:
            root = c.PRIOR_PRIVATE / "features" / fold
            metadata = c.read(root / (role + ".json"))
            digest = c.sha(root / (role + ".npz"))
            c.require(digest == metadata["archive_sha256"], "DIAGNOSTIC_INPUT_CACHE_CHANGED")
            entries.append({"fold": fold, "role": role, "archive_sha256": digest,
                            "metadata_sha256": c.sha(root / (role + ".json"))})
    return entries


def _verify_cache_identities(entries):
    from .data import verify_prior
    verify_prior()
    for entry in entries:
        root = c.PRIOR_PRIVATE / "features" / entry["fold"]
        role = entry["role"]
        c.require(c.sha(root / (role + ".npz")) == entry["archive_sha256"]
                  and c.sha(root / (role + ".json")) == entry["metadata_sha256"],
                  "COMPLETED_DIAGNOSTIC_INPUT_CHANGED")


def _verify_unit_identity(identity):
    name = identity["unit"]
    receipt = c.read(c.PRIOR_PUBLIC / "fits" / (name + ".json"))
    checkpoint = c.PRIOR_PRIVATE / "fits" / name / "selected.pt"
    c.require(c.sha(checkpoint) == identity["selected_checkpoint_sha256"]
              == receipt["selected_checkpoint_sha256"], "COMPLETED_DIAGNOSTIC_WEIGHT_CHANGED")
    if "archive_sha256" in identity:
        if identity["role"] == "val":
            archive = c.PRIOR_PRIVATE / "fits" / name / "source_validation.npz"
            expected = receipt["validation_archive_sha256"]
        else:
            archive = c.PRIOR_PRIVATE / "target" / (name + ".npz")
            expected = c.read(c.PRIOR_PUBLIC / "target_receipts" / (name + ".json"))["archive_sha256"]
        c.require(c.sha(archive) == identity["archive_sha256"] == expected,
                  "COMPLETED_DIAGNOSTIC_PREDICTION_CHANGED")


def _private_hashes(paths):
    return {Path(path).relative_to(c.PRIVATE).as_posix(): c.sha(path) for path in paths}


def _verify_private_hashes(hashes):
    for relative, digest in hashes.items():
        path = c.PRIVATE / relative
        c.require(path.resolve().is_relative_to(c.PRIVATE.resolve()) and c.sha(path) == digest,
                  "COMPLETED_DIAGNOSTIC_PRIVATE_ARTIFACT_CHANGED")


def _reuse_completed(filename, kind):
    path = c.PUBLIC / filename
    if not path.exists():
        return None
    receipt = c.read(path)
    c.require(receipt.get("status") == "COMPLETE"
              and receipt.get("diagnostic_code_sha256") == c.sha(__file__),
              "COMPLETED_DIAGNOSTIC_CODE_OR_STATUS_CHANGED")
    _verify_cache_identities(receipt["input_cache_identities"])
    for name, digest in receipt["public_table_sha256"].items():
        c.require(c.sha(c.PUBLIC / name) == digest, "COMPLETED_DIAGNOSTIC_PUBLIC_TABLE_CHANGED")
    _verify_private_hashes(receipt["private_artifact_sha256"])
    identities = receipt["prior_archive_identities"] if kind == "anchor" else receipt["units"]
    for identity in identities:
        _verify_unit_identity(identity)
        if kind == "epo":
            _verify_unit_identity(identity["roles"]["val"]["original_prediction_identity"])
    print("P0_REUSE_COMPLETE", kind, "additional_model_forwards", 0, flush=True)
    return receipt


class ForwardLedger:
    """Write-ahead attempts survive interruptions, including uncertain calls.

    COMPLETE counts an actual returned forward; STARTED without completion is
    retained as an unresolved attempt, never silently called zero computation.
    """
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else P0_PRIVATE / "EPO_FORWARD_LEDGER.json"
        if self.path.exists():
            self.value = c.read(self.path)
            c.require(self.value["diagnostic_code_sha256"] == c.sha(__file__),
                      "INTERRUPTED_DIAGNOSTIC_CODE_CHANGED")
        else:
            self.value = {"diagnostic_code_sha256": c.sha(__file__), "attempts": []}

    def begin(self, identity, start, stop):
        index = len(self.value["attempts"])
        self.value["attempts"].append(dict(identity, attempt=index, batch_start=int(start),
                                          batch_stop=int(stop), status="STARTED", started_unix=c.now()))
        c.write(self.path, self.value)
        return index

    def finish(self, index, status, error=None):
        row = self.value["attempts"][index]
        c.require(row["status"] == "STARTED" and status in ("COMPLETE", "FAILED"), "INVALID_FORWARD_LEDGER_TRANSITION")
        row.update(status=status, finished_unix=c.now())
        if error is not None:
            row["error_type"] = type(error).__name__
        c.write(self.path, self.value)

    def totals(self, unit=None):
        rows = [r for r in self.value["attempts"] if unit is None or r["unit"] == unit]
        return {"started_call_attempts": len(rows), "completed_returned_model_forwards": sum(r["status"] == "COMPLETE" for r in rows),
                "failed_call_attempts": sum(r["status"] == "FAILED" for r in rows),
                "interrupted_unresolved_call_attempts": sum(r["status"] == "STARTED" for r in rows),
                "completed_prefix_exposures": sum(r["batch_stop"] - r["batch_start"] for r in rows if r["status"] == "COMPLETE"),
                "unresolved_prefix_exposure_upper_bound": sum(r["batch_stop"] - r["batch_start"] for r in rows if r["status"] == "STARTED")}


def _csv(path, rows):
    rows = list(rows)
    c.require(bool(rows), "EMPTY_DIAGNOSTIC_TABLE")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def native(value):
    """Exactly the inherited evaluator conversion, then FP64 arithmetic."""
    return (np.float32(.8) + np.float32(.2) * np.asarray(value, np.float32)).astype(np.float64)


def risk_native(prediction, target):
    p, y = np.asarray(prediction, np.float64), np.asarray(target, np.float64)
    c.require(p.shape == y.shape and p.size > 0 and np.isfinite(p).all()
              and np.isfinite(y).all() and (y > .01).all(), "FINITE_NATIVE_RISK_REQUIRED")
    e = p - y
    bias = float(e.mean())
    return {"MAPE": float(100 * np.mean(np.abs(e) / y)),
            "MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt(np.square(e).mean())),
            "signed_bias": bias, "level_MSE": bias * bias,
            "centered_MSE": float(np.square(e - bias).mean())}


def anchor_decomposition(prediction, target, learned_anchor, true_anchor):
    """Native-unit pointwise/MSE identities on one fixed supported trajectory."""
    p, y = np.asarray(prediction, np.float64), np.asarray(target, np.float64)
    c.require(p.shape == y.shape and p.size > 0, "DECOMPOSITION_SUPPORT_REQUIRED")
    ea = float(learned_anchor - true_anchor)
    ed = (p - learned_anchor) - (y - true_anchor)
    total = p - y
    ea2 = ea * ea
    cross = float(2 * ea * ed.mean())
    ed2 = float(np.square(ed).mean())
    mse = float(np.square(total).mean())
    return {"anchor_error": ea, "increment_mean_error": float(ed.mean()),
            "anchor_squared_error": ea2, "anchor_increment_cross_term": cross,
            "increment_MSE": ed2, "total_MSE": mse,
            "point_identity_max_abs_error": float(np.max(np.abs(total - (ea + ed)))),
            "MSE_identity_abs_error": abs(mse - (ea2 + cross + ed2))}


def _aggregate(rows, group_keys, value_keys):
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row[k] for k in group_keys), []).append(row)
    result = []
    for group, rr in sorted(grouped.items()):
        out = dict(zip(group_keys, group))
        eligible = [r for r in rr if r.get("anchor_supported", True) and r.get("points", 0) > 0]
        out.update(cells_total=len(rr), cells_eligible=len(eligible),
                   anchor_unsupported=sum(not r.get("anchor_supported", True) for r in rr),
                   cells_no_window_support=sum(r.get("points", 0) == 0 for r in rr),
                   points=sum(r.get("points", 0) for r in eligible))
        for key in value_keys:
            vv = [float(r[key]) for r in eligible if r.get(key) is not None]
            out[key] = float(np.mean(vv)) if vv else None
        result.append(out)
    # Macro rows preserve context nesting; no pooling repeated SOURCE_VAL IDs.
    macro_groups = {}
    without_domain = [k for k in group_keys if k != "domain"]
    for row in result:
        macro_groups.setdefault(tuple(row[k] for k in without_domain), []).append(row)
    for group, rr in sorted(macro_groups.items()):
        if len(rr) <= 1:
            continue
        out = dict(zip(without_domain, group), domain="__EQUAL_SOURCE_MACRO__")
        for key in ("cells_total", "cells_eligible", "anchor_unsupported", "cells_no_window_support", "points"):
            out[key] = sum(r[key] for r in rr)
        for key in value_keys:
            vv = [float(r[key]) for r in rr if r[key] is not None]
            out[key] = float(np.mean(vv)) if vv else None
        result.append(out)
    return result


def _prior_archive(fold, arm, role, pack):
    name = f"{fold}_{arm}_seed42"
    source_receipt = c.read(c.PRIOR_PUBLIC / "fits" / (name + ".json"))
    checkpoint = c.PRIOR_PRIVATE / "fits" / name / "selected.pt"
    c.require(c.sha(checkpoint) == source_receipt["selected_checkpoint_sha256"], "OLD_SELECTED_CHECKPOINT_CHANGED")
    if role == "val":
        path = c.PRIOR_PRIVATE / "fits" / name / "source_validation.npz"
        expected = source_receipt["validation_archive_sha256"]
    else:
        path = c.PRIOR_PRIVATE / "target" / (name + ".npz")
        receipt = c.read(c.PRIOR_PUBLIC / "target_receipts" / (name + ".json"))
        expected = receipt["archive_sha256"]
        c.require(receipt["selected_checkpoint_or_coefficient_sha256"] == c.sha(checkpoint),
                  "OLD_TARGET_SELECTION_IDENTITY_CHANGED")
    c.require(c.sha(path) == expected, "OLD_PREDICTION_ARCHIVE_CHANGED")
    archive = c.load_npz(path)
    for key in ("ids", "domains", "target_encoded", "score_mask"):
        equal = np.array_equal(archive[key], pack[key], equal_nan=True) if np.asarray(pack[key]).dtype.kind in "fc" else np.array_equal(archive[key], pack[key])
        c.require(equal, "OLD_PREDICTION_COHORT_CHANGED_" + key)
    c.require(archive["learned_anchor"].shape == (len(pack["ids"]),), "SAVED_ANCHOR_REQUIRED")
    return archive, {"unit": name, "role": role, "archive_sha256": expected,
                     "selected_checkpoint_sha256": source_receipt["selected_checkpoint_sha256"],
                     "model_forward_calls": 0, "new_checkpoint_selection": False}


def run_anchor_diagnostics():
    from .data import load_prior_pack
    cached = _reuse_completed("P0_ANCHOR_DIAGNOSTIC.json", "anchor")
    if cached is not None:
        return cached
    input_identities = _cache_identities(("val", "test"))
    decomposition, interventions, identities = [], [], []
    source_ids, target_ids = [], []
    for fold in c.FOLDS:
        for role, label in (("val", "SOURCE_VAL_PRIMARY"), ("test", "TARGET_TEST_HISTORICALLY_EXPOSED")):
            pack = load_prior_pack(fold, role, include_path=False)
            (source_ids if role == "val" else target_ids).extend(pack["ids"].astype(str).tolist())
            y = native(pack["target_encoded"])
            a = native(pack["anchor_label_encoded"])
            eligible = np.asarray(pack["anchor_capacity_state"]) == 1
            for arm in ARMS:
                archive, identity = _prior_archive(fold, arm, role, pack)
                identities.append(identity)
                p, ahat = native(archive["prediction"]), native(archive["learned_anchor"])
                oracle = p - ahat[:, None] + a[:, None]
                oracle[~eligible] = np.nan
                for i, name in enumerate(pack["ids"].astype(str)):
                    for window, (left, right) in WINDOWS.items():
                        m = pack["score_mask"][i].copy()
                        m[:left - 1], m[right:] = False, False
                        m &= y[i] > .01
                        base = {"role": label, "fold": fold, "arm": arm, "seed": 42,
                                "domain": str(pack["domains"][i]), "window": window, "battery_id": name,
                                "anchor_supported": bool(eligible[i]), "points": int(m.sum())}
                        dec = dict(base)
                        intervention = dict(base, diagnostic=ORACLE_LABEL)
                        if eligible[i] and m.any():
                            dec.update(anchor_decomposition(p[i, m], y[i, m], ahat[i], a[i]))
                            c.require(dec["point_identity_max_abs_error"] <= 1e-12
                                      and dec["MSE_identity_abs_error"] <= 1e-12, "ANCHOR_INCREMENT_IDENTITY_FAILED")
                            original_risk, oracle_risk = risk_native(p[i, m], y[i, m]), risk_native(oracle[i, m], y[i, m])
                            for key in original_risk:
                                intervention["original_" + key] = original_risk[key]
                                intervention["oracle_" + key] = oracle_risk[key]
                                intervention["gain_" + key] = original_risk[key] - oracle_risk[key]
                        else:
                            dec["diagnostic_status"] = intervention["diagnostic_status"] = (
                                "NA_UNSUPPORTED_SOH100" if not eligible[i] else "NA_NO_WINDOW_SCORE_SUPPORT")
                        decomposition.append(dec)
                        interventions.append(intervention)
                c.save_npz(P0_PRIVATE / "anchor_oracle" / (f"{fold}_{arm}_{role}.npz"),
                           ids=pack["ids"], eligible_anchor=eligible, prediction_native=oracle,
                           true_anchor_native=a, learned_anchor_native=ahat)
                print("P0_ANCHOR_COMPLETE", fold, role, arm, "new_forwards", 0, flush=True)
            del pack
            gc.collect()
    decomp_values = ["anchor_error", "increment_mean_error", "anchor_squared_error",
                     "anchor_increment_cross_term", "increment_MSE", "total_MSE",
                     "point_identity_max_abs_error", "MSE_identity_abs_error"]
    risk_values = [prefix + key for prefix in ("original_", "oracle_", "gain_") for key in
                   ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE")]
    keys = ["role", "fold", "arm", "seed", "domain", "window"]
    public_decomposition = _aggregate(decomposition, keys, decomp_values)
    public_intervention = _aggregate(interventions, keys, risk_values)
    for row in public_intervention:
        row["diagnostic"] = ORACLE_LABEL
    paths = {"ANCHOR_INCREMENT_DECOMPOSITION.csv": (decomposition, public_decomposition),
             "FROZEN_ANCHOR_INTERVENTION.csv": (interventions, public_intervention)}
    for filename, (private, public) in paths.items():
        _csv(P0_PRIVATE / filename, private)
        _csv(c.PUBLIC / filename, public)
    receipt = {"status": "COMPLETE", "prior_archive_identities": identities,
               "diagnostic_code_sha256": c.sha(__file__), "input_cache_identities": input_identities,
               "new_optimizer_updates": 0, "new_model_forward_calls": 0,
               "source_validation_appearances": len(source_ids),
               "source_validation_distinct_provided_ids": len(set(source_ids)),
               "target_appearances": len(target_ids), "target_distinct_provided_ids": len(set(target_ids)),
               "source_is_primary": True, "target_is_historically_exposed_description_only": True,
               "oracle_label": ORACLE_LABEL, "oracle_is_performance_upper_bound": False,
               "unsupported_anchor_cells_removed_from_original_main_table": False,
               "native_definition": "inherited_FP32_encoded_to_native_then_FP64_identity_and_oracle_risk",
               "public_table_sha256": {name: c.sha(c.PUBLIC / name) for name in paths},
               "private_table_sha256": {name: c.sha(P0_PRIVATE / name) for name in paths},
               "private_artifact_sha256": _private_hashes(
                   [P0_PRIVATE / name for name in paths] + sorted((P0_PRIVATE / "anchor_oracle").glob("*.npz"))),
               "old_prediction_archives_changed": False}
    c.write(c.PUBLIC / "P0_ANCHOR_DIAGNOSTIC.json", receipt)
    return receipt


class NormRecorder:
    """Exact empirical distributions, separately for each fold and source role."""
    def __init__(self):
        self.values = {}

    def add(self, name, value, mask=None):
        array = value.detach().to(torch.float64).cpu().numpy() if torch.is_tensor(value) else np.asarray(value, np.float64)
        if mask is not None:
            mm = mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
            array = array[mm]
        array = np.asarray(array, np.float64).reshape(-1)
        c.require(np.isfinite(array).all(), "NONFINITE_ACTIVATION_NORM_" + name)
        self.values.setdefault(name, []).append(array)

    def summary(self, **identity):
        rows = []
        quantiles = (0., .01, .25, .5, .75, .95, .99, 1.)
        for name, chunks in sorted(self.values.items()):
            x = np.concatenate(chunks)
            c.require(x.size > 0, "EMPTY_ACTIVATION_DISTRIBUTION")
            rows.append(dict(identity, measure=name, observations=int(x.size), nonzero=int(np.count_nonzero(x)),
                             mean=float(x.mean()), rms=float(np.sqrt(np.square(x).mean())),
                             **{f"q{int(100*q):02d}": float(v) for q, v in zip(quantiles, np.quantile(x, quantiles))}))
        return rows


def collect_generator_norms(local, recorder, phase):
    g = old_model.antisymmetric_generators(local.generator_entries.detach())
    recorder.add(phase + "_G_frobenius_per_head_signal", torch.linalg.matrix_norm(g, ord="fro", dim=(-2, -1)))
    recorder.add(phase + "_G_entry_abs", local.generator_entries.detach().abs())
    commutators = torch.stack([g[:, s] @ g[:, r] - g[:, r] @ g[:, s]
                              for r, s in old_model.SIGNAL_PAIRS], dim=1)
    recorder.add(phase + "_commutator_frobenius_per_head_pair", torch.linalg.matrix_norm(commutators, ord="fro", dim=(-2, -1)))


def omega_components(descriptors, generators):
    """Compute Omega2 directly, without subtracting two nearly equal Omegas."""
    first = torch.einsum("...r,hrij->...hij", descriptors[..., 9:12], generators)
    commutators = torch.stack([generators[:, s] @ generators[:, r] - generators[:, r] @ generators[:, s]
                              for r, s in old_model.SIGNAL_PAIRS], dim=1)
    second = torch.einsum("...r,hrij->...hij", descriptors[..., 12:15], commutators)
    return first, second


@contextmanager
def observe_epo(local, recorder):
    """Instrument the exact frozen local forward without changing parameters."""
    c.require(isinstance(local, old_model.EPOBlock) and local.arm == "B3" and not local.training,
              "FROZEN_EVAL_B3_REQUIRED_FOR_ACTIVATION")
    original_forward = local.forward

    def observed(block, value, valid, descriptors, return_states=False):
        transition, write, x, cc, gate, q = block.operators(value, valid, descriptors)
        clean = torch.where(valid[..., None], descriptors, 0.).to(x.dtype)
        generators = old_model.antisymmetric_generators(block.generator_entries.to(x.dtype))
        omega1, omega2 = omega_components(clean, generators)
        eye = torch.eye(old_model.STATE, dtype=x.dtype, device=x.device)
        full_transition = torch.matrix_exp(omega1 + omega2 - q[..., None, None] * eye)
        no_area_transition = torch.matrix_exp(omega1 - q[..., None, None] * eye)
        # Both comparison exponentials use the same 4x4 algorithm. Comparing
        # an augmented 5x5 exp against a 4x4 exp would confound a tiny area
        # contribution with the numerical implementation difference.
        recorder.add("delta_L2_per_supported_token", torch.linalg.vector_norm(clean[..., 9:12], dim=-1), valid)
        recorder.add("area_L2_per_supported_token", torch.linalg.vector_norm(clean[..., 12:15], dim=-1), valid)
        recorder.add("mu_per_supported_token", clean[..., 15], valid)
        recorder.add("q_per_supported_token_head", q, valid)
        recorder.add("Omega1_frobenius_per_supported_token_head", torch.linalg.matrix_norm(omega1, ord="fro", dim=(-2, -1)), valid)
        recorder.add("Omega2_frobenius_per_supported_token_head", torch.linalg.matrix_norm(omega2, ord="fro", dim=(-2, -1)), valid)
        recorder.add("transition_full_minus_no_area_frobenius_per_supported_token_head",
                     torch.linalg.matrix_norm(full_transition - no_area_transition, ord="fro", dim=(-2, -1)), valid)
        recorder.add("transition_augmented_vs_direct_numeric_difference_frobenius",
                     torch.linalg.matrix_norm(transition - full_transition, ord="fro", dim=(-2, -1)), valid)
        state = x.new_zeros(len(value), old_model.HEADS, old_model.HEAD_DIM, old_model.STATE)
        outputs, states, state_readouts, bypasses = [], [], [], []
        state_norms = []
        for j in range(value.shape[1]):
            state = state @ transition[:, j].transpose(-1, -2) + x[:, j, :, :, None] * write[:, j, :, None, :]
            state_part = (state * cc[:, j, None, None, :]).sum(-1)
            bypass = x[:, j] * block.D[None, :, None]
            outputs.append((state_part + bypass).flatten(1))
            state_readouts.append(torch.linalg.vector_norm(state_part, dim=-1))
            bypasses.append(torch.linalg.vector_norm(bypass, dim=-1))
            state_norms.append(torch.linalg.matrix_norm(state, ord="fro", dim=(-2, -1)))
            if return_states:
                states.append(state)
        recorder.add("readout_state_term_L2_per_supported_token_head", torch.stack(state_readouts, 1), valid)
        recorder.add("D_times_x_bypass_L2_per_supported_token_head", torch.stack(bypasses, 1), valid)
        recorder.add("state_frobenius_per_supported_token_head", torch.stack(state_norms, 1), valid)
        output = torch.stack(outputs, 1).to(value.dtype)
        output = block.out_proj(block.gated_norm(output, gate))
        result = torch.where(valid[..., None], value + block.dropout(output), 0.)
        if return_states:
            return result, torch.stack(states, 1), q
        return result

    local.forward = types.MethodType(observed, local)
    try:
        yield recorder
    finally:
        local.forward = original_forward


@contextmanager
def disable_area(local):
    c.require(isinstance(local, old_model.EPOBlock) and local.arm == "B3" and not local.training,
              "FROZEN_EVAL_B3_REQUIRED_FOR_AREA_INTERVENTION")
    local.arm = "B4"
    try:
        yield
    finally:
        local.arm = "B3"


@torch.no_grad()
def _predict_frozen(model, pack, device, *, microbatch=16, ledger=None, identity=None):
    model.eval()
    predictions, anchors, calls = [], [], 0
    for start in range(0, len(pack["raw"]), microbatch):
        stop = min(start + microbatch, len(pack["raw"]))
        inputs = make_tensors(pack, slice(start, stop), device)
        attempt = ledger.begin(identity, start, stop) if ledger is not None else None
        try:
            result = model(**inputs)
            query = result["queries"].detach().cpu().numpy().astype(np.float64)
            anchor = result["anchor"].detach().cpu().numpy().astype(np.float64)
            c.require(np.isfinite(query).all() and np.isfinite(anchor).all(), "NONFINITE_FROZEN_DIAGNOSTIC_FORWARD")
        except BaseException as error:
            if ledger is not None:
                ledger.finish(attempt, "FAILED", error)
            raise
        if ledger is not None:
            ledger.finish(attempt, "COMPLETE")
        predictions.append(query)
        anchors.append(anchor)
        calls += 1
    return np.concatenate(predictions), np.concatenate(anchors), calls


def _area_risk_rows(fold, pack, original, changed):
    base, rr = old_metrics.score(original, pack["target_encoded"], pack["score_mask"], pack["domains"], pack["ids"])
    off, ss = old_metrics.score(changed, pack["target_encoded"], pack["score_mask"], pack["domains"], pack["ids"])
    private, public = [], []
    keyed = {(r["battery_id"], r["window"]): r for r in ss}
    for row in rr:
        if row["window"] not in WINDOWS:
            continue
        changed_row = keyed[(row["battery_id"], row["window"])]
        out = {k: row[k] for k in ("battery_id", "window", "domain", "points")}
        out.update(fold=fold, role="SOURCE_VAL_PRIMARY", arm="B3", intervention="FROZEN_OMEGA2_OFF_FULL_AREA_TOKENS_RETAINED")
        for key in ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE"):
            out["original_" + key], out["area_off_" + key] = row[key], changed_row[key]
            out["gain_" + key] = row[key] - changed_row[key]
        private.append(out)
    for window in WINDOWS:
        for domain in sorted(base[window]["sources"]):
            bb, aa = base[window]["sources"][domain], off[window]["sources"][domain]
            row = dict(fold=fold, role="SOURCE_VAL_PRIMARY", arm="B3", window=window, domain=domain,
                       cells=bb["cells"], points=bb["points"],
                       intervention="FROZEN_OMEGA2_OFF_FULL_AREA_TOKENS_RETAINED")
            for key in ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE"):
                row["original_" + key], row["area_off_" + key] = bb[key], aa[key]
                row["gain_" + key] = bb[key] - aa[key]
            public.append(row)
        row = dict(fold=fold, role="SOURCE_VAL_PRIMARY", arm="B3", window=window,
                   domain="__EQUAL_SOURCE_MACRO__", cells=base[window]["cells"], points=base[window]["points"],
                   intervention="FROZEN_OMEGA2_OFF_FULL_AREA_TOKENS_RETAINED")
        for key in ("MAPE", "MAE", "RMSE", "signed_bias", "level_MSE", "centered_MSE", "point_MAPE"):
            row["original_" + key], row["area_off_" + key] = base[window][key], off[window][key]
            row["gain_" + key] = base[window][key] - off[window][key]
        public.append(row)
    return private, public


def run_epo_diagnostics(device="cuda"):
    from .data import load_prior_pack
    cached = _reuse_completed("P0_EPO_DIAGNOSTIC.json", "epo")
    if cached is not None:
        return cached
    input_identities = _cache_identities(("train", "val"))
    ledger = ForwardLedger()
    activation_rows, private_risk, public_risk, units = [], [], [], []
    folded_artifacts = []
    for fold in c.FOLDS:
        name = f"{fold}_B3_seed42"
        fold_cache = P0_PRIVATE / "epo_completed_folds" / (name + ".json")
        if fold_cache.exists():
            completed = c.read(fold_cache)
            c.require(completed["diagnostic_code_sha256"] == c.sha(__file__)
                      and completed["status"] == "COMPLETE", "COMPLETED_P0_FOLD_CODE_OR_STATUS_CHANGED")
            _verify_cache_identities(completed["input_cache_identities"])
            _verify_unit_identity(completed["unit"])
            _verify_unit_identity(completed["unit"]["roles"]["val"]["original_prediction_identity"])
            _verify_private_hashes(completed["private_artifact_sha256"])
            activation_rows.extend(completed["activation_rows"])
            private_risk.extend(completed["private_risk"])
            public_risk.extend(completed["public_risk"])
            units.append(completed["unit"])
            folded_artifacts.append(fold_cache)
            print("P0_EPO_REUSE_COMPLETE_FOLD", fold, "additional_forwards", 0, flush=True)
            continue
        source_receipt = c.read(c.PRIOR_PUBLIC / "fits" / (name + ".json"))
        checkpoint = c.PRIOR_PRIVATE / "fits" / name / "selected.pt"
        c.require(c.sha(checkpoint) == source_receipt["selected_checkpoint_sha256"], "OLD_SELECTED_CHECKPOINT_CHANGED")
        model, initial_meta = old_model.build("B3", 42, device=device)
        c.require(initial_meta["initial_state_sha256"] == source_receipt["initial_sha256"],
                  "ORIGINAL_GENERATOR_INITIALIZATION_NOT_REPRODUCED")
        recorder = NormRecorder()
        collect_generator_norms(model.local, recorder, "INITIAL")
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"], strict=True)
        model.eval()
        selected_parameter_sha = old_model.parameter_hash(model)
        collect_generator_norms(model.local, recorder, "TRAINED")
        fold_activation_start = len(activation_rows)
        fold_private_start, fold_public_start = len(private_risk), len(public_risk)
        activation_rows.extend(recorder.summary(fold=fold, role="MODEL_PARAMETERS", arm="B3"))
        unit = {"unit": name, "selected_checkpoint_sha256": c.sha(checkpoint),
                "selected_parameter_sha256": selected_parameter_sha,
                "initial_parameter_sha256": initial_meta["initial_state_sha256"],
                "new_optimizer_updates": 0, "roles": {}}
        for role in ("train", "val"):
            pack = load_prior_pack(fold, role)
            recorder = NormRecorder()
            with observe_epo(model.local, recorder):
                q, a, calls = _predict_frozen(model, pack, device, ledger=ledger,
                    identity={"unit": name, "role": role, "intervention": "ORIGINAL_B3_OBSERVED"})
            activation_rows.extend(recorder.summary(fold=fold, role="SOURCE_TRAIN" if role == "train" else "SOURCE_VAL_PRIMARY", arm="B3"))
            unit["roles"][role] = {"cells": len(pack["raw"]), "baseline_model_forward_calls": calls,
                                   "baseline_prefix_exposures": len(pack["raw"])}
            if role == "val":
                prior, archive_identity = _prior_archive(fold, "B3", role, pack)
                query_difference = float(np.max(np.abs(q - prior["queries"])))
                anchor_difference = float(np.max(np.abs(a - prior["learned_anchor"])))
                c.require(query_difference <= 1e-10 and anchor_difference <= 1e-10,
                          "OBSERVED_FROZEN_FORWARD_DOES_NOT_REPLAY_ORIGINAL_ARCHIVE")
                with disable_area(model.local):
                    off_q, off_a, off_calls = _predict_frozen(model, pack, device, ledger=ledger,
                        identity={"unit": name, "role": role, "intervention": "FROZEN_OMEGA2_OFF"})
                dense, off_dense = old_metrics.dense_from_queries(q), old_metrics.dense_from_queries(off_q)
                pp, qq = _area_risk_rows(fold, pack, dense, off_dense)
                private_risk.extend(pp)
                public_risk.extend(qq)
                prediction_difference = native(off_dense) - native(dense)
                valid = pack["score_mask"]
                unit["roles"][role].update(area_off_model_forward_calls=off_calls,
                    area_off_prefix_exposures=len(pack["raw"]), original_prediction_identity=archive_identity,
                    original_query_replay_max_abs_error=query_difference,
                    original_anchor_replay_max_abs_error=anchor_difference,
                    area_off_query_max_abs_difference=float(np.max(np.abs(off_q - q))),
                    area_off_anchor_max_abs_difference=float(np.max(np.abs(off_a - a))),
                    area_off_scored_native_prediction_max_abs_difference=float(np.max(np.abs(prediction_difference[valid]))),
                    area_off_scored_native_prediction_mean_abs_difference=float(np.mean(np.abs(prediction_difference[valid]))),
                    area_off_scored_native_prediction_RMS_difference=float(np.sqrt(np.mean(np.square(prediction_difference[valid])))))
                c.save_npz(P0_PRIVATE / "area_off" / (name + "_source_validation.npz"),
                           queries=off_q, prediction=off_dense, learned_anchor=off_a,
                           ids=pack["ids"], domains=pack["domains"], score_mask=pack["score_mask"],
                           target_encoded=pack["target_encoded"])
            c.require(old_model.parameter_hash(model) == selected_parameter_sha, "FROZEN_PARAMETERS_MUTATED")
            print("P0_EPO_COMPLETE", fold, role, "forwards", unit["roles"][role], flush=True)
            del pack
            gc.collect()
        unit["cumulative_forward_usage_including_interrupted_replays"] = ledger.totals(name)
        units.append(unit)
        area_artifact = P0_PRIVATE / "area_off" / (name + "_source_validation.npz")
        c.write(fold_cache, {"status": "COMPLETE", "diagnostic_code_sha256": c.sha(__file__),
            "input_cache_identities": [r for r in input_identities if r["fold"] == fold],
            "unit": unit, "activation_rows": activation_rows[fold_activation_start:],
            "private_risk": private_risk[fold_private_start:], "public_risk": public_risk[fold_public_start:],
            "private_artifact_sha256": _private_hashes([area_artifact])})
        folded_artifacts.append(fold_cache)
        del model, saved
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    _csv(c.PUBLIC / "EPO_ACTIVATION_SUMMARY.csv", activation_rows)
    _csv(c.PUBLIC / "FROZEN_AREA_INTERVENTION.csv", public_risk)
    _csv(P0_PRIVATE / "FROZEN_AREA_INTERVENTION.csv", private_risk)
    receipt = {"status": "COMPLETE", "units": units, "new_optimizer_updates": 0,
               "diagnostic_code_sha256": c.sha(__file__), "input_cache_identities": input_identities,
               "cumulative_forward_usage_including_interrupted_replays": ledger.totals(),
               "forward_ledger_sha256": c.sha(ledger.path),
               "private_artifact_sha256": _private_hashes(folded_artifacts
                   + sorted((P0_PRIVATE / "area_off").glob("*.npz"))
                   + [P0_PRIVATE / "FROZEN_AREA_INTERVENTION.csv", ledger.path]),
               "target_inputs_or_labels_used": False, "new_checkpoint_selection": False,
               "frozen_area_removal_equals_retrained_B4": False,
               "generator_or_area_scale_search": False,
               "old_EPO_nonpromotion_decision_unchanged": True,
               "public_table_sha256": {name: c.sha(c.PUBLIC / name) for name in
                   ("EPO_ACTIVATION_SUMMARY.csv", "FROZEN_AREA_INTERVENTION.csv")},
               "forward_counts_are_microbatch_calls": True,
               "norms_are_pooled_over_supported_tokens_and_heads_not_independent_batteries": True,
               "exact_empirical_quantiles_no_ratio_threshold_selection": True}
    c.write(c.PUBLIC / "P0_EPO_DIAGNOSTIC.json", receipt)
    return receipt


def run(device="cuda"):
    return {"anchor": run_anchor_diagnostics(), "epo": run_epo_diagnostics(device)}
