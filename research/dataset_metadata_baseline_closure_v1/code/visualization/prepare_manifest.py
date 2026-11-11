"""Build a private replay manifest from real receipts and bounded inventory.

This verifies file identities and source-selection chains, without decoding any
target arrays. Missing artifacts remain pending. Source adaptation validity is
inherited from the experiment's approved protocol, not inferred from accuracy.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

from draft_from_existing_aggregates import BASELINE_NAMES
from scoring import (
    DOMAINS,
    SEEDS,
    file_sha,
    read_json,
    write_json,
    verify_samba_numerical_certificate,
)


def entry(path):
    return dict(path=str(path.resolve(strict=True)), sha256=file_sha(path))


def source_chain(receipt_path, receipt):
    stage = receipt_path.parent.parent
    name = receipt["unit"]["name"]
    fit = stage / "fits" / (name + ".json")
    candidates = [
        stage / name
        for name in (
            "SOURCE_SELECTIONS_SEALED.json",
            "ALL_SOURCE_SELECTIONS_SEALED.json",
        )
    ]
    for seal_path in candidates:
        if not seal_path.is_file() or file_sha(seal_path) != receipt.get(
            "source_selection_seal_sha256"
        ):
            continue
        if not fit.is_file():
            return None, "SOURCE_FIT_RECEIPT_MISSING"
        seal, fit_data = read_json(seal_path), read_json(fit)
        if seal.get("fit_receipt_sha256", {}).get(name) != file_sha(fit):
            return None, "SOURCE_SEAL_FIT_BINDING_CHANGED"
        if fit_data.get("selected_checkpoint_sha256") != receipt.get(
            "selected_checkpoint_sha256"
        ):
            return None, "SELECTED_CHECKPOINT_BINDING_CHANGED"
        return dict(
            source_selection_seal=entry(seal_path), fit_receipt=entry(fit)
        ), None
    return None, "MATCHING_ORIGINAL_SOURCE_SEAL_MISSING"


def build(
    inventory_path,
    cohort_path,
    support_path,
    preference_roots=(),
    samba_identity=None,
    source_certificates=(),
):
    inventory = read_json(inventory_path)
    archive_index = defaultdict(list)
    normalized_archive_index = defaultdict(list)
    normalize = lambda name: re.sub(r"[^a-z0-9]", "", name.lower()).replace("outer", "")
    for text, metadata in inventory["prediction_arrays"].items():
        path = Path(text)
        if path.is_file():
            archive_index[metadata["unit_directory"]].append(path)
            normalized_archive_index[normalize(metadata["unit_directory"])].append(path)
    roots = [p.resolve() for p in preference_roots]
    receipts = list(inventory["evaluation_receipts"])
    receipts.sort(
        key=lambda text: (
            next(
                (
                    i
                    for i, root in enumerate(roots)
                    if Path(text).resolve().is_relative_to(root)
                ),
                len(roots),
            ),
            text,
        )
    )
    certified = {}
    for certificate_path in source_certificates:
        certificate = read_json(certificate_path)
        maps = {}
        historical_units = certificate.get("units")
        if isinstance(historical_units, list):
            if not (
                certificate.get("status") == "PASS"
                and certificate.get("new_optimizer_updates") == 0
                and certificate.get("arrays_replayed", 0) >= len(historical_units)
                and certificate.get("independent_checks", 0) > 0
            ):
                raise ValueError("HISTORICAL_EXPORT_CERTIFICATE_NOT_VERIFIED")
            maps.update(
                {
                    str(i): row["evaluation_receipt_sha256"]
                    for i, row in enumerate(historical_units)
                }
            )
        elif certificate.get("all_included_arrays_verified") is not True:
            raise ValueError("EXISTING_ARRAY_CERTIFICATE_NOT_VERIFIED")
        for field in (
            "target_evaluation_receipt_sha256",
            "evaluation_receipt_sha256",
            "SR_reference_evaluation_receipt_sha256",
        ):
            maps.update(certificate.get(field, {}))
        for digest in maps.values():
            certified[digest] = entry(certificate_path)
    grouped, pending, used = defaultdict(list), [], set()
    for text in receipts:
        path = Path(text)
        data = read_json(path)
        unit = data.get("unit", {})
        model, fold, seed = unit.get("arm"), unit.get("fold"), unit.get("seed")
        if model not in BASELINE_NAMES and model not in ("SR-111", "SambaMixer-VIQ"):
            continue
        if fold not in DOMAINS or seed not in SEEDS or data.get("status") != "COMPLETE":
            continue
        key = (model, fold, int(seed))
        if key in used:
            continue
        output_role = "target" if "target" in data.get("outputs", {}) else "test"
        expected = data.get("outputs", {}).get(output_role, {}).get("archive_sha256")
        candidates = archive_index.get(unit["name"], [])
        candidates = list(
            dict.fromkeys(
                candidates + normalized_archive_index.get(normalize(unit["name"]), [])
            )
        )
        selected = next((p for p in candidates if file_sha(p) == expected), None)
        chain, reason = source_chain(path, data)
        if file_sha(path) in certified:
            chain = dict(source_selection_certificate=certified[file_sha(path)])
        if selected is None or chain is None:
            pending.append(
                dict(
                    model=model,
                    fold=fold,
                    seed=seed,
                    reason="TARGET_ARCHIVE_NOT_DISCOVERED"
                    if selected is None
                    else reason,
                )
            )
            continue
        grouped[model].append(
            dict(
                fold=fold,
                seed=int(seed),
                archive=entry(selected),
                receipt=entry(path),
                output_role=output_role,
                lock_sha256=data.get("lock_sha256"),
                **chain,
            )
        )
        used.add(key)
    pending_by_key = {
        (row["model"], row["fold"], row["seed"]): row
        for row in pending
        if (row["model"], row["fold"], row["seed"]) not in used
    }
    for model in grouped:
        for fold in DOMAINS:
            for seed in SEEDS:
                key = (model, fold, seed)
                if key not in used and key not in pending_by_key:
                    pending_by_key[key] = dict(
                        model=model,
                        fold=fold,
                        seed=seed,
                        reason="EVALUATION_RECEIPT_OR_ARCHIVE_NOT_DISCOVERED",
                    )
    pending = list(pending_by_key.values())
    models = []
    for model, units in sorted(grouped.items()):
        locks = sorted({u["lock_sha256"] for u in units if u["lock_sha256"]})
        identity = hashlib.sha256(
            json.dumps(
                dict(model=model, original_protocol_lock_sha256=locks), sort_keys=True
            ).encode()
        ).hexdigest()
        complete = {(u["fold"], u["seed"]) for u in units} == {
            (d, s) for d in DOMAINS for s in SEEDS
        }
        item = dict(
            name=model,
            role="main" if model == "SR-111" else "baseline",
            status="CERTIFIED_COMPLETE" if complete else "PENDING_MISSING_ARTIFACTS",
            algorithm_identity=identity,
            identity_scope="approved canonical model family and original protocol lock set",
            units=[dict(u, algorithm_identity=identity) for u in units],
        )
        if model == "SambaMixer-VIQ":
            if samba_identity is None:
                item["status"] = "PENDING_COMMON_APPROVED_FINAL_NUMERICAL_ALGORITHM"
            else:
                try:
                    numerical = verify_samba_numerical_certificate(
                        read_json(samba_identity), item["units"]
                    )
                except RuntimeError as error:
                    item["status"] = "PENDING_COMMON_APPROVED_FINAL_NUMERICAL_ALGORITHM"
                    item["numerical_acceptance_pending_reason"] = str(error)
                else:
                    item["numerical_compat_identity"] = numerical
                    for row in item["units"]:
                        row["numerical_compat_identity"] = numerical
                    item["numerical_compat_certificate"] = entry(samba_identity)
        models.append(item)
    return dict(
        schema_version=1,
        final_candidate_pool_sealed=False,
        domains=list(DOMAINS),
        seeds=list(SEEDS),
        cohort_manifest=entry(cohort_path),
        source_query_support=entry(support_path),
        models=models,
        pending_artifacts=pending,
        discovery_inventory_sha256=file_sha(inventory_path),
        target_arrays_decoded=0,
        training_updates=0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--source-support", type=Path, required=True)
    parser.add_argument("--prefer-receipt-root", type=Path, action="append", default=[])
    parser.add_argument("--samba-approved-numerical-certificate", type=Path)
    parser.add_argument(
        "--source-chain-certificate", type=Path, action="append", default=[]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(
        args.inventory,
        args.cohort,
        args.source_support,
        args.prefer_receipt_root,
        args.samba_approved_numerical_certificate,
        args.source_chain_certificate,
    )
    write_json(args.output, result)
    print(
        json.dumps(
            dict(
                models=[
                    dict(model=m["name"], status=m["status"], units=len(m["units"]))
                    for m in result["models"]
                ],
                pending=len(result["pending_artifacts"]),
            )
        )
    )


if __name__ == "__main__":
    main()
