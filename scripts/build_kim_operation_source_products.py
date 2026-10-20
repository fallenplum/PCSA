"""One-shot, bounded Kim source extraction. No models or scaler fitting.

Private products retain source identities/measurements. Public receipts contain
only aggregate support, byte accounting and opaque artifact hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import kim_operation_source_data as data


def write(path, value):
    data.write_json_new(path, value)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def selection(cases):
    # Protocol metadata only: fixed first-category alphabetical F,H,L,M; first
    # source-directory alias per category. Never use measurements for this choice.
    selected = []
    if {c["order"][0] for c in cases} != set("FHLM"):
        raise ValueError("PILOT_FIRST_CATEGORY_CONTRACT")
    for category in ("F", "H"):
        selected.append(min((c for c in cases if c["order"][0] == category), key=lambda c: c["uid"]))
    if len(selected) != 2:
        raise ValueError("PILOT_REQUIRES_TWO_DISTINCT_FIRST_CATEGORIES")
    return selected


def freeze_scope(metadata_path, archive, destination, mode, clock_policy="strict"):
    if mode not in ("pilot", "full"):
        raise ValueError("INVALID_PRODUCT_MODE")
    if clock_policy not in ("strict", "record_order"):
        raise ValueError("INVALID_CLOCK_POLICY")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    metadata = read(metadata_path)
    archive = Path(archive)
    if data.sha256_file(archive) != metadata["archive_sha256"] or metadata["archive_sha256"] != data.ARCHIVE_SHA256:
        raise ValueError("ARCHIVE_SCOPE_IDENTITY")
    cases = selection(metadata["cases"]) if mode == "pilot" else metadata["cases"]
    scope = dict(schema="KIM_SOURCE_PRODUCTS_V1" if clock_policy == "strict" else "KIM_RECORD_ORDER_PRODUCTS_V2", mode=mode,
                 clock_policy=clock_policy,
                 physical_chronology_certified=False,
                 private_archive=str(archive), archive_sha256=data.ARCHIVE_SHA256,
                 metadata_sha256=data.sha256_file(metadata_path),
                 script_sha256=data.sha256_file(__file__),
                 extractor_sha256=data.sha256_file(data.__file__),
                 selected_cases=cases, max_case_bytes=data.MAX_CASE_BYTES,
                 max_case_rows=data.MAX_CASE_ROWS,
                 total_byte_upper_bound=min(sum(c["uncompressed_bytes"] for c in cases), len(cases)*data.MAX_CASE_BYTES),
                 max_total_rows=len(cases)*data.MAX_CASE_ROWS,
                 dynamic_members_permitted=0, shared_fits_permitted=0,
                 scaler_fits_permitted=0, optimizer_updates_permitted=0,
                 support_gate=dict(all_selected_prefixes_valid=True,
                                   no_case_removal=True, minimum_future_points_per_cell=2,
                                   require_no_partial_reads=True),
                 pilot_selection="alphabetical first category F,H; minimum directory alias in each")
    write(destination/"PRIVATE_SCOPE.json", scope)
    public = {k: scope[k] for k in ("schema", "mode", "clock_policy", "physical_chronology_certified", "archive_sha256", "metadata_sha256",
              "script_sha256", "extractor_sha256", "max_case_bytes", "max_case_rows",
              "total_byte_upper_bound", "max_total_rows", "dynamic_members_permitted",
              "shared_fits_permitted", "scaler_fits_permitted", "optimizer_updates_permitted", "support_gate")}
    public.update(selected_cell_count=len(cases), private_scope_sha256=data.sha256_file(destination/"PRIVATE_SCOPE.json"))
    write(destination/"PUBLIC_SCOPE.json", public)
    return public


def save_case(root, case, result):
    directory = root / case["uid"]
    directory.mkdir()
    inputs, targets = result["inputs"], result["targets"]
    q_mask = np.asarray([inputs["capacity_history_mask"]], bool)
    di_mask = np.asarray([inputs["diagnostic_mask"]], bool)
    arrays = dict(q_history=np.asarray([[np.nan if v is None else v for v in inputs["capacity_history_Ah"]]], float),
                  q_mask=q_mask,
                  di=np.asarray([[np.nan if v is None else v for v in inputs["diagnostic_mV"]]], float),
                  di_mask=di_mask,
                  past_plan=np.asarray([inputs["past_plan"]], int), future_plan=np.asarray([inputs["future_plan"]], int))
    np.savez_compressed(directory/"INPUTS.npz", **arrays)
    np.savez_compressed(directory/"TARGETS.npz",
                        capacity_Ah=np.asarray([[np.nan if v is None else v for v in targets["capacity_Ah"]]], float),
                        mask=np.asarray([targets["mask"]], bool))
    write(directory/"AUDIT.json", result["audit"])
    record = dict(uid=case["uid"], group=case["group"], order=case["order"], rep=case["rep"],
                  first_category=case["order"][0],
                  prefix_input_path=f'{case["uid"]}/INPUTS.npz', target_path=f'{case["uid"]}/TARGETS.npz',
                  input_sha256=data.sha256_file(directory/"INPUTS.npz"), target_sha256=data.sha256_file(directory/"TARGETS.npz"),
                  audit_sha256=data.sha256_file(directory/"AUDIT.json"))
    return record


def execute(destination, published_scope_sha256):
    root = Path(destination)
    public_path = root/"PUBLIC_SCOPE.json"
    if data.sha256_file(public_path) != published_scope_sha256:
        raise ValueError("PUBLISHED_SCOPE_HASH_MISMATCH")
    scope = read(root/"PRIVATE_SCOPE.json")
    public = read(public_path)
    if data.sha256_file(root/"PRIVATE_SCOPE.json") != public["private_scope_sha256"]:
        raise ValueError("PRIVATE_SCOPE_HASH_MISMATCH")
    if scope["script_sha256"] != data.sha256_file(__file__) or scope["extractor_sha256"] != data.sha256_file(data.__file__):
        raise ValueError("CODE_CHANGED_AFTER_READ_SCOPE")
    write(root/"EXECUTION_CLAIM.json", dict(scope_sha256=published_scope_sha256, single_attempt=True))
    products = root/"products"
    products.mkdir()
    records, support, ledgers = [], [], []
    try:
        for case in scope["selected_cases"]:
            result = data.read_case(scope["private_archive"], case,
                                    max_bytes=scope["max_case_bytes"], max_rows=scope["max_case_rows"],
                                    clock_policy=scope["clock_policy"])
            record = save_case(products, case, result)
            records.append(record)
            ledger = result["audit"]["read_ledger"]
            ledgers.append(ledger)
            s = dict(prefix_valid=result["audit"]["prefix"]["status"] == "PASS_PREFIX",
                     q_points=sum(result["inputs"]["capacity_history_mask"]),
                     di_points=sum(result["inputs"]["diagnostic_mask"]),
                     target_points=sum(result["targets"]["mask"]),
                     clock_backward_count=result["audit"]["prefix"].get("clock_backward_count", 0),
                     max_clock_backward_seconds=result["audit"]["prefix"].get("max_clock_backward_seconds", 0.0),
                     partial=result["audit"].get("partial_reason") is not None,
                     target_issues=result["audit"]["targets"]["issues"])
            support.append(s)
            if sum(x["returned_uncompressed_bytes"] for x in ledgers) > scope["total_byte_upper_bound"]:
                raise ValueError("TOTAL_READ_BYTE_BUDGET")
            if not s["prefix_valid"] or s["partial"] or s["target_issues"] or s["target_points"] < 2:
                raise ValueError("FIXED_SUPPORT_GATE_NOT_MET")
        write(products/"CASES.json", records)
        write(products/"PRODUCTS_COMPLETION.json", dict(status="PASS", source_cells=len(records),
              source_groups=len({c["group"] for c in records}),
              cases_sha256=data.sha256_file(products/"CASES.json"),
              source_scope_sha256=published_scope_sha256, mode=scope["mode"],
              clock_policy=scope["clock_policy"], physical_chronology_certified=False))
        receipt = dict(status="PASS_SOURCE_PRODUCTS", mode=scope["mode"], cells=len(records),
                       schema=scope["schema"], clock_policy=scope["clock_policy"], physical_chronology_certified=False,
                       groups=len({c["group"] for c in records}),
                       prefix_capacity_points=sum(x["q_points"] for x in support),
                       diagnostic_points=sum(x["di_points"] for x in support),
                       future_capacity_points=sum(x["target_points"] for x in support),
                       all_prefixes_eligible=all(x["prefix_valid"] for x in support),
                       cells_with_clock_backward_events=sum(x["clock_backward_count"] > 0 for x in support),
                       clock_backward_events=sum(x["clock_backward_count"] for x in support),
                       maximum_clock_backward_seconds=max(x["max_clock_backward_seconds"] for x in support),
                       returned_uncompressed_bytes=sum(x["returned_uncompressed_bytes"] for x in ledgers),
                       record_rows_returned=sum(x["record_rows_returned"] for x in ledgers),
                       dynamic_members_opened=0, fits=0, scaler_fits=0, optimizer_updates=0,
                       source_cases_sha256=data.sha256_file(products/"CASES.json"),
                       source_scope_sha256=published_scope_sha256,
                       product_manifest_sha256=hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
                       CRC_recomputed_members=sum(x["member_CRC_recomputed"] for x in ledgers))
        write(root/"PUBLIC_RECEIPT.json", receipt)
        return receipt
    except Exception as exc:
        failure = dict(status="FAILED_NO_RETRY", error_class=type(exc).__name__, error=str(exc),
                       completed_cells=len(records), support=support, ledgers=ledgers,
                       failing_read_ledger=getattr(exc, "read_ledger", None),
                       partial_result=getattr(exc, "partial_result", None))
        write(root/"PRIVATE_FAILURE.json", failure)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "execute"))
    parser.add_argument("--destination", required=True)
    parser.add_argument("--metadata")
    parser.add_argument("--archive")
    parser.add_argument("--mode", choices=("pilot", "full"))
    parser.add_argument("--clock-policy", choices=("strict", "record_order"), default="strict")
    parser.add_argument("--published-scope-sha256")
    args = parser.parse_args()
    if args.action == "freeze":
        receipt = freeze_scope(args.metadata, args.archive, args.destination, args.mode, args.clock_policy)
    else:
        receipt = execute(args.destination, args.published_scope_sha256)
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
