"""One-shot source-mask qualification, never a dataset/model training entry."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.hcr_v1 import data

PUBLIC = ROOT / "results/hcr_v1/P0"
PRIVATE = ROOT / "outputs/hcr_v1/P0"
LOCK = ROOT / "configs/hcr_v1/p0_read_lock.json"
BOUND = ("scripts/hcr_v1/data.py", "scripts/hcr_v1/qualify_masks.py",
         "tests/test_hcr_v1_data.py", "research/hcr_v1/P0_READ_PROTOCOL.md")


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def plan():
    profile = data.json_read(PRIVATE / "READ_PROFILE.json")
    corpus = Path(profile["corpus"])
    data.need(data.sha(corpus) == "431eedc5b6a93f1d43a3fe7671a2873a3469faa12cfcefa5cd34d282939c997d",
              "ORIGINAL_L_CORPUS_REQUIRED")
    splits = {fold: data.sha(path) for fold, path in profile["splits"].items()}
    data.need(set(splits) == {"HUST", "Stanford_2"}, "ONLY_TWO_SOURCE_TASKS_ALLOWED")
    write_new(LOCK, {"status": "FROZEN_P0_SOURCE_MASK_READ", "base_sha": "0d7ced3792f555cec10cda69c512bce9ad008246",
        "corpus_sha256": data.sha(corpus), "split_sha256": splits,
        "private_profile_sha256": data.sha(PRIVATE / "READ_PROFILE.json"),
        "source_sha256": {name: data.sha(ROOT / name) for name in BOUND},
        "allowed_numeric_fields": ["cycle_attn_mask", "trajectory_mask"],
        "allowed_identity_fields": sorted(data.IDENTITY_FIELDS),
        "allowed_numeric_roles": ["train", "val"], "outer_numeric_rows_allowed": 0,
        "model_forwards_allowed": 0, "target_value_decodes_allowed": 0,
        "optimizer_updates_allowed": 0, "scientific_scope": "L_retrospective_stored_masks_not_raw_causal_audit"})
    print(json.dumps({"status": "FROZEN_P0_SOURCE_MASK_READ", "lock_sha256": data.sha(LOCK),
                      "array_decodes": 0, "optimizer_updates": 0}))


def run():
    lock = data.json_read(LOCK)
    data.need(lock["status"] == "FROZEN_P0_SOURCE_MASK_READ" and
              all(data.sha(ROOT / p) == s for p, s in lock["source_sha256"].items()), "FROZEN_READER_CHANGED")
    data.need(data.sha(PRIVATE / "READ_PROFILE.json") == lock["private_profile_sha256"], "PROFILE_CHANGED")
    profile = data.json_read(PRIVATE / "READ_PROFILE.json")
    data.need(data.sha(profile["corpus"]) == lock["corpus_sha256"] and
              all(data.sha(profile["splits"][fold]) == s for fold, s in lock["split_sha256"].items()),
              "FROZEN_INPUT_BYTES_CHANGED")
    write_new(PRIVATE / "READ_CLAIM.json", {"status": "CLAIMED_NO_AUTOMATIC_REREAD", "lock_sha256": data.sha(LOCK)})
    public, failures, memberships = [], {}, {}
    for fold in ("HUST", "Stanford_2"):
        roles = data.source_roles(profile["corpus"], profile["splits"][fold])
        data.need(roles.fold == fold, "FOLD_METADATA_CHANGED")
        check, failed = data.source_mask_qualification(profile["corpus"], roles)
        public.append(check)
        failures[fold] = failed
        memberships[fold] = {"names": list(roles.names), "domains": list(roles.domains),
                             "train": list(roles.train), "val": list(roles.val), "source": list(roles.source)}
    write_new(PRIVATE / "SOURCE_MEMBERSHIP.json", memberships)
    write_new(PRIVATE / "MASK_FAILURES.json", failures)
    result = {"status": "PASS_SOURCE_STORED_MASK_CONTRACT" if not any(failures.values())
                        else "STOP_STORED_MASK_CONTRACT_INCONSISTENCY", "folds": public,
              "read_lock_sha256": data.sha(LOCK), "corpus_sha256": lock["corpus_sha256"],
              "split_sha256": lock["split_sha256"],
              "identity_array_member_decodes": 6, "source_mask_array_row_decodes": sum(
                  2 * item["source_batteries"] for item in public),
              "outer_numeric_rows_decoded": 0, "raw_curve_rows_decoded": 0,
              "target_values_decoded": 0, "weight_deserializations": 0,
              "model_forwards": 0, "optimizer_updates": 0,
              "raw_prefix_causality": "NOT_ESTABLISHED_WITH_REACHABLE_TONGJI_COUNTEREXAMPLE",
              "new_formal_fits": 0}
    write_new(PUBLIC / "MASK_QUALIFICATION.json", result)
    write_new(PRIVATE / "DONE.json", {"status": result["status"], "result_sha256": data.sha(PUBLIC / "MASK_QUALIFICATION.json"),
        "membership_sha256": data.sha(PRIVATE / "SOURCE_MEMBERSHIP.json"),
        "failures_sha256": data.sha(PRIVATE / "MASK_FAILURES.json"), "read_lock_sha256": data.sha(LOCK)})
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("plan", "run"))
    args = parser.parse_args()
    (plan if args.mode == "plan" else run)()
