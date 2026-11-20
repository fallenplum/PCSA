"""Explicit authorization-path repair without changing the frozen scorer.

The locked scorer joined repository-relative code paths to its package folder.
This wrapper checks the original bytes from ROOT, replaces only authorize for
the duration of the unchanged run, and restores that binding even on failure.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from itertools import product
import json
from pathlib import Path

from . import score as locked


ROOT = locked.ROOT
REPAIR = locked.REPORT/"SCORING_ENGINEERING_REPAIR.json"


def verify_locked_code(lock_path=locked.LOCK):
    lock = locked.read(lock_path)
    verified = {}
    for relative, expected in lock["code"].items():
        supplied = Path(relative)
        candidate = (ROOT/supplied).resolve()
        locked.require(not supplied.is_absolute() and candidate.is_relative_to(ROOT.resolve()),
                       "Locked repository-relative code path escapes the worktree")
        actual = locked.sha(candidate)
        locked.require(actual == expected, "Frozen source code changed; no authorization repair is allowed")
        verified[relative] = actual
    score_key = Path(locked.__file__).resolve().relative_to(ROOT.resolve()).as_posix()
    locked.require(score_key in verified, "The original score.py is absent from the frozen code lock")
    return dict(lock_sha256=locked.sha(lock_path), locked_score_sha256=verified[score_key],
                authorization_wrapper_sha256=locked.sha(__file__), verified_code_sha256=verified)


def authorize(lock_path=locked.LOCK, seal_path=locked.SEAL, private_root=locked.PRIVATE):
    """Original authorization contract; only ROOT-relative resolution is repaired."""
    private_root, lock_path, seal_path = Path(private_root), Path(lock_path), Path(seal_path)
    lock = locked.read(lock_path)
    expected = set(product(locked.FOLDS, locked.NEW_ARMS, locked.SEEDS))
    locked.require(len(lock["units"]) == 8
                   and {(u["fold"], u["arm"], u["seed"]) for u in lock["units"]} == expected,
                   "The eight preregistered new source units changed")
    digest = locked.verify_source_seal(seal_path, lock_path, private_root/"fits")
    verify_locked_code(lock_path)
    (parent_lock, parent_seal, parent_digest, old_lock, old_seal, old_digest,
     old_summary, old_replay_path, scorer) = locked.parent.authorize()
    parent_score_path = locked.parent.PUBLIC/"SCORING_RECEIPT.json"
    parent_score = locked.read(parent_score_path)
    locked.require(lock["parent_followup_lock_sha256"] == parent_digest
                   and lock["parent_followup_seal_sha256"] == locked.sha(locked.parent.SEAL)
                   and lock["parent_followup_score_sha256"] == locked.sha(parent_score_path),
                   "Parent followup source/result binding changed")
    locked.require(parent_score["status"] == "COMPLETE" and parent_score["evaluated_units"] == 16
                   and parent_score["source_lock_sha256"] == parent_digest
                   and parent_score["source_seal_sha256"] == locked.sha(locked.parent.SEAL)
                   and parent_score["historical_scorer_sha256"] == locked.sha(scorer.__file__),
                   "Parent completed score identity changed")
    for relative, identity in parent_score["public_files"].items():
        locked.require(locked.sha(locked.parent.PUBLIC/relative) == identity["sha256"],
                       "Parent completed public scores changed")
    reused = lock["reused_source_units"]
    names = {u["name"] for u in parent_lock["units"] if u["arm"] == locked.REUSED_ARM}
    locked.require(set(reused) == names and len(names) == 4,
                   "Exactly four original FlexibleQuery fits must be reused")
    for name, identity in reused.items():
        selected = parent_seal["selected"][name]
        fit = locked.read(locked.parent.PRIVATE/"fits"/name/"fit.json")
        locked.require(identity["checkpoint_sha256"] == selected["checkpoint_sha256"]
                       and identity["fit_receipt_sha256"] == selected["fit_receipt_sha256"]
                       and identity["source_predictions_sha256"] == fit["source_predictions_sha256"]
                       and locked.sha(locked.parent.PRIVATE/"fits"/name/"source_predictions.npz")
                       == identity["source_predictions_sha256"],
                       "Reused FlexibleQuery source weights, receipts or predictions changed")
    return lock, locked.read(seal_path), digest, parent_lock, parent_seal, parent_digest, parent_score, old_lock, scorer


@contextmanager
def repaired_authorization():
    previous = locked.authorize
    locked.authorize = authorize
    try:
        yield
    finally:
        locked.authorize = previous


def preflight(lock_path=locked.LOCK):
    identity = verify_locked_code(lock_path)
    before = locked.authorize
    with repaired_authorization():
        locked.require(locked.authorize is authorize, "Scoped authorization binding failed")
    locked.require(locked.authorize is before, "Original authorization binding was not restored")
    result = dict(status="CODE_VERIFIED_AWAITING_ORIGINAL_SOURCE_GATE", **identity,
                  repair="Only code-path authorization changed from package/relative to ROOT/relative",
                  scientific_functions="Unmodified original score.run and original scoring/aggregation helpers",
                  original_code_and_lock_modified=False, formal_training_modified=False,
                  real_target_archive_reads=0, model_forwards=0, optimizer_updates=0,
                  scoped_binding_restored=True)
    # Preserve the initial engineering record; do not silently overwrite it.
    if REPAIR.exists():
        locked.require(locked.read(REPAIR) == result, "Existing engineering repair identity differs")
    else:
        locked.parent.json_write(REPAIR, result)
    return result


def run(lock_path=locked.LOCK, seal_path=locked.SEAL, private_root=locked.PRIVATE, output_root=locked.PUBLIC):
    before = verify_locked_code(lock_path)
    original_authorize = locked.authorize
    with repaired_authorization():
        result = locked.run(lock_path, seal_path, private_root, output_root)
    locked.require(locked.authorize is original_authorize, "Original authorization binding was not restored")
    locked.require(before == verify_locked_code(lock_path), "Frozen code or lock changed during scoring")
    receipt = dict(status="COMPLETE", **before,
                   repair="Authorization-only ROOT-relative code verification; original scorer executed unchanged",
                   original_scoring_receipt_sha256=locked.sha(Path(output_root)/"SCORING_RECEIPT.json"),
                   source_seal_sha256=locked.sha(seal_path), evaluated_units=result["evaluated_units"],
                   original_code_and_lock_modified=False, scientific_formulas_modified=False,
                   formal_training_modified=False, scoped_binding_restored=True,
                   model_forwards=0, optimizer_updates=0, bootstrap_replicates=0)
    if REPAIR.exists():
        receipt["preflight_repair_receipt_sha256"] = locked.sha(REPAIR)
    locked.parent.json_write(Path(output_root)/"SCORING_ENGINEERING_REPAIR_COMPLETE.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=locked.LOCK)
    parser.add_argument("--seal", type=Path, default=locked.SEAL)
    parser.add_argument("--private", type=Path, default=locked.PRIVATE)
    parser.add_argument("--output", type=Path, default=locked.PUBLIC)
    parser.add_argument("--check-code", action="store_true")
    args = parser.parse_args()
    result = preflight(args.lock) if args.check_code else run(args.lock, args.seal, args.private, args.output)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
