"""Read-only verification of existing evidence and local retained N46 weights.

No dataset/model imports, training, inference, selection or old artifact writes.
Only the separate archival receipt is written after all integrity checks pass.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "report/n46/RESEARCH_HOLD_INTEGRITY_20261017.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def contained(path):
    path = path.resolve()
    require(path.is_relative_to(ROOT), f"Path outside workspace: {path}")
    return path


def main():
    policy_path = ROOT / "status/N46_RESEARCH_HOLD.json"
    policy = read(policy_path)
    old_report = ROOT / "report/n46"
    delivery = read(old_report / "DELIVERY_MANIFEST.json")
    verification = read(old_report / "DELIVERY_VERIFICATION.json")
    require(verification["status"] == "PASS", "Original delivery was not verified")
    require(policy["n46_c_authorized"] is False and policy["n47_training_matrix_authorized"] is False,
            "Research hold missing")
    for relative, expected in delivery["artifact_sha256"].items():
        path = contained(ROOT / relative)
        require(path.is_file() and sha(path) == expected, f"Original artifact changed: {relative}")
    for name, expected in (("N46_EXECUTION_LOCK.json", policy["original_execution_lock_sha256"]),
                           ("N46_E02_EXECUTION_LOCK.json", policy["e02_execution_lock_sha256"])):
        require(sha(ROOT / "configs" / name) == expected, f"Execution identity changed: {name}")
    require(sorted(p.name for p in (ROOT / "results/n46").iterdir() if p.is_dir()) == ["S"],
            "N46 has a phase outside the archived S screen")
    counts = Counter()
    weights = []
    run_identities = []
    for marker in sorted((ROOT / "results/n46/S").rglob("DONE.json")):
        done = read(marker)
        manifest = read(marker.parent / "run_manifest.json")
        require(done["status"] == manifest["status"] == "COMPLETE", f"Incomplete run: {marker}")
        require(done["lock_sha256"] == manifest["lock_sha256"], f"Run lock mismatch: {marker}")
        for relative, expected in done["artifact_sha256"].items():
            require(sha(contained(marker.parent / relative)) == expected, f"Run artifact changed: {marker}/{relative}")
        variant = marker.relative_to(ROOT / "results/n46/S").parts[0]
        counts[variant] += 1
        run_identities.append({"run": marker.parent.relative_to(ROOT).as_posix(),
                               "lock_sha256": manifest["lock_sha256"],
                               "source_identity": manifest.get("implementation_revision"),
                               "done_sha256": sha(marker)})
        if variant == "RIDGE":
            continue
        for field, digest_field in (("checkpoint_path", "selected_checkpoint_file_sha256"),
                                    ("budget40_checkpoint_path", "budget40_checkpoint_file_sha256")):
            path = contained(Path(manifest[field]))
            actual = sha(path)
            require(actual == manifest[digest_field], f"Retained weight changed: {path}")
            if field == "checkpoint_path":
                require(actual == done[digest_field], f"DONE checkpoint identity mismatch: {path}")
            weights.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
                            "sha256": actual, "kind": field, "lock_sha256": manifest["lock_sha256"]})
    require(sum(counts.values()) == 56 and counts["RIDGE"] == 4, "Completed scope changed")
    require(len(weights) == 104, "Expected 52 selected and 52 budget40 weights")
    previous = read(RECEIPT) if RECEIPT.exists() else None
    if previous:
        require(previous["weight_inventory"] == weights, "Retained weight inventory changed since archival")
    payload = {
        "status": "PASS", "decision_date": policy["decision_date"],
        "verification_scope": "existing artifact and checkpoint byte integrity only; not new experimental evidence",
        "evidence_commit": policy["existing_evidence_commit"],
        "policy_sha256": sha(policy_path),
        "decision_document_sha256": sha(ROOT / policy["decision_document"]),
        "verifier_sha256": sha(Path(__file__)),
        "original_delivery_manifest_sha256": sha(old_report / "DELIVERY_MANIFEST.json"),
        "original_delivery_verification_sha256": sha(old_report / "DELIVERY_VERIFICATION.json"),
        "original_artifacts_verified": len(delivery["artifact_sha256"]),
        "completed_runs_by_variant": dict(sorted(counts.items())),
        "selected_checkpoints_verified": len(weights) // 2,
        "budget40_checkpoints_verified": len(weights) // 2,
        "weight_inventory": weights, "run_execution_identities": run_identities,
        "original_artifacts_modified": False, "training_run": False,
        "model_inference_run": False, "raw_data_loaded": False,
        "new_split_created": False, "n46_c_run": False, "n47_matrix_created": False,
        "remote_weight_binary_backup_claimed": False,
        "selected_tensor_content_rechecked": False,
        "existing_tensor_verification": "Original delivery PASS retained; this pass hashes file bytes only"
    }
    RECEIPT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k not in ("weight_inventory", "run_execution_identities")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
