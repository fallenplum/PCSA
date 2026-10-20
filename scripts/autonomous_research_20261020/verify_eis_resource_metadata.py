"""Verify saved public metadata and Git directory objects without network/data IO."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    args = parser.parse_args()
    root = args.metadata.resolve()
    ledger = json.loads((root / "ACQUISITION.json").read_bytes())
    expected_names = ["zenodo_record", "official_commit", "official_tree"]
    if ledger["status"] != "COMPLETE_METADATA_ONLY" or [x["name"] for x in ledger["attempts"]] != expected_names:
        raise ValueError("metadata acquisition is not complete in its fixed order")
    documents = {}
    for item in ledger["attempts"]:
        body = (root / (item["name"] + ".json")).read_bytes()
        if item["status"] != "COMPLETE" or len(body) > 1_048_576 or hashlib.sha256(body).hexdigest() != item["sha256"]:
            raise ValueError("metadata hash, status, or response cap mismatch")
        documents[item["name"]] = json.loads(body)
    record, commit, tree = [documents[x] for x in expected_names]
    if record["id"] != 6645536 or record["metadata"]["license"]["id"] != "cc-by-4.0" or record["metadata"]["access_right"] != "open":
        raise ValueError("unexpected resource identity, license, or access")
    entries = tree["tree"]
    if tree.get("truncated") or len({x["path"] for x in entries}) != len(entries):
        raise ValueError("incomplete or duplicate repository entries")
    directory_checks = []
    for directory in [""] + [x["path"] for x in entries if x["type"] == "tree"]:
        children = []
        for item in entries:
            parent, _, name = item["path"].rpartition("/")
            if parent == directory:
                key = (name + ("/" if item["type"] == "tree" else "")).encode()
                body = str(int(item["mode"])).encode() + b" " + name.encode() + b"\0" + bytes.fromhex(item["sha"])
                children.append((key, body))
        content = b"".join(body for _, body in sorted(children))
        actual = hashlib.sha1(b"tree " + str(len(content)).encode() + b"\0" + content).hexdigest()
        expected = commit["commit"]["tree"]["sha"] if not directory else next(x["sha"] for x in entries if x["path"] == directory)
        directory_checks.append({"directory": directory or "<root>", "computed_sha1": actual, "expected_sha1": expected, "matches": actual == expected})
    if not all(x["matches"] for x in directory_checks):
        raise ValueError("Git directory objects do not reproduce fixed commit tree")
    result = {
        "status": "PASS_METADATA_ONLY", "metadata_hashes_checked": 3,
        "commit": commit["sha"], "commit_tree": commit["commit"]["tree"]["sha"],
        "tree_response_sha_field": tree["sha"], "directory_checks": directory_checks,
        "license": "cc-by-4.0", "data_archive_files": len(record["files"]),
        "declared_archive_bytes": sum(x["size"] for x in record["files"]),
        "data_asset_requests": 0, "source_blob_requests": 0, "model_calls": 0,
        "limitation": "Directory hashes certify metadata linkage, not source contents, dataset integrity, labels, or forecast availability.",
    }
    output = root / "METADATA_VERIFICATION.json"
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "metadata_hashes_checked": 3, "directory_objects_checked": len(directory_checks), "data_asset_requests": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
