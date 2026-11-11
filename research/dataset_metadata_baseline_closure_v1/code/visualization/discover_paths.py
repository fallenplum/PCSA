"""Bounded metadata discovery for authenticated PCSA predictions.

Only explicitly supplied experiment roots are searched. Prediction archive
members are inventoried without decoding NPY arrays. The output is private.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


ARRAY_PATTERNS = (
    "evaluations/*/target.npz",
    "evaluations/*/test.npz",
    ".cache/*/evaluations/*/target.npz",
    ".cache/*/evaluations/*/test.npz",
    ".cache/viq_only_10lodo_v1/extensions/*/evaluations/*/target.npz",
    ".cache/viq_only_10lodo_v1/extensions/*/evaluations/*/test.npz",
    "references/*/target.npz",
    "references/*/*/target.npz",
)
RECEIPT_PATTERNS = (
    "results/*/evaluation_receipts/*.json",
    "evaluation_receipts/*.json",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(roots, hash_arrays=False):
    arrays = {}
    receipts = {}
    for root in roots:
        root = root.resolve(strict=True)
        for pattern in ARRAY_PATTERNS:
            for path in root.glob(pattern):
                actual = path.resolve(strict=True)
                if not actual.is_relative_to(root) or not actual.is_file():
                    raise RuntimeError("DISCOVERY_PATH_ESCAPES_EXPLICIT_ROOT")
                if str(actual) in arrays:
                    continue
                with zipfile.ZipFile(actual) as archive:
                    members = [row.filename for row in archive.infolist()]
                    if len(members) != len(set(members)):
                        raise RuntimeError("DUPLICATE_NPZ_MEMBER")
                arrays[str(actual)] = dict(
                    unit_directory=actual.parent.name,
                    name=actual.name,
                    bytes=actual.stat().st_size,
                    members=members,
                    sha256=sha256(actual) if hash_arrays else None,
                    target_values_decoded=False,
                )
        for pattern in RECEIPT_PATTERNS:
            for path in root.glob(pattern):
                actual = path.resolve(strict=True)
                if not actual.is_relative_to(root) or not actual.is_file():
                    raise RuntimeError("DISCOVERY_RECEIPT_ESCAPES_EXPLICIT_ROOT")
                data = json.loads(actual.read_text(encoding="utf-8"))
                receipts[str(actual)] = dict(
                    sha256=sha256(actual),
                    status=data.get("status"),
                    unit=data.get("unit"),
                    arm=data.get("arm"),
                    fold=data.get("fold"),
                    seed=data.get("seed"),
                    output_roles=sorted(data.get("outputs", {})),
                    outputs={
                        role: {
                            key: output.get(key)
                            for key in (
                                "archive_sha256",
                                "scaler_sha256",
                                "cells",
                                "archive_binding_key",
                            )
                        }
                        for role, output in data.get("outputs", {}).items()
                    },
                    source_selection_seal_sha256=data.get(
                        "source_selection_seal_sha256"
                    ),
                    target_used_for_selection=data.get("target_used_for_selection"),
                    evaluator_sha256=data.get("evaluator_sha256"),
                )
    return dict(
        status="METADATA_DISCOVERY_ONLY_REQUIRES_UNIT_AUTHENTICATION",
        prediction_arrays=arrays,
        evaluation_receipts=receipts,
        target_arrays_decoded=0,
        training_updates=0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hash-arrays", action="store_true")
    args = parser.parse_args()
    result = inventory(args.root, args.hash_arrays)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "arrays": len(result["prediction_arrays"]),
                "receipts": len(result["evaluation_receipts"]),
            }
        )
    )


if __name__ == "__main__":
    main()
