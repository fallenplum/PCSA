"""Adapt the Direct receipt's field name in memory, preserving scorer checks."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
import sys

from assemble_manifest import LOCK_SHA


UPSTREAM_SHA = "cc8d42158c104bdc289b2ee5f23f4e38893983ccabf445aaf69aa35ec226ba6f"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_upstream(root):
    root = Path(root).resolve(strict=True)
    source = root / "run_visualization.py"
    require(hashlib.sha256(source.read_bytes()).hexdigest() == UPSTREAM_SHA,
            "AUTHENTICATED_SHARED_RENDERER_CHANGED")
    sys.path.insert(0, str(root))
    specification = importlib.util.spec_from_file_location("pcsa_shared_renderer_for_direct", source)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


@contextmanager
def direct_receipt_schema(module):
    """Reuse the original support, units, and native-metric verification body."""
    original_verifier = module.verify_receipt_risks

    def verify(unit, rows, data):
        if unit.get("receipt_risk_schema") != "direct_native_metrics_v1":
            return original_verifier(unit, rows, data)
        original_reader = module.read_json
        receipt_path = Path(unit["receipt_path"]).resolve(strict=True)
        receipt = original_reader(receipt_path)
        require(receipt["unit"]["arm"] == "Mamba3-Direct"
                and receipt["lock_sha256"] == LOCK_SHA
                and receipt["status"] == "COMPLETE"
                and receipt["target_used_for_selection"] is False,
                "ONLY_FROZEN_DIRECT_NATIVE_METRICS_SCHEMA_ACCEPTED")
        role = unit.get("output_role", "target")
        output = receipt["outputs"][role]
        require(isinstance(output.get("metrics"), dict)
                and ("scoring" not in output or output["scoring"] == output["metrics"]),
                "DIRECT_NATIVE_METRICS_MISSING_OR_CONFLICTING")
        canonical = deepcopy(receipt)
        canonical["outputs"][role]["scoring"] = canonical["outputs"][role]["metrics"]

        def read_canonical(path):
            require(Path(path).resolve(strict=True) == receipt_path,
                    "SCHEMA_ADAPTER_CAN_ONLY_READ_THIS_AUTHENTICATED_RECEIPT")
            return canonical

        # The shared scorer is serial. Its original verifier reads one receipt
        # and executes the unchanged cell, point, scaler, and metric checks.
        module.read_json = read_canonical
        try:
            return original_verifier(unit, rows, data)
        finally:
            module.read_json = original_reader

    module.verify_receipt_risks = verify
    try:
        yield
    finally:
        module.verify_receipt_risks = original_verifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--public-root", type=Path, required=True)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--metadata-summary", type=Path, required=True)
    parser.add_argument("--cell-metadata", type=Path, required=True)
    args = parser.parse_args()
    module = load_upstream(args.scoring_root)
    with direct_receipt_schema(module):
        summary = module.run(args.manifest, args.public_root, args.private_root,
                             metadata_summary=args.metadata_summary,
                             cell_metadata=args.cell_metadata)
    print(summary["status"], summary["figure_models"])


if __name__ == "__main__":
    main()
