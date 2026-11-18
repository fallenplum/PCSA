"""Read-only audit of the four new publication directories and registered cell names."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat


ROOT = Path(__file__).resolve().parents[2]
STAGE = "sr111_fusion_attribution_v2"
PUBLIC_ROOTS = ("scripts", "configs", "research", "results")
TEXT_SUFFIXES = frozenset((".py", ".json", ".csv", ".md", ".txt", ".svg"))
REPORT_PATH = f"research/{STAGE}/PUBLICATION_AUDIT.json"
PREVIOUS_NAMES = ".cache/sr111_physical_view_v1/DATA_DISCOVERY_PRIVATE.json"
ARRAY_FIELDS = frozenset((
    "ids", "battery_id", "battery_ids", "cell_id", "cell_ids", "raw", "reference",
    "point_mask", "physical_features", "physical_mask", "prediction", "predictions",
    "target_encoded", "score_mask", "loss_mask", "anchor_label_encoded",
    "anchor_capacity_state", "diagnostic_target", "diagnostic_mask", "optimizer_state",
    "model_state", "state_dict",
))
ABSOLUTE_RUNTIME_PATH = re.compile(
    r"""(?i)(?:\b[a-z]:[\\/]+(?=[^\s\\/"'\[\]()])|(?<![\w:/])/(?:home|mnt|users|root|data1|data2|tmp)/[^\s])"""
)
CREDENTIAL_LITERAL = re.compile(
    r"(?i)(?:\bgh[pousr]_[A-Za-z0-9]{24,}|\bgithub_pat_[A-Za-z0-9_]{24,}|"
    r"\bsk-(?:proj-)?[A-Za-z0-9_-]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"""\b(?:password|passwd|passphrase|api_key|access_token)\s*=\s*["'][^"']{6,}["'])"""
)
NETWORK_ENDPOINT = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")


def _reparse(path):
    attributes = getattr(path.lstat(), "st_file_attributes", 0)
    return path.is_symlink() or bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _registered_names(previous_root):
    private_binding = previous_root / PREVIOUS_NAMES
    data = json.loads(private_binding.read_text(encoding="utf-8-sig"))
    names = data["cells"]
    if len(names) != 576 or sum(data["domain_counts"].values()) != 576:
        raise ValueError("Expected the original 576-cell identity registry")
    values = {variant for name in names for variant in (name, Path(name).stem)}
    # Identifiers can appear as bare labels, in filenames, or beside punctuation.
    joined = "|".join(re.escape(name) for name in sorted(values, key=lambda name: (-len(name), name)))
    return re.compile(r"(?<![0-9A-Za-z])(?:" + joined + r")(?![0-9A-Za-z])", re.IGNORECASE)


def _contains_private_json_payload(value):
    if isinstance(value, dict):
        return any((key.casefold() in ARRAY_FIELDS and isinstance(child, list))
                   or _contains_private_json_payload(child) for key, child in value.items())
    if isinstance(value, list):
        return any(_contains_private_json_payload(child) for child in value)
    return False


def audit(previous_root):
    cell_names = _registered_names(previous_root)
    checked = Counter()
    reasons = Counter()
    fingerprints = hashlib.sha256()
    for top in PUBLIC_ROOTS:
        directory = ROOT / top / STAGE
        if not directory.is_dir() or _reparse(directory):
            raise ValueError("Expected a materialized new publication directory")
        for folder, subdirs, filenames in os.walk(directory, followlinks=False):
            folder = Path(folder)
            if top == "results" and folder == directory and "progress" in subdirs:
                subdirs.remove("progress")
            for name in tuple(sorted(subdirs)):
                entry = folder / name
                if _reparse(entry):
                    reasons["public_reparse_entry"] += 1
                    subdirs.remove(name)
                elif name == "__pycache__":
                    subdirs.remove(name)
            subdirs.sort()
            for name in sorted(filenames):
                path = folder / name
                relative = path.relative_to(ROOT).as_posix()
                if relative == REPORT_PATH:
                    continue
                if _reparse(path) or not path.resolve().is_relative_to(directory.resolve()):
                    reasons["public_reparse_entry"] += 1
                    continue
                if path.suffix.casefold() not in TEXT_SUFFIXES:
                    reasons["file_outside_public_text_allowlist"] += 1
                    continue
                data = path.read_bytes()
                fingerprints.update(relative.encode("utf-8") + b"\0" + hashlib.sha256(data).digest())
                checked[top] += 1
                try:
                    contents = data.decode("utf-8-sig")
                    if path.suffix.casefold() == ".json":
                        if _contains_private_json_payload(json.loads(contents)):
                            reasons["private_json_array"] += 1
                    elif path.suffix.casefold() == ".csv":
                        header = next(csv.reader(io.StringIO(contents)), [])
                        if any(field.strip().casefold() in {"id", "ids", "battery_id", "cell_id"} for field in header):
                            reasons["individual_csv_identity_column"] += 1
                    if cell_names.search(relative) or cell_names.search(contents):
                        reasons["registered_cell_identifier_in_path_or_text"] += 1
                    if ABSOLUTE_RUNTIME_PATH.search(contents):
                        reasons["absolute_runtime_path"] += 1
                    if CREDENTIAL_LITERAL.search(contents):
                        reasons["credential_literal"] += 1
                    if any(all(int(value) <= 255 for value in match.group().split("."))
                           for match in NETWORK_ENDPOINT.finditer(contents)):
                        reasons["literal_network_address"] += 1
                except (UnicodeError, ValueError, csv.Error):
                    reasons["invalid_public_text"] += 1
    return dict(
        status="PASS" if not reasons else "REVIEW_REQUIRED",
        registered_cell_identifiers_checked=576, text_files_checked=sum(checked.values()),
        checked_by_directory=dict(checked), findings_by_rule=dict(reasons),
        published_identifiers_or_matching_text_in_receipt=False,
        scanned_text_bytes_binding_sha256=fingerprints.hexdigest(),
        coverage="new_public_text_files_excluding_this_receipt_and_ignored_python_bytecode",
        private_source_reads="previous_identity_registry_only", private_writes=0,
        target_label_array_reads=0, optimizer_updates=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--write-receipt", action="store_true")
    arguments = parser.parse_args()
    receipt = audit(arguments.legacy_root.resolve(strict=True))
    text = json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if arguments.write_receipt:
        path = ROOT / REPORT_PATH
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(text, encoding="utf-8", newline="\n")
        temporary.replace(path)
    print(text, end="")
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
