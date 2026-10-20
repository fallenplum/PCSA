"""Read fixed source-only header fragments; never parse numerical observations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import zipfile


FILE_PATTERN = re.compile(r"(?P<cell>.+)_(?P<block>\d{3})(?P<formation>a?)_(?P<step>\d{2})_(?P<kind>GEIS|GCPL)_CA(?P<channel>[^./]+)\.txt$")
HEADER_BYTES = 4096
ARCHIVE_BYTES = 576_709_232


def select_headers(directory: list[dict]) -> list[dict]:
    source_cells = set()
    for item in directory:
        path = PurePosixPath(item["name"])
        if path.is_absolute() or ".." in path.parts or "\\" in item["name"]:
            raise ValueError("unsafe directory entry")
        if "__MACOSX" in path.parts or "variable-discharge" not in path.parts:
            continue
        position = path.parts.index("variable-discharge")
        if len(path.parts) >= position + 3 or (item["directory"] and len(path.parts) == position + 2):
            source_cells.add(path.parts[position + 1])
    chosen = sorted(source_cells, key=lambda value: value.encode("utf-8"))[:2]
    if len(chosen) != 2:
        raise ValueError("fewer than two metadata-defined source cells")
    cells: dict[str, dict[tuple, dict]] = {cell: {} for cell in chosen}
    for item in directory:
        path = PurePosixPath(item["name"])
        if item["directory"] or "__MACOSX" in path.parts or "variable-discharge" not in path.parts:
            continue
        position = path.parts.index("variable-discharge")
        if len(path.parts) != position + 3:
            continue
        cell = path.parts[position + 1]
        if cell not in cells:
            continue
        match = FILE_PATTERN.fullmatch(path.name)
        if match is None or match["cell"] != cell:
            continue
        key = (int(match["block"]), bool(match["formation"]), int(match["step"]), match["kind"])
        candidates = cells[cell]
        if key in candidates:
            raise ValueError("duplicate source cell/block/step/kind key")
        candidates[key] = item
    selected = []
    for cell in chosen:
        candidates = cells[cell]
        blocks = sorted({key[0] for key in candidates if not key[1] and key[0] >= 2})
        if not blocks:
            raise ValueError("first source cell lacks an ordinary block")
        block = blocks[0]
        keys = [(0, True, 3, "GCPL"), (0, True, 4, "GEIS"),
                (block, False, 1, "GEIS"), (block, False, 2, "GCPL"),
                (block, False, 3, "GEIS"), (block, False, 4, "GCPL")]
        for key in keys:
            if key not in candidates:
                raise ValueError("first selected source cell/block has a missing required header")
            selected.append({"cell": cell, "block": key[0], "formation": key[1], "step": key[2], "kind": key[3], **candidates[key]})
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = args.archive_root.resolve()
    ledger = {"scope": "EIS_HEADERS_V1", "status": "STARTED", "member_payload_opens": 0,
              "returned_bytes": 0, "numeric_parses": 0, "forward_calls": 0, "fits": 0, "optimizer_updates": 0,
              "headers": []}
    ledger_path = output / "PRIVATE_HEADER_RECEIPT.json"

    def save() -> None:
        ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        acquisition = json.loads((root / "ACQUISITION.json").read_bytes())
        if acquisition["status"] != "COMPLETE_ARCHIVE_AND_DIRECTORY_ONLY" or acquisition["bytes_received"] != ARCHIVE_BYTES or acquisition["actual_md5"] != "9d8d1a0eff302ba6f2770d593858f2be":
            raise ValueError("archive acquisition is not certified complete")
        archive = root / "raw-data.zip"
        if archive.stat().st_size != ARCHIVE_BYTES:
            raise ValueError("archive size changed")
        directory_bytes = (root / "PRIVATE_DIRECTORY.json").read_bytes()
        if hashlib.sha256(directory_bytes).hexdigest() != acquisition["directory_sha256"]:
            raise ValueError("directory identity changed")
        directory = json.loads(directory_bytes)
        selected = select_headers(directory)
        selection_bytes = (json.dumps(selected, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        (output / "PRIVATE_SELECTION.json").write_bytes(selection_bytes)
        ledger["selection_sha256"] = hashlib.sha256(selection_bytes).hexdigest()
        ledger["archive_sha256"] = acquisition["actual_sha256"]
        save()
        with zipfile.ZipFile(archive) as container:
            actual_directory = [{"name": item.filename, "compressed_bytes": item.compress_size,
                                 "declared_bytes": item.file_size, "crc32": item.CRC,
                                 "compression_method": item.compress_type, "directory": item.is_dir()}
                                for item in container.infolist()]
            if actual_directory != directory:
                raise ValueError("current central directory differs from acquisition")
            for index, item in enumerate(selected):
                ledger["member_payload_opens"] += 1
                save()
                with container.open(item["name"]) as stream:
                    fragment = stream.read(HEADER_BYTES)
                ledger["returned_bytes"] += len(fragment)
                (output / f"fragment_{index:02d}.bin").write_bytes(fragment)
                first_line = fragment.split(b"\n", 1)[0].rstrip(b"\r")
                candidates = {}
                for encoding in ("utf-8-sig", "cp1252"):
                    try:
                        candidates[encoding] = first_line.decode(encoding).split("\t")
                    except UnicodeDecodeError:
                        candidates[encoding] = None
                ledger["headers"].append({"member": item["name"], "kind": item["kind"], "formation": item["formation"],
                                          "returned_bytes": len(fragment), "sha256": hashlib.sha256(fragment).hexdigest(),
                                          "first_line_sha256": hashlib.sha256(first_line).hexdigest(), "header_candidates": candidates,
                                          "full_member_returned": len(fragment) == item["declared_bytes"]})
                save()
        if ledger["member_payload_opens"] != 12 or ledger["returned_bytes"] > 12 * HEADER_BYTES:
            raise ValueError("header read budget mismatch")
        ledger["status"] = "COMPLETE_HEADERS_ONLY"
        save()
        schemas = {json.dumps(item["header_candidates"], sort_keys=True, ensure_ascii=False) for item in ledger["headers"]}
        public = {key: ledger[key] for key in ["scope", "status", "member_payload_opens", "returned_bytes", "numeric_parses", "forward_calls", "fits", "optimizer_updates", "archive_sha256", "selection_sha256"]}
        public.update(source_cells=2, unique_header_candidate_sets=len(schemas),
                      first_line_sha256s=sorted({item["first_line_sha256"] for item in ledger["headers"]}),
                      private_receipt_sha256=hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
                      limitation="Header fragments only; numerical fields not parsed; no event chronology, full-member CRC, plan issuance, forecast or health certification.")
        (output / "PUBLIC_HEADER_RECEIPT.json").write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: public[key] for key in ["status", "source_cells", "member_payload_opens", "returned_bytes", "numeric_parses"]}))
        return 0
    except Exception as exc:
        ledger.update(status="FAILED_NO_RETRY", error_type=type(exc).__name__, error=str(exc))
        save()
        print(json.dumps({"status": ledger["status"], "error_type": type(exc).__name__, "member_payload_opens": ledger["member_payload_opens"]}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
