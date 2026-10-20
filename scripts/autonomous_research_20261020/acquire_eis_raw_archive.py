"""Acquire one fixed public archive; inspect directory only, never member payloads."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import zipfile


URL = "https://zenodo.org/records/6645536/files/raw-data.zip?download=1"
SIZE = 576_709_232
MD5 = "9d8d1a0eff302ba6f2770d593858f2be"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    ledger = {"scope": "EIS_RAW_ARCHIVE_ACQUISITION_V1", "status": "STARTED",
              "requested_url": URL, "expected_bytes": SIZE, "expected_md5": MD5,
              "http_requests": 0, "bytes_received": 0, "member_payload_opens": 0,
              "fits": 0, "forward_calls": 0, "optimizer_updates": 0}
    ledger_path = root / "ACQUISITION.json"

    def save() -> None:
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

    save()
    started = time.monotonic()
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    part = root / "raw-data.zip.part"
    try:
        request = urllib.request.Request(URL, headers={"User-Agent": "PCSA-public-resource-acquisition/1.0"})
        ledger["http_requests"] = 1
        save()
        with urllib.request.urlopen(request, timeout=45) as response, part.open("xb") as stream:
            ledger["http_status"] = response.status
            ledger["resolved_url"] = response.url
            last_saved = started
            while True:
                remaining = SIZE + 1 - ledger["bytes_received"]
                if remaining <= 0:
                    raise ValueError("archive response exceeds registered byte cap")
                block = response.read(min(1_048_576, remaining))
                if not block:
                    break
                stream.write(block)
                md5.update(block)
                sha256.update(block)
                ledger["bytes_received"] += len(block)
                if time.monotonic() - last_saved >= 10:
                    save()
                    print(json.dumps({"status": "DOWNLOADING", "bytes_received": ledger["bytes_received"]}), flush=True)
                    last_saved = time.monotonic()
        ledger.update(actual_md5=md5.hexdigest(), actual_sha256=sha256.hexdigest())
        if ledger["bytes_received"] != SIZE or ledger["actual_md5"] != MD5:
            raise ValueError("archive size or provider MD5 mismatch")
        archive = root / "raw-data.zip"
        part.rename(archive)
        with zipfile.ZipFile(archive) as container:
            entries = [{"name": item.filename, "compressed_bytes": item.compress_size,
                        "declared_bytes": item.file_size, "crc32": item.CRC,
                        "compression_method": item.compress_type, "directory": item.is_dir()}
                       for item in container.infolist()]
        directory_bytes = (json.dumps(entries, indent=2) + "\n").encode("utf-8")
        (root / "PRIVATE_DIRECTORY.json").write_bytes(directory_bytes)
        suffixes = Counter(Path(item["name"]).suffix.lower() or "<none>" for item in entries if not item["directory"])
        ledger.update(status="COMPLETE_ARCHIVE_AND_DIRECTORY_ONLY", directory_members=len(entries),
                      file_members=sum(not item["directory"] for item in entries),
                      declared_uncompressed_bytes=sum(item["declared_bytes"] for item in entries),
                      suffix_counts=dict(sorted(suffixes.items())),
                      directory_sha256=hashlib.sha256(directory_bytes).hexdigest(),
                      wall_seconds=time.monotonic() - started,
                      limitation="Archive byte identity and central directory only; no member CRC/decode, label, prefix, or forecast contract certification.")
        save()
        print(json.dumps({key: ledger[key] for key in ["status", "bytes_received", "actual_md5", "actual_sha256", "directory_members", "file_members", "member_payload_opens"]}), flush=True)
        return 0
    except Exception as exc:
        ledger.update(status="FAILED_NO_RETRY", error_type=type(exc).__name__, error=str(exc), wall_seconds=time.monotonic() - started)
        save()
        print(json.dumps({"status": ledger["status"], "bytes_received": ledger["bytes_received"], "error_type": type(exc).__name__}), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
