"""Bounded metadata-only acquisition; never requests data/archive/model assets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request


SOURCES = (
    ("zenodo_record", "https://zenodo.org/api/records/6645536"),
    ("official_commit", "https://api.github.com/repos/PenelopeJones/battery-forecasting/commits/main"),
    ("official_tree", "https://api.github.com/repos/PenelopeJones/battery-forecasting/git/trees/main?recursive=1"),
)
LIMIT = 1_048_576


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    ledger = {"scope": "EIS_RESOURCE_METADATA_V1", "maximum_response_bytes": LIMIT,
              "attempts": [], "status": "STARTED", "data_asset_requests": 0,
              "model_calls": 0, "fits": 0, "optimizer_updates": 0}
    ledger_path = destination / "ACQUISITION.json"

    def save() -> None:
        ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save()
    for name, url in SOURCES:
        item = {"name": name, "requested_url": url, "status": "STARTED"}
        ledger["attempts"].append(item)
        save()
        try:
            request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "PCSA-readonly-resource-metadata/1.0"})
            with urllib.request.urlopen(request, timeout=45) as response:
                item["http_status"] = response.status
                item["resolved_url"] = response.url
                body = response.read(LIMIT + 1)
            item["returned_bytes"] = len(body)
            if len(body) > LIMIT:
                raise ValueError("response exceeds preregistered 1MiB cap")
            value = json.loads(body)
            if not isinstance(value, dict):
                raise ValueError("metadata root is not an object")
            if name == "zenodo_record" and int(value.get("id", -1)) != 6645536:
                raise ValueError("record identity mismatch")
            if name == "official_commit" and len(value.get("sha", "")) != 40:
                raise ValueError("commit identity missing")
            if name == "official_tree" and (value.get("truncated") or not isinstance(value.get("tree"), list)):
                raise ValueError("incomplete or invalid official tree")
            (destination / (name + ".json")).write_bytes(body)
            item.update(status="COMPLETE", sha256=hashlib.sha256(body).hexdigest())
            save()
        except Exception as exc:
            item.update(status="FAILED", error_type=type(exc).__name__, error=str(exc))
            ledger["status"] = "FAILED_NO_RETRY"
            save()
            print(json.dumps({"status": ledger["status"], "completed_requests": sum(x["status"] == "COMPLETE" for x in ledger["attempts"]), "error_type": type(exc).__name__}))
            return 1
    ledger["status"] = "COMPLETE_METADATA_ONLY"
    save()
    print(json.dumps({"status": ledger["status"], "metadata_requests": len(ledger["attempts"]), "returned_bytes": sum(x["returned_bytes"] for x in ledger["attempts"]), "data_asset_requests": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
