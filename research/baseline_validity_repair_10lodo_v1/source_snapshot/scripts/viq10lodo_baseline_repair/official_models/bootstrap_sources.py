"""Download only manifest-pinned public source bytes, with SHA256 verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    vendor = Path(__file__).resolve().parent / "vendor"
    rows = json.loads((vendor / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    downloaded = 0
    for row in rows:
        path = vendor / row["package"] / row["path"]
        if path.exists():
            payload = path.read_bytes()
        else:
            request = Request(row["url"], headers={"User-Agent": "PCSA-official-core-validity-repair"})
            payload = urlopen(request, timeout=90).read()
            downloaded += 1
        if hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise ValueError("PINNED_PUBLIC_SOURCE_HASH_MISMATCH_" + row["path"])
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
    print("AUTHENTICATED_OFFICIAL_SOURCE_FILES", len(rows), "DOWNLOADED", downloaded, flush=True)


if __name__ == "__main__":
    main()
