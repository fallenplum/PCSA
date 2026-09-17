from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import _bootstrap  # noqa: F401
from paper_bdtf.core import ROOT, write_json


FORBIDDEN_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".npz", ".npy", ".pkl"}
SECRET = re.compile(
    r"(BEGIN (?:RSA|OPENSSH) PRIVATE KEY|"
    r"(?:password|api[_-]?key|access[_-]?token|secret[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{12,}|"
    r"\b(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}\b)",
    re.I,
)


def main() -> int:
    listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=False)
    tracked = [ROOT / line for line in listed.stdout.splitlines() if line.strip()]
    forbidden = [str(path.relative_to(ROOT)) for path in tracked if path.suffix.lower() in FORBIDDEN_SUFFIXES or path.stat().st_size > 100 * 1024**2]
    secret_hits = []
    for path in tracked:
        if path.name == "audit_git_safety.py":
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if SECRET.search(text):
            secret_hits.append(str(path.relative_to(ROOT)))
    payload = {"status": "PASS" if not forbidden and not secret_hits else "FAIL", "tracked_files": len(tracked), "forbidden_tracked": forbidden, "potential_secret_hits": secret_hits}
    write_json(ROOT / "audit/GIT_SAFETY_AUDIT.json", payload)
    print(json.dumps(payload, indent=2)); return 0 if payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
