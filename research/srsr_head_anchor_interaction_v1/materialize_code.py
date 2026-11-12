"""Reconstruct the locked Python tree from verified public source files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    public = Path(__file__).resolve().parent
    manifest = json.loads((public / "DEPENDENCY_MANIFEST.json").read_text(encoding="utf-8"))
    for relative, row in manifest["locked_code"].items():
        source = public / row["public_path"] if row["mode"] == "bundled" else args.repository / row["repository_path"]
        if sha(source) != row["sha256"]:
            raise ValueError("SOURCE_SHA256_MISMATCH_" + relative)
        target = (args.destination / relative).resolve()
        if not target.is_relative_to(args.destination.resolve()):
            raise ValueError("RELATIVE_SOURCE_PATH_REQUIRED")
        if target.exists() and sha(target) != row["sha256"]:
            raise ValueError("DIFFERENT_EXISTING_SOURCE_" + relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    print("LOCKED_CODE_MATERIALIZED", len(manifest["locked_code"]))


if __name__ == "__main__":
    main()
