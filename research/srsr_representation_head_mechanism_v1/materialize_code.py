"""Restore the exact locked Python source tree. Private artifacts are separate."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    package = Path(__file__).resolve().parent
    destination = args.destination.resolve()
    manifest = json.loads((package / "DEPENDENCY_MANIFEST.json").read_text(encoding="utf-8"))
    for relative, row in manifest["locked_code"].items():
        source = package / row["public_path"]
        target = (destination / relative).resolve()
        if not target.is_relative_to(destination) or sha(source) != row["sha256"]:
            raise ValueError("SOURCE_IDENTITY_OR_DESTINATION_CHANGED")
        if target.exists() and sha(target) != row["sha256"]:
            raise ValueError("DIFFERENT_EXISTING_SOURCE/" + relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    print("LOCKED_PYTHON_FILES_MATERIALIZED", len(manifest["locked_code"]))

if __name__ == "__main__":
    main()
