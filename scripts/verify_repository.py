from __future__ import annotations

import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "README.md",
    "docs/01_PROBLEM_AND_PROTOCOL.md",
    "docs/02_EXPERIMENT_LINEAGE.md",
    "docs/03_PCSA_ARCHITECTURE.md",
    "docs/04_RESULTS_AND_LIMITATIONS.md",
    "docs/05_REPRODUCTION.md",
    "docs/06_HANDOVER_AND_ROADMAP.md",
    "src/models/moirai_battery_adapter/model.py",
    "configs/protocol/li_lodo_k100.yaml",
    "configs/protocol/crosschem_k100.yaml",
    "results/LI_LODO_PAPER_K100.json",
    "results/CROSSCHEM_PAPER_K100.json",
    "results/MECHANISM_ABLATION_V1_K100.json",
)
FORBIDDEN_SUFFIXES = {
    ".pt", ".pth", ".ckpt", ".safetensors", ".npy", ".npz",
    ".pkl", ".pickle", ".zip", ".7z", ".rar",
}
LINK = re.compile(r"(?<!!)\[[^]]+\]\(([^)]+)\)")


def main() -> int:
    failures: list[str] = []

    for relative in REQUIRED:
        if not (ROOT / relative).is_file():
            failures.append(f"missing required file: {relative}")

    json_count = 0
    for path in ROOT.rglob("*.json"):
        if ".git" in path.parts:
            continue
        try:
            json.loads(path.read_text(encoding="utf-8-sig"))
            json_count += 1
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            failures.append(f"invalid JSON: {path.relative_to(ROOT)}: {error}")

    markdown_count = 0
    for path in ROOT.rglob("*.md"):
        if ".git" in path.parts:
            continue
        markdown_count += 1
        text = path.read_text(encoding="utf-8")
        if "\ufffd" in text:
            failures.append(f"replacement character in: {path.relative_to(ROOT)}")
        for raw_target in LINK.findall(text):
            target = raw_target.strip().strip("<>").split("#", 1)[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            candidate = (path.parent / target).resolve()
            try:
                candidate.relative_to(ROOT)
            except ValueError:
                failures.append(
                    f"link escapes repository: {path.relative_to(ROOT)} -> {raw_target}"
                )
                continue
            if not candidate.exists():
                failures.append(
                    f"broken local link: {path.relative_to(ROOT)} -> {raw_target}"
                )

    forbidden = [
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.is_file()
        and ".git" not in path.parts
        and path.suffix.lower() in FORBIDDEN_SUFFIXES
    ]
    failures.extend(f"forbidden artifact: {path}" for path in forbidden)

    payload = {
        "status": "PASS" if not failures else "FAIL",
        "json_files": json_count,
        "markdown_files": markdown_count,
        "failures": failures,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
