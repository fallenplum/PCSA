"""Authenticate and load the fixed original-author RLinear definitions."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


OFFICIAL_REPOSITORY = "https://github.com/plumprc/RTSF"
OFFICIAL_COMMIT = "0fec00104f754f4fbf795b9b4da5fa2459b32e76"
SOURCE_SHA256 = {
    "models/RLinear.py": "bad8df863e49cf851f5aa7cdcf16abd1a0989796680572f7dc71cbe7a31e6eae",
    "layers/Invertible.py": "2309ffd0151daa2f6c3b2f103184d6be2a5ebaa702e21ad69ba1dcf6161d6c2a",
    "README.md": "9fe581c5b809206b8d0cda97d25a3ab9c6574547399607743f157941e1c5c2f8",
    "script.md": "e579fc93e98eeb53bdf304eec745f87be4992a7c6b78eb9f712b095973794890",
    "run.py": "e27a60e9fc43a9c9b897bfc7205cd00c5f16226f8efbbbd5bd31f8036f276dbc",
    "utils/tools.py": "cc8eef5a4873f63238f9511398d46da82e9995d5528ffe20bc4711b77ad40971",
    "exp/exp_main.py": "938da9d257ac1fb2943cfa11155b1f46e9721399927a15a85fb440ea16658d17",
}


def source_directory():
    default = Path(__file__).resolve().parents[2] / "official_sources" / "RLinear"
    return Path(os.environ.get("PCSA_RLINEAR_SOURCE_ROOT", str(default))).resolve()


def verify_sources(source_root=None):
    root = source_directory() if source_root is None else Path(source_root).resolve()
    manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    if manifest["official_commit"] != OFFICIAL_COMMIT:
        raise ValueError("RLINEAR_OFFICIAL_COMMIT_MISMATCH")
    manifest_rows = {row["path"]: row for row in manifest["files"]}
    verified = []
    for relative, expected_sha in SOURCE_SHA256.items():
        data = (root / relative).read_bytes()
        actual_sha = hashlib.sha256(data).hexdigest()
        git_blob_sha = hashlib.sha1(
            b"blob " + str(len(data)).encode("ascii") + bytes([0]) + data
        ).hexdigest()
        record = manifest_rows[relative]
        if (actual_sha != expected_sha or record["sha256"] != actual_sha
                or record["git_blob_sha1"] != git_blob_sha or record["bytes"] != len(data)):
            raise ValueError("RLINEAR_OFFICIAL_SOURCE_MISMATCH_" + relative)
        verified.append({"path": relative, "sha256": actual_sha,
                         "git_blob_sha1": git_blob_sha, "bytes": len(data)})
    return {"repository": OFFICIAL_REPOSITORY, "commit": OFFICIAL_COMMIT,
            "files": verified, "license_file_in_pinned_tree": False}


def _execute_class(namespace, path, class_name):
    # Imports are supplied explicitly so historical global package names such as
    # layers.Invertible cannot shadow a different official baseline's package.
    parsed = ast.parse(path.read_bytes(), filename=str(path))
    definitions = [node for node in parsed.body
                   if isinstance(node, ast.ClassDef) and node.name == class_name]
    if len(definitions) != 1:
        raise ValueError("RLINEAR_EXPECTED_ORIGINAL_CLASS_" + class_name)
    module = ast.Module(body=definitions, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)


@lru_cache(maxsize=2)
def _classes_at(source_root):
    root = Path(source_root)
    verify_sources(root)
    namespace = {"__name__": "pcsa_authenticated_original_rlinear",
                 "torch": torch, "nn": nn, "F": F}
    _execute_class(namespace, root / "layers/Invertible.py", "RevIN")
    _execute_class(namespace, root / "models/RLinear.py", "Model")
    return namespace["Model"], namespace["RevIN"]


def official_classes(source_root=None):
    root = source_directory() if source_root is None else Path(source_root).resolve()
    return _classes_at(str(root))
