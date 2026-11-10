"""Execute authenticated upstream class definitions without unrelated imports."""
from __future__ import annotations

import ast
import hashlib
import json
from functools import lru_cache
from pathlib import Path


VENDOR = Path(__file__).resolve().parent / "vendor"


@lru_cache(maxsize=1)
def manifest():
    rows = json.loads((VENDOR / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    return {(row["package"], row["path"]): row for row in rows}


def authenticated_source(package, relative):
    identity = manifest()[(package, relative)]
    path = VENDOR / package / relative
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != identity["sha256"]:
        raise ValueError("OFFICIAL_SOURCE_SHA256_MISMATCH_" + package + "/" + relative)
    return path, payload.decode("utf-8-sig")


def execute_definitions(namespace, package, relative, names):
    path, source = authenticated_source(package, relative)
    tree = ast.parse(source, filename=str(path))
    definitions = {node.name: node for node in tree.body
                   if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    nodes = [definitions[name] for name in names]
    selected = ast.Module(body=nodes, type_ignores=[])
    exec(compile(selected, str(path), "exec"), namespace)
