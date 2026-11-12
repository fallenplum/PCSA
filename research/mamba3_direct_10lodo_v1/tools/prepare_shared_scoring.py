"""Copy the exact shared scorer dependency closure and its fixed contract."""
import argparse
import ast
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pending = ["run_visualization", "qa_visualization"]
    modules = set()
    while pending:
        module = pending.pop()
        if module in modules:
            continue
        path = args.source / (module + ".py")
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        modules.add(module)
        for node in ast.walk(tree):
            imported = []
            if isinstance(node, ast.Import):
                imported = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported = [node.module.split(".")[0]]
            pending.extend(name for name in imported if (args.source / (name + ".py")).is_file())
    names = sorted(module + ".py" for module in modules)
    names.append("FIGURE_AND_SCORING_CONTRACT.json")
    args.output.mkdir(parents=True, exist_ok=True)
    identity = {}
    for name in names:
        source, target = args.source / name, args.output / name
        digest = sha(source)
        payload = source.read_bytes()
        assert hashlib.sha256(payload).hexdigest() == digest
        if target.exists():
            assert target.read_bytes() == payload
        else:
            target.write_bytes(payload)
        assert sha(source) == sha(target) == digest
        identity[name] = digest
    result = dict(status="EXACT_SHARED_SCORING_SOURCE_AND_CONTRACT",
                  files=identity, python_modules=len(modules),
                  source_scope="unchanged previously certified 360-unit scoring implementation",
                  scientific_arrays_read=0, neural_forward_calls=0, optimizer_updates=0)
    (args.output / "IDENTITY.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(dict(status=result["status"], python_modules=len(modules))))


if __name__ == "__main__":
    main()
