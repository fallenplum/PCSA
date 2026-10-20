"""Install the fixed baseline in an isolated, workspace-local Python environment.

This records the prior failed venv bootstrap instead of deleting its artifacts.
No battery data or checkpoint is loaded by this installer.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
import time


ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = ROOT / ".cache/autonomous_research_20261020/kim_tabpfn_source_v1"
ENV = BASE / "environment"


def main() -> None:
    ENV.mkdir(parents=True, exist_ok=True)
    claim = ENV / "INSTALL_CLAIM.json"
    repair = sys.argv[1:] == ["--repair-config-newlines"]
    if repair:
        prior = json.loads((ENV / "SETUP.json").read_text(encoding="utf-8"))
        if prior.get("status") != "FAILED_SETUP" or prior.get("install_attempts") != 0:
            raise RuntimeError("Repair allowed only before the first pip install attempt")
        with (ENV / "CONFIG_REPAIR_CLAIM.json").open("x", encoding="utf-8") as stream:
            json.dump({"reason": "Windows write_text duplicated existing CR in CRLF config, yielding exit 103; repair to LF bytes", "started_utc": time.time()}, stream)
        (ENV / "FIRST_SETUP_FAILURE.json").write_text(json.dumps(prior, indent=2), encoding="utf-8")
    else:
        with claim.open("x", encoding="utf-8") as stream:
            json.dump({"started_utc": time.time(), "gradient_updates": 0}, stream)
    record = {
        "status": "RUNNING", "data_reads": 0, "checkpoint_loads": 0,
        "initial_venv_attempt": {
            "command": "python -m venv --system-site-packages <workspace-local-venv>",
            "exit_code": 1,
            "error": "ensurepip --upgrade --default-pip subprocess returned non-zero exit status 1",
            "underlying_ensurepip_error_captured": False,
            "artifacts_retained": True,
        },
        "recovery": "Retain valid venv interpreter; enable requested system-site-packages; invoke existing base pip with --python targeting that venv.",
        "install_attempts": 0,
    }
    receipt = ENV / "SETUP.json"

    def write() -> None:
        receipt.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    try:
        cfg = ENV / "venv/pyvenv.cfg"
        original = cfg.read_bytes()
        (ENV / ("CONFIG_BEFORE_NEWLINE_REPAIR.txt" if repair else "INITIAL_PYVENV_CFG.txt")).write_bytes(original)
        text = "\n".join(line for line in original.decode("utf-8").splitlines() if line) + "\n"
        if not any(line in text for line in ["include-system-site-packages = false", "include-system-site-packages = true"]):
            raise RuntimeError("Unexpected partial venv config; do not mutate another environment")
        cfg.write_bytes(text.replace("include-system-site-packages = false", "include-system-site-packages = true").encode("utf-8"))
        record["config_newline_repair"] = repair
        interpreter = ENV / "venv/Scripts/python.exe"
        check = subprocess.run([str(interpreter), "-c", "import sys; print(sys.prefix); print(sys.base_prefix)"], capture_output=True, text=True, check=True)
        prefix, base_prefix = check.stdout.strip().splitlines()
        if pathlib.Path(prefix).resolve() != (ENV / "venv").resolve() or prefix == base_prefix:
            raise RuntimeError("Target interpreter is not the intended local venv")
        source = BASE / "assets/source"
        if hashlib.sha256((source / "pyproject.toml").read_bytes()).hexdigest() != "02564e01bfb9c9be81bab371b46d9edcd49291ccdec449ebb3677ea6547411da":
            raise RuntimeError("Fixed source metadata identity mismatch")
        command = [sys.executable, "-m", "pip", "--python", str(interpreter), "install", "--disable-pip-version-check", "--no-build-isolation", "--cache-dir", str(ENV / "pip_cache"), "scikit-learn==1.6.1", "huggingface-hub==0.30.2", str(source)]
        record["install_attempts"] = 1
        write()
        with (ENV / "PIP_INSTALL.log").open("w", encoding="utf-8") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, text=True)
        record["pip_exit_code"] = result.returncode
        if result.returncode:
            raise RuntimeError("Local pip installation failed; preserve log and stop without retry")
        probe = "import importlib.metadata as m,json,sys; print(json.dumps({'prefix':sys.prefix,'base_prefix':sys.base_prefix,'versions':{k:m.version(k) for k in ['tabpfn','scikit-learn','huggingface-hub','torch','numpy','scipy','pandas','einops','typing_extensions']}}))"
        result = subprocess.run([str(interpreter), "-c", probe], capture_output=True, text=True, check=True)
        private_probe = json.loads(result.stdout)
        (ENV / "INSTALLED_VERSIONS_PRIVATE.json").write_text(json.dumps(private_probe, indent=2), encoding="utf-8")
        record["versions"] = private_probe["versions"]
        record["local_prefix_verified"] = pathlib.Path(private_probe["prefix"]).resolve() == (ENV / "venv").resolve()
        record["status"] = "INSTALLED_METADATA_ONLY"
        record["import_forward_qualification"] = "NOT_RUN"
    except Exception as error:
        record["status"] = "FAILED_SETUP"
        record["error_type"] = type(error).__name__
        record["error"] = str(error)
        write()
        raise
    write()
    print(json.dumps({key: record[key] for key in ["status", "versions", "install_attempts", "checkpoint_loads", "data_reads"]}))


if __name__ == "__main__":
    main()
