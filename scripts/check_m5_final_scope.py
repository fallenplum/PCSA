"""Require complete science evidence and prevent unrelated staged changes."""
import hashlib
import json
import subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    completion=read(ROOT/"results/m5_local_gating/M5_COMPLETION.json")
    assert completion["status"]=="DONE" and completion["formal_fits"]==48
    assert read(ROOT/"audit/M5_SELECTED_WEIGHT_REPLAY.json")["status"]=="PASS"
    assert read(ROOT/"audit/M5_DELIVERY_VERIFICATION.json")["weights_verified"]
    assert read(ROOT/"audit/M5_RESUME_INVARIANCE.json")["status"]=="PASS"
    pf=read(ROOT/"audit/M5_PREFLIGHT.json")
    assert all(sha(ROOT/p)==h for p,h in pf["source_sha256"].items())
    assert sha(ROOT/"configs/M5_LOCAL_GATING_LOCK.json")==pf["lock_sha256"]
    changed=subprocess.check_output(["git","diff","05a26be9f4fa93ee41ed026da6e4dbbf788f1e46","--name-only","HEAD"],cwd=ROOT,text=True).splitlines()
    changed+=subprocess.check_output(["git","diff","--cached","--name-only"],cwd=ROOT,text=True).splitlines()
    for p in changed:
        allowed=(p in (".gitignore", ".gitattributes") or ("m5" in p.lower() and p.startswith(("scripts/","src/models/m5_","tests/","configs/M5_","audit/M5_","results/m5_","report/"))))
        assert allowed,p
        assert not p.endswith((".pt",".tmp",".npz",".npy",".zip")),p
    figures=ROOT/"report/figures/m5_local_gating"
    assert len(list(figures.glob("*.png")))>=2 and len(list(figures.glob("*.svg")))==2 and len(list(figures.glob("*.pdf")))==2
    assert (ROOT/"report/M5_LOCAL_GATING_REPORT.md").exists()
    print(json.dumps({"status":"PASS","formal_fits":48,"frozen_source_and_lock":"PASS","unrelated_changes":0,"weights_raw_data_cache_staged":False}))


if __name__=="__main__":
    main()
