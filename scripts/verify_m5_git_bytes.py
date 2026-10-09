"""Verify tracked evidence bytes survive Git clean/checkout, independently."""
import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main(index=False):
    pf=read(ROOT/"audit/M5_PREFLIGHT.json")
    expected={**pf["source_sha256"],"configs/M5_LOCAL_GATING_LOCK.json":pf["lock_sha256"]}
    markers=list((ROOT/"results/m5_local_gating/fits").glob("*/*/seed*/COMPLETE.json"))
    assert len(markers)==48
    for marker in markers:
        assert read(marker)["status"]=="COMPLETE"
        expected[str(marker.relative_to(ROOT)).replace("\\","/")]=sha(marker.read_bytes())
        for p,h in read(marker)["artifacts"].items():
            expected[str((marker.parent/p).relative_to(ROOT)).replace("\\","/")]=h
    prefix=":" if index else "HEAD:"
    requests="".join(prefix+p+"\n" for p in expected).encode()
    output=subprocess.run(["git","cat-file","--batch"],cwd=ROOT,input=requests,capture_output=True,check=True).stdout
    stream=io.BytesIO(output)
    for p,h in expected.items():
        header=stream.readline().decode().strip().split()
        assert len(header)==3 and header[1]=="blob",(p,header)
        blob=stream.read(int(header[2])); assert stream.read(1)==b"\n"
        assert sha(blob)==h,p
    source_commit=read(ROOT/"audit/M5_EXECUTION_SOURCE_COMMIT.json")["head"]
    old_eol=[]
    for p,h in pf["source_sha256"].items():
        original=subprocess.check_output(["git","show",source_commit+":"+p],cwd=ROOT)
        actual=(ROOT/p).read_bytes()
        if sha(original)!=h:
            assert original.replace(b"\r\n",b"\n")==actual.replace(b"\r\n",b"\n"),p
            old_eol.append(p)
    result={"status":"PASS","verified_git_objects":len(expected),"verified_complete_cells":len(markers),
        "index_verified":index,"runtime_source_and_evidence_bytes_preserved":True,
        "original_freeze_commit_eol_only_differences":old_eol,
        "interpretation":"original frozen worktree SHA identifies runtime; later -text commit preserves those unchanged bytes in Git; no training logic changes"}
    (ROOT/"audit/M5_GIT_BYTE_VERIFICATION.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--index",action="store_true")
    main(parser.parse_args().index)
