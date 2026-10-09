"""Finite, serial retries from last complete epoch; no change to science."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / "audit/M5_PROCESS_STATUS.json"
    log = ROOT / "logs/m5_pipeline.log"
    log.parent.mkdir(exist_ok=True)
    status = {"status": "RUNNING", "pid": os.getpid(), "started_at": time.time(), "gpu_concurrency": 1, "attempts": []}
    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=2) + "\n")
        tmp.replace(path)
    with log.open("a", buffering=1) as output:
        for attempt in range(1, 4):
            item = {"attempt": attempt, "started_at": time.time()}
            status["attempts"].append(item)
            save()
            output.write(f"\nSUPERVISOR_ATTEMPT {attempt}\n")
            child = subprocess.Popen([sys.executable, "-u", "scripts/run_m5_local_gating.py", "--resume"], cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
            item["child_pid"] = child.pid
            save()
            code = child.wait()
            item.update(exit_code=code, ended_at=time.time())
            save()
            if code == 0:
                status.update(status="EXIT_ZERO", ended_at=time.time())
                save()
                return
    status.update(status="FAILED_AFTER_THREE_ATTEMPTS", ended_at=time.time())
    save()
    raise SystemExit(1)


if __name__ == "__main__":
    main()
