"""Supervise only the requested V5b GPU slots and release the report once."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parent
FILES = ["assignment.csv", "folds.csv", "prepared.json", "preflight.json"]
SLOTS = [int(a) for a in sys.argv[1:]]
assert SLOTS and len(set(SLOTS)) == len(SLOTS)
os.chdir(ROOT)
os.umask(0o077)
assert ROOT == Path(os.environ.get("V5_OUT", ROOT)).resolve()
lock = (ROOT/"supervisor.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def archive(name, paths):
    tmp = ROOT/(name+".partial")
    with tarfile.open(tmp, "w:gz") as dst:
        for path in paths:
            dst.add(path, arcname=path)
    tmp.replace(ROOT/(name+".tar.gz"))


def workers():
    live = {}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            args = (proc/"cmdline").read_bytes().split(b"\0")
            if b"train_oof.py" not in args or b"worker" not in args:
                continue
            if (proc/"cwd").resolve() != ROOT:
                # The repository import changes cwd to the base checkout.
                if (proc/"cwd").resolve() != Path(os.environ["V5_DATA"]).resolve():
                    continue
            env = dict(item.split(b"=",1) for item in (proc/"environ").read_bytes().split(b"\0") if b"=" in item)
            if env.get(b"V5_OUT", env.get(b"V5")) != os.fsencode(ROOT):
                continue
            live[int(env[b"CUDA_VISIBLE_DEVICES"])] = int(proc.name)
        except (OSError, KeyError, ValueError):
            continue
    return live


def count():
    return len(list(ROOT.glob("f[0-4]_s*_*/*done.json")))


def free(gpu):
    cmd = ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    try:
        return int(subprocess.check_output(cmd, timeout=20))
    except (ValueError, subprocess.SubprocessError):
        return 0


def main():
    archive("preparation", FILES)
    attempts = dict.fromkeys(SLOTS, 0)
    children = {}
    while True:
        for child in children.values():
            child.poll()
        live = workers()
        n = count()
        print(time.strftime("%F %T"), "completed", n, "workers", live, flush=True)
        if n == 75:
            break
        if n + len(live) < 75:
            for gpu in SLOTS:
                if n+len(live) >= 75:
                    break
                if gpu in live or attempts[gpu] >= 2 or free(gpu) < 21600:
                    continue
                with open(f"worker_{gpu}.log", "a") as stream:
                    child = subprocess.Popen([sys.executable, "-u", "train_oof.py", "worker"],
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                        stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                children[gpu] = child
                attempts[gpu] += 1
                live[gpu] = child.pid
        if not live and min(attempts.values()) >= 2:
            raise RuntimeError("Worker retries exhausted. Inspect worker logs.")
        time.sleep(120)
    subprocess.run([sys.executable, "-u", "analyze_oof.py"], check=True)
    assert json.loads(Path("summaries/complete.json").read_text())["passed"]
    archive("summaries", FILES+["summaries"])
    print("V5b finished", flush=True)


if __name__ == "__main__":
    main()
