"""Extract build headers locally without upgrading system libc/Python."""
from pathlib import Path
import subprocess
import json
import hashlib

root = Path(__file__).resolve().parents[1]
cache = root / "cache/m0_toolchain"
cache.mkdir(parents=True, exist_ok=True)
packages = ["libc6-dev", "linux-libc-dev", "libpython3.12-dev"]
if len(list(cache.glob("*.deb"))) < len(packages):
    subprocess.run(["apt-get", "download", *packages], cwd=cache, check=True)
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in cache.glob("*.deb")}
identity = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]
native = Path.home() / ".cache/pcsa_m0_build" / f"toolchain_{identity}"
native.mkdir(parents=True, exist_ok=True)
for package in sorted(cache.glob("*.deb")):
    subprocess.run(["dpkg-deb", "--extract", str(package), str(native)], check=True)
# The Ubuntu linker script contains an absolute nonshared archive path;
# relocate that reference to the extracted local archive. Runtime libc remains
# the installed system .so, and no Python/libc package is upgraded.
linker_script = native / "usr/lib/x86_64-linux-gnu/libc.so"
content = linker_script.read_text()
content = content.replace("/usr/lib/x86_64-linux-gnu/libc_nonshared.a", str(native / "usr/lib/x86_64-linux-gnu/libc_nonshared.a"))
linker_script.write_text(content)
wrapper = cache / "cc"
wrapper.write_text(f'#!/bin/sh\nM0_TOOLCHAIN="{native}"\nexec /usr/bin/gcc -isystem "$M0_TOOLCHAIN/usr/include" -isystem "$M0_TOOLCHAIN/usr/include/x86_64-linux-gnu" -I "$M0_TOOLCHAIN/usr/include/python3.12" -I "$M0_TOOLCHAIN/usr/include/x86_64-linux-gnu/python3.12" -B "$M0_TOOLCHAIN/usr/lib/x86_64-linux-gnu/" -L "$M0_TOOLCHAIN/usr/lib/x86_64-linux-gnu" "$@"\n')
wrapper.chmod(0o755)
probe = native / "m0_compiler_probe.c"
probe.write_text('#include <Python.h>\nint m0_compiler_probe(void) { return PY_MAJOR_VERSION; }\n')
subprocess.run([str(wrapper), str(probe), "-shared", "-fPIC", "-o", str(native / "m0_compiler_probe.so")], check=True)
record = {"status": "LOCAL_HEADERS_PREPARED", "system_runtime_upgraded": False,
    "packages_extracted_only": packages, "package_sha256": hashes, "native_build_headers": str(native), "compiler_smoke": "PASS",
    "compiler": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]}
path = root / "audit/M0_LOCAL_COMPILER_HEADERS.json"
path.write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record))
