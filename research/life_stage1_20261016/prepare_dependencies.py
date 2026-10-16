"""Install only into ignored project target; archive verified official local source."""
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import socket
import subprocess
import sys
import zipfile
from audit import HERE, dump

def run(args):
    p=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',errors='replace')
    return {'command':args,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}

def main():
    source=Path('D:/develop/patchtst/BatteryML')
    private=HERE/'local_private';dep=private/'isolated_deps';src=private/'batteryml_official_source'
    report={'global_environment_modified':False,'target':str(dep),'steps':[]}
    remote=run(['git','-C',str(source),'remote','get-url','origin'])
    if remote['stdout'].strip()!='https://github.com/microsoft/BatteryML.git':raise RuntimeError('Unverified local source identity')
    report['source_commit']=run(['git','-C',str(source),'rev-parse','HEAD'])['stdout'].strip()
    archive=private/'batteryml_official_source.zip'
    report['steps'].append(run(['git','-C',str(source),'archive','--format=zip','-o',str(archive),'HEAD','batteryml','setup.py','README.md','requirements.txt','LICENSE']))
    if report['steps'][-1]['returncode']:raise RuntimeError(report['steps'][-1])
    report['source_archive_sha256']=hashlib.sha256(archive.read_bytes()).hexdigest()
    src.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not (src/name).resolve().is_relative_to(src.resolve()):raise RuntimeError('Invalid archive member')
        z.extractall(src)
    command=[sys.executable,'-m','pip','--isolated','install','--disable-pip-version-check','--no-input','--timeout','8','--retries','0',
        '--index-url','https://pypi.org/simple','--no-deps','--no-build-isolation','--target',str(dep),
        '--report',str(HERE/'artifacts/dependency_pip_report.json'),str(src),'denseweight==0.1.2','KDEpy==1.1.12']
    report['steps'].append(run(command))
    env_code='import sys;sys.path.insert(0,'+repr(str(dep))+');from batteryml.data.battery_data import BatteryData;from denseweight import DenseWeight;print("DEPENDENCIES_IMPORT_OK")'
    report['import_check']=run([sys.executable,'-c',env_code])
    sock=socket.socket();sock.settimeout(.5)
    report['git_configured_proxy_tcp_connect_ex']=sock.connect_ex(('127.0.0.1',10090));sock.close()
    report['network']='Only configured git proxy endpoint checked; no VPN/TUN/firewall/system change. PyPI install uses explicit official index.'
    dump(HERE/'artifacts/dependency_resolution.json',report)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
