"""SSH transport; credentials stay only in calling-process memory."""
import base64
import hashlib
from pathlib import Path
import paramiko

FINGERPRINT='js0KwclB1fmgjvrw/R8vkXitaQEl/xQAfLM2Yck+pzs='


def connect(host,port,user,password):
    class Pinned(paramiko.MissingHostKeyPolicy):
        def missing_host_key(self,client,hostname,key):
            actual=base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode()
            if actual!=FINGERPRINT:raise RuntimeError('SSH_HOST_KEY_CHANGED')
    client=paramiko.SSHClient();client.set_missing_host_key_policy(Pinned())
    client.connect(host,port=port,username=user,password=password,timeout=25,
        auth_timeout=25,look_for_keys=False,allow_agent=False)
    return client


def execute(client, command, timeout=60):
    _,out,err=client.exec_command(command,timeout=timeout)
    stdout,stderr=out.read().decode(),err.read().decode()
    status=out.channel.recv_exit_status()
    return status,stdout,stderr


def mkdirs(sftp,path):
    if not hasattr(sftp,'_pcsa_known_dirs'):sftp._pcsa_known_dirs=set()
    parts=path.strip('/').split('/'); current=''
    for part in parts:
        current+='/'+part
        if current in sftp._pcsa_known_dirs:continue
        try:sftp.stat(current)
        except FileNotFoundError:sftp.mkdir(current,mode=0o700)
        sftp._pcsa_known_dirs.add(current)


def upload_file(sftp,local,remote):
    mkdirs(sftp,remote.rsplit('/',1)[0])
    try:
        if sftp.stat(remote).st_size==Path(local).stat().st_size:
            # This size check only skips transport; the remote SHA check is mandatory.
            return
    except FileNotFoundError:pass
    sftp.put(str(local),remote+'.uploading')
    sftp.posix_rename(remote+'.uploading',remote)
