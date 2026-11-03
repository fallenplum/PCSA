"""Cold local fit directories only; preserve every existing directory and file."""
from pathlib import Path
import os,subprocess
from scripts.state_dynamics_shared_flow import common as c


def route(kind,unit,root):
    if root is None or kind!='fits' or '-FAIR_' not in unit:return None
    assert os.name=='nt','THIS_STORAGE_ADAPTER_IS_LOCAL_WINDOWS_ONLY'
    allowed={u['name'] for u in c.units('P3','M') if u['arm'].endswith('-FAIR')}
    assert unit in allowed and Path(unit).name==unit
    root=Path(root).resolve()
    assert root.is_absolute() and root.name=='_private_pcsa_state_dynamics_shared_flow_v1'
    assert not root.is_relative_to(c.ROOT.resolve())
    marker=root/'PCSA_LOCAL_FIT_STORAGE_ID'
    identity=c.STAGE+'\n'+c.sha(c.REPORT/'EXPERIMENT_LOCK.json')+'\n'
    if not root.exists():root.mkdir(parents=True)
    if marker.exists():assert marker.read_text(encoding='utf-8')==identity
    else:
        assert not list(root.iterdir()),'NONEMPTY_UNOWNED_LOCAL_STORAGE'
        marker.write_text(identity,encoding='utf-8')
    parent=root/'fits';parent.mkdir(exist_ok=True)
    # Transparent filesystem compression changes no logical file bytes.
    result=subprocess.run(['compact.exe','/C','/I',str(parent)],capture_output=True,text=True,
        creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.returncode==0,'LOCAL_TRANSPARENT_COMPRESSION_UNAVAILABLE'
    destination=(parent/unit).resolve();assert destination.parent==parent.resolve()
    alias=c.PRIVATE/'fits'/unit
    if os.path.lexists(alias):
        if alias.resolve()==destination:return destination
        # Never replace a pre-existing result directory, including a partial copy.
        assert alias.is_dir() and alias.resolve().is_relative_to(c.PRIVATE.resolve())
        return None
    destination.mkdir(exist_ok=True)
    env=dict(os.environ,PCSA_COLD_LINK=str(alias),PCSA_COLD_DESTINATION=str(destination))
    command="$ErrorActionPreference='Stop'; New-Item -ItemType Junction -Path $env:PCSA_COLD_LINK -Target $env:PCSA_COLD_DESTINATION | Out-Null"
    subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',command],
        env=env,capture_output=True,text=True,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    assert alias.resolve()==destination and alias.is_dir()
    private=c.PRIVATE/'LOCAL_COLD_STORAGE_BINDING.json'
    state=c.read(private) if private.exists() else dict(root=str(root),units=[])
    assert Path(state['root']).resolve()==root
    if unit not in state['units']:state['units'].append(unit)
    c.write(private,state)
    c.write(c.PUBLIC/'LOCAL_PRIVATE_STORAGE_COMPATIBILITY.json',dict(
        status='NEW_LARGE_FIT_DIRECTORIES_ONLY',units=sorted(state['units']),
        existing_files_or_directories_moved=False,files_deleted=False,
        local_training_processes_changed=0,server_training_processes_changed=0,
        model_or_loss_or_prediction_changes=False,logical_SHA_checks_unchanged=True,
        second_local_storage_root_disclosed_only_in_private_index=True,
        adapter_sha256=c.sha(Path(__file__))))
    return destination
