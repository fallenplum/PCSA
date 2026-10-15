"""Small reproducibility manifest; never package raw data or local checkpoints."""
import json,subprocess,time
from pathlib import Path
import n44_common as c


def main():
    assert c.json.loads((c.OUT/'SCREEN_DONE.json').read_text())['status']=='COMPLETE'
    out2=c.ROOT/'results/n44_c3_confirmation'
    assert c.json.loads((out2/'DONE.json').read_text())['status']=='COMPLETE'
    dirs=[c.OUT,out2,c.ROOT/'report/n44']
    files=[]
    for folder in dirs:
        files.extend(p for p in folder.rglob('*') if p.is_file() and p.name!='DELIVERY_MANIFEST.json')
    files.extend(c.ROOT.glob('scripts/*n44*.py'))
    files.extend(c.ROOT.glob('configs/N44*.json'))
    files.append(c.ROOT/'src/models/n44_state_differential.py')
    assert all(p.suffix.lower() not in {'.pt','.pth','.pkl','.npz','.npy','.safetensors'} for p in files)
    locked=c.json.loads(c.LOCK.read_text())
    # Only new-stage files and narrowly extended Git artifact rules may change.
    changed=subprocess.check_output(['git','diff','--name-only',locked['parent_commit']],cwd=c.ROOT,text=True).splitlines()
    assert all(p in ('.gitignore','.gitattributes') or 'n44' in p.lower() for p in changed),changed
    sources={p.relative_to(c.ROOT).as_posix():{'sha256':c.sha(p),'bytes':p.stat().st_size} for p in sorted(set(files))}
    record={'status':'COMPLETE','created_unix':time.time(),'parent_commit':locked['parent_commit'],
        'branch':subprocess.check_output(['git','branch','--show-current'],cwd=c.ROOT,text=True).strip(),
        'raw_data_included':False,'checkpoints_included':False,'prior_stage_files_modified':False,
        'screen_entries':28,'confirmation_entries':90,'new_architecture_fits':62,'baseline_reproduction_fits':1,
        'unique_cell_task_seed_results':98,'files':sources,'total_bytes':sum(v['bytes'] for v in sources.values())}
    c.jwrite(c.ROOT/'report/n44/DELIVERY_MANIFEST.json',record)
    print(c.json.dumps({k:v for k,v in record.items() if k!='files'}))

if __name__=='__main__':main()
