"""Compact completed evidence, without raw data, paper PDFs or neural checkpoints."""
import subprocess,time
import n44b_common as c

def main():
    candidates=[]
    for name in ('CANDIDATE','INNOVATION','CONFIRMATION'):
        p=c.OUT/(name+'_DONE.json')
        if p.exists():candidates.append((name,c.json.loads(p.read_text())))
    assert candidates
    stage,done=candidates[-1];assert done['status']=='COMPLETE'
    if stage in ('CANDIDATE','INNOVATION'):assert done['promote'] is False,'REQUIRED_NEXT_STAGE_NOT_DONE'
    native=c.json.loads((c.OUT/'NATIVE_ABS_STATUS.json').read_text());assert native['status']=='COMPLETE'
    for path in c.OUT.glob('*_DONE.json'):
        receipt=c.json.loads(path.read_text())
        assert c.sha(c.ROOT/receipt['report_path'])==receipt['report_sha256'],('REPORT_RECEIPT_CHANGED',path)
    files=list(c.OUT.rglob('*'))+list((c.ROOT/'report/n44_bmf_core').rglob('*'))
    files+=list(c.ROOT.glob('scripts/*n44b*.py'))+list(c.ROOT.glob('configs/N44_BMF*.json'))
    files+=[c.ROOT/'src/models/n44_bmf_core.py']
    files+=[c.ROOT/'.gitignore',c.ROOT/'.gitattributes']
    files=sorted(set(p for p in files if p.is_file() and p.name!='DELIVERY_MANIFEST.json'))
    assert not any(p.suffix in ('.pt','.pth','.npz','.npy','.pkl','.safetensors') for p in files)
    parent=c.json.loads(c.LOCK.read_text())['parent_commit']
    changed=subprocess.check_output(['git','diff','--name-only',parent],cwd=c.ROOT,text=True).splitlines()
    assert all('n44' in p.lower() or p in ('.gitignore','.gitattributes') for p in changed),changed
    entries={p.relative_to(c.ROOT).as_posix():{'sha256':c.sha(p),'bytes':p.stat().st_size} for p in files}
    complete=[]
    for p in c.OUT.rglob('manifest.json'):
        m=c.json.loads(p.read_text())
        if m.get('status')=='COMPLETE':complete.append(m)
    c.jwrite(c.ROOT/'report/n44_bmf_core/DELIVERY_MANIFEST.json',{'status':'COMPLETE','final_stage':stage,
        'time':time.time(),'parent_N43_commit':parent,'new_complete_fits':len(complete),
        'branch':subprocess.check_output(['git','branch','--show-current'],cwd=c.ROOT,text=True).strip(),
        'prior_results_modified':False,'raw_data_included':False,'neural_checkpoints_included':False,
        'files':entries,'total_bytes':sum(v['bytes'] for v in entries.values())})
    print(c.json.dumps({'stage':stage,'complete_fits':len(complete),'files':len(files),'bytes':sum(v['bytes'] for v in entries.values())}))

if __name__=='__main__':main()
