"""Seal indexed N39 delivery bytes; never include raw data or checkpoint caches."""
from pathlib import Path
import subprocess, hashlib, json

ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(value).hexdigest()


def main():
    changed = subprocess.check_output(['git','diff','--name-only','0e68f5b09b566746fa3e5cf7047a4959acf293af'],cwd=ROOT,text=True).splitlines()
    assert all(p in ('.gitignore','.gitattributes') or 'n39' in p.lower() for p in changed), 'OLD_TRACKED_FILES_CHANGED'
    indexed = subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    own = 'results/n39/DELIVERY_INVENTORY.json'
    files = sorted(p for p in indexed if p and 'n39' in p.lower() and p != own)
    assert files and all(not p.endswith(('.npz','.pt','.pkl','.log')) for p in files)
    process = subprocess.Popen(['git','cat-file','--batch'],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    inventory = []
    for p in files:
        process.stdin.write((':'+p+'\n').encode()); process.stdin.flush()
        header = process.stdout.readline().decode().strip().split()
        assert len(header)==3 and header[1]=='blob', (p,header)
        stored = process.stdout.read(int(header[2])); assert process.stdout.read(1)==b'\n'
        actual = (ROOT/p).read_bytes()
        assert stored==actual, ('INDEX_BYTES_DIFFER',p)
        inventory.append({'path':p,'bytes':len(actual),'sha256':digest(actual),'git_blob':header[0]})
    process.stdin.close(); assert process.wait()==0
    result = {'status':'PASS','files':len(inventory),'total_bytes':sum(v['bytes'] for v in inventory),
              'all_N39_index_bytes_match_workspace':True,'raw_data_or_checkpoint_included':False,
              'inventory_excludes_itself':True,'items':inventory}
    path=ROOT/own
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='items'}))


if __name__=='__main__':
    main()
