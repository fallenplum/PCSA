"""Retain actual selected states for fixed P3; remove unused N35 states only."""
from n35_common import *

def run():
    marker=OUT/'LOCAL_CACHE_RETENTION.json'
    if marker.exists():
        m=json.loads(marker.read_text())
        assert all((ROOT/r['path']).exists() and sha(ROOT/r['path'])==r['sha256'] for r in m['kept'])
        print('Retention ledger reused; all24 selected states still valid');return
    lock=json.loads(LOCKPATH.read_text());cells=lock['p3_cells']+json.loads((OUT/'P1/gate_status.json').read_text())['selected']
    cache=(ROOT/'.cache/n35_states').resolve();cache.relative_to(ROOT.resolve())
    keep={}
    for task in lock['tasks']:
        for cell in cells:
            m=json.loads((OUT/'P1'/cell/taskname(task)/'seed2024/manifest.json').read_text())
            p=(ROOT/m['checkpoint_path']).resolve();p.relative_to(cache)
            assert sha(p)==m['checkpoint_sha256'];keep[p]=m['checkpoint_sha256']
    assert len(keep)==24
    deleted=[]
    for p in sorted(cache.rglob('*.pt')):
        target=p.resolve();target.relative_to(cache);target.relative_to(ROOT.resolve())
        if target in keep:continue
        deleted.append({'path':str(target.relative_to(ROOT)),'bytes':target.stat().st_size,'sha256':sha(target),
                        'reason':'unused selected state after N35 negative gates; metrics/hash retained'})
        target.unlink()
    # No raw data, results, formal metrics or historical experiment file is removed.
    jwrite(marker,{'status':'COMPLETE','kept':[{'path':str(p.relative_to(ROOT)),'sha256':s} for p,s in keep.items()],
        'deleted':deleted,'reclaimed_bytes':sum(r['bytes'] for r in deleted),
        'deleted_count':len(deleted),'retained_count':len(keep),'raw_data_deleted':False,
        'results_deleted':False,'core_p3_and_extended_probe_reproducible_locally':True})
    print(json.dumps({'retained':len(keep),'deleted':len(deleted),'reclaimed_MiB':sum(r['bytes'] for r in deleted)/1024**2}))

if __name__=='__main__':run()
