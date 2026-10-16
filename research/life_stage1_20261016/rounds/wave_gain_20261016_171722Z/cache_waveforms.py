"""Create a new physical-amplitude cache for the frozen198 development cells."""
import json
import pickle
import time
from pathlib import Path
import numpy as np
from wave_core import ROOT,read,save,sha,resample_physical,wave_statistics


def main():
    if (ROOT/'DATA_DONE.json').exists():print('REUSE_COMPLETED_DATA_CACHE');return
    cfg=read(ROOT/'protocol.json');lock=read(ROOT/'EXECUTION_LOCK.json')
    assert sha(ROOT/'protocol.json')==lock['protocol_sha256'] and sha(ROOT/'wave_core.py')==lock['core_sha256']
    assert read(ROOT/'TESTS_DONE.json')['status']=='PASS'
    with (ROOT/'DATA_LOCK.json').open('x') as f:json.dump({'status':'running'},f)
    start=time.monotonic();stage=Path(cfg['stage1_root']);rawroot=Path('D:/develop/patchtst/BatteryLife/dataset')
    assert sha(stage/'local_private/development_features.json')==cfg['feature_cache_sha256']
    features=read(stage/'local_private/development_features.json')
    lookup={(x['source'],x['cell']):x for x in features if x['budget']==100}
    manifest={x['path']:x for x in read(stage/'artifacts/cell_manifest.json')}
    outputs=[];failures=[];done=0
    for source,groups in cfg['roles'].items():
        names=sorted({n for cells in groups.values() for n in cells})
        ws=[];fs=[];ss=[];ys=[];quality=[]
        for name in names:
            if time.monotonic()-start>cfg['budgets_seconds']['data']:raise TimeoutError('Data preparation cap; preserve checkpoint')
            path=rawroot/source/name;before=path.stat();m=manifest[source+'/'+name]
            assert (before.st_size,before.st_mtime_ns)==(m['size'],m['mtime_ns'])
            try:
                with path.open('rb') as stream:raw=pickle.load(stream)
                w,q=resample_physical(raw,100)
                x=np.array(lookup[source,name]['x'],dtype=np.float32)
                assert len(x)==62 and lookup[source,name]['y']>100
                stats=np.concatenate([x,wave_statistics(w)])
                assert len(stats)==242 and np.isfinite(stats).all()
                q.update(cell=name,first_cycle_number=raw['cycle_data'][0]['cycle_number'],
                         last_visible_cycle_number=raw['cycle_data'][99]['cycle_number'])
                ws.append(w);fs.append(x);ss.append(stats);ys.append(lookup[source,name]['y']);quality.append(q)
                after=path.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
                del raw;done+=1
            except Exception as error:
                failures.append({'cell':name,'source':source,'error':repr(error)})
                save('DATA_FAILURES.json',failures)
                raise RuntimeError('Do not silently drop a frozen eligible cell') from error
            if done%10==0:
                progress={'source':source,'cells_completed':done,'total':198,'elapsed_seconds':time.monotonic()-start}
                save('DATA_PROGRESS.json',progress);print(json.dumps(progress),flush=True)
        target=ROOT/f'local_private/physical_{source}_K100.npz';target.parent.mkdir(exist_ok=True)
        with target.open('xb') as stream:
            np.savez_compressed(stream,W=np.stack(ws),F=np.stack(fs),S=np.stack(ss),y=np.array(ys),cells=np.array(names),
                                protocol_sha256=lock['protocol_sha256'])
        outputs.append({'source':source,'cells':len(names),'cache':str(target.relative_to(ROOT)),
                        'bytes':target.stat().st_size,'sha256':sha(target)})
        save('local_private/quality_'+source+'.json',quality)
    report={'status':'COMPLETE','cells':done,'official_test_cells':0,'elapsed_seconds':time.monotonic()-start,
            'caches':outputs,'raw_stats_unchanged':True,'failures':failures,
            'channels':['V','A','Ah'],'coordinate':'phase-relative record index; not SOC/time',
            'old_normalized_cache_reused':False,'engineering_feature_cache_reused':True}
    save('DATA_DONE.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
