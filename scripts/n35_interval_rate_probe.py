"""Diagnostic mean loss rates on exact physical intervals, no new forecaster."""
from n35_common import *
from run_n35_batch import get_data
from run_n35_p3 import extract
from run_n35_p0 import probe,scores
from complete_n35_diagnostics import gzwrite,ci
import warnings


def rate_labels(ds):
    a=np.array([float(r['anchor_soh']) for r in ds.rows]);out={}
    for tau in [50,100,200,400]:
        endpoint=99+tau
        y=np.array([float(r['target'][endpoint]) for r in ds.rows])
        valid=np.array([bool(r['target_mask'][100:endpoint+1].all()) for r in ds.rows])
        out[tau]=((a-y)*.2/tau,valid)
    return out


def run():
    torch.set_num_threads(4);device=torch.device('cuda');lock=json.loads(LOCKPATH.read_text())
    folder=OUT/'P3_INTERVAL_RATE';folder.mkdir(exist_ok=True);marker=folder/'COMPLETE.json'
    if marker.exists():
        m=json.loads(marker.read_text());assert m['script_sha256']==sha(__file__)
        assert all(sha(ROOT/p)==s for p,s in m['artifact_sha256'].items())
        print('Exact interval rate diagnostic reused');return
    cells=list(dict.fromkeys(lock['p3_cells']+json.loads((OUT/'P1/gate_status.json').read_text())['selected']))
    records=[];predrows=[]
    for task in lock['tasks']:
        sets,_,_,_=get_data(task);yt,yi=rate_labels(sets['train']),rate_labels(sets['inner'])
        for ds in sets.values():ds.include_donor=False
        for cell in cells:
            m=json.loads((OUT/'P1'/cell/taskname(task)/'seed2024/manifest.json').read_text());cp=ROOT/m['checkpoint_path'];assert sha(cp)==m['checkpoint_sha256']
            model,_,_=build(cell,2024,device);state=torch.load(cp,map_location='cpu',weights_only=False)
            assert thash(state['state_dict'])==m['selected_state_hash'];model.load_state_dict(state['state_dict']);model.eval()
            ft,_,dt=extract(model,sets['train'],device);fi,ids,di=extract(model,sets['inner'],device)
            random_model,_,_=build(cell,3407,device);random_model.eval()
            rt,_,_=extract(random_model,sets['train'],device);ri,_,_=extract(random_model,sets['inner'],device)
            for view in ft:
                for control in ['trained','random_same_shape','feature_permuted']:
                    xx,zz=(rt[view],ri[view]) if control=='random_same_shape' else (ft[view],fi[view])
                    if control=='feature_permuted':
                        ix=np.arange(len(xx));jx=np.arange(len(zz))
                        for d in set(dt):g=np.flatnonzero(dt==d);ix[g]=np.roll(g,1)
                        for d in set(di):g=np.flatnonzero(di==d);jx[g]=np.roll(g,1)
                        xx,zz=xx[ix],zz[jx]
                    for tau,(y,ma) in yt.items():
                        z,mb=yi[tau]
                        if ma.sum()<6 or mb.sum()<3:continue
                        p=probe(xx[ma],y[ma],zz[mb],'ridge');common={'task':taskname(task),'cell':cell,'view':view,'control':control,
                            'future_interval_cycles':tau,'endpoint_array_index':99+tau,'unit':'real SOH loss / physical cycle'}
                        with warnings.catch_warnings():warnings.simplefilter('ignore');metric=scores(z[mb],p)
                        records.append({**common,**metric,**ci(z[mb],p),'checkpoint_sha256':m['checkpoint_sha256']})
                        predrows.extend({**common,'battery_id':bid,'dataset':d,'true_rate':float(truth),'predicted_rate':float(pred)}
                            for bid,d,truth,pred in zip(np.array(ids)[mb],di[mb],z[mb],p))
            del model,random_model;torch.cuda.empty_cache()
        print(json.dumps({'exact_rate_task':taskname(task),'rows':len(records)}),flush=True)
    cwrite(folder/'EXACT_INTERVAL_MEAN_RATE_PROBES.csv',records);gzwrite(folder/'RATE_BY_BATTERY.csv.gz',predrows)
    jwrite(marker,{'status':'COMPLETE','script_sha256':sha(__file__),'lock_sha256':sha(LOCKPATH),
        'forecast_fits':0,'forecast_evaluations':0,'source_only_probe_fitting':True,'probe_rows':len(records),
        'rate_definition':'mean signed adjacent future SOH losses including anchor-to-first-future step; telescopes to (SOH100-SOH100+tau)/tau',
        'important':'legacy rate_tau probes are delta(index100+tau)/tau nominal rates; retained without changing frozen artifacts',
        'artifact_sha256':{str(p.relative_to(ROOT)):sha(p) for p in folder.iterdir() if p.is_file() and p!=marker}})

if __name__=='__main__':run()
