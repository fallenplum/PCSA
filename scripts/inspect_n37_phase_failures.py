"""Source-only illustrations of a frozen qualification failure; no fitting."""
from n37_common import *
import pickle


if __name__=='__main__':
    records=list(csv.DictReader((OUT/'RAW_SOURCE_TRACE.csv').open(encoding='utf-8-sig')));out=[]
    for domain in ['HUST','MATR','RWTH','ISU_ILCC','Stanford_2','Tongji']:
        row=next(r for r in records if r['domain']==domain);path=Path(row['raw_path']);before=path.stat()
        with path.open('rb') as f:raw=pickle.load(f)
        prefix=raw.pop('cycle_data')[:100];nominal=float(raw['nominal_capacity_in_Ah'])
        for k in [5,7,9,95,97,99]:
            cycle=prefix[k];i=np.asarray(cycle['current_in_A'],float)/nominal;active=i<-.01
            starts=np.flatnonzero(active&~np.r_[False,active[:-1]]);ends=np.flatnonzero(active&~np.r_[active[1:],False])+1
            if not len(starts):continue
            j=int(np.argmax(ends-starts));phase=i[starts[j]:ends[j]]
            out.append({'battery_id':row['battery_id'],'domain':domain,'observed_slot':k+1,'source_train_tasks':row['source_train_tasks'],
                'whole_negative_phase_current_CV':float(phase.std()/np.abs(phase).mean()),
                'phase_abs_C_rate_quantiles':np.quantile(np.abs(phase),[0,.1,.5,.9,1]).tolist(),'phase_samples':len(phase),
                'first_charge_index':int(np.flatnonzero(i>.01)[0]) if np.any(i>.01) else None,'first_discharge_index':int(starts[0]),
                'qualification_not_changed':True,'new_predictor_fits':0})
        after=path.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
        del raw,prefix
    write(OUT/'ILLUSTRATIVE_PHASE_FAILURES.json',{'scope':'one predefined source-union battery per domain, six slots; descriptive only, no new outcome-conditioned extraction','examples':out,'no_future_raw_values_used':True})
    timepath=Path(r'D:/develop/patchtst/BatteryLife/process_scripts/time_normalization_utils.py')
    write(OUT/'TIME_NORMALIZATION_CODE_BOUNDARY.json',{'path':str(timepath),'sha256':sha(timepath),
        'local_code_behaviors':['convert ISU timestamps using dataset name or >1e15 threshold','convert RWTH timestamps by dividing1000 using dataset name','repair internal resets','compress forward gaps >300s to1s','cumulative shift'],
        'boundary':'Observed current local converter code; original PKL conversion version is not uniquely established from file metadata. This behavior can change dt-integral semantics. No time correction was applied to any raw file or probe.'})
    print(json.dumps({'illustrative_source_batteries':6,'prefix_phase_examples':len(out),'fits':0}))
