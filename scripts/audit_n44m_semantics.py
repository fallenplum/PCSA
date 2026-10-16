"""Reuse canonical files and source code only; no raw PKL read or preprocessing change."""
import json
import numpy as np
import n44b_common as c

def main():
    rows=[];receipts=[]
    for task in json.loads(c.LOCK.read_text())['tasks'][:4]:
        sets,audit,corpus,stats=c.get_data(task)
        data,train,val,inner,path=c.prior.n14.DATA_CACHE[(task['outer_fold'],task['inner_holdout'])]
        expected=np.linspace(0,1,300,dtype=np.float16)
        for split,indices in [('train',train),('val',val),('inner',inner)]:
            for domain in sorted(set(data['canonical_dataset_id'][indices].astype(str))):
                ix=indices[data['canonical_dataset_id'][indices].astype(str)==domain]
                curves=data['cycle_curve_data'][ix];coord=curves[:,:,3]
                nominal=np.asarray(data['nominal_capacity'][ix],float).reshape(-1)
                median_first=np.median(curves[:,:,:3, :150].astype(np.float32)[:,:,1],axis=-1)
                median_second=np.median(curves[:,:,:3,150:].astype(np.float32)[:,:,1],axis=-1)
                rows.append({'task':c.taskname(task),'split':split,'domain':domain,'n':len(ix),
                    'stored_curve_dtype':str(curves.dtype),'coordinate_exact_linspace_fraction':float(np.mean(coord==expected)),
                    'coordinate_max_abs_linspace_difference':float(np.max(np.abs(coord.astype(float)-expected))),
                    'first_half_positive_current_cycle_fraction':float(np.mean(median_first>.01)),
                    'second_half_negative_current_cycle_fraction':float(np.mean(median_second<-.01)),
                    'stored_nominal_capacity_mean':float(nominal.mean()),'stored_nominal_capacity_min':float(nominal.min()),'stored_nominal_capacity_max':float(nominal.max()),
                    'canonical_Q_mean':float(curves[:,:,2].astype(np.float64).mean()),
                    'canonical_Q_over_stored_nominal_mean':float(np.mean(curves[:,:,2].astype(np.float64)/nominal[:,None,None])) if np.all(nominal>0) else float('nan')})
        receipts.append({'task':task,'corpus_sha256':corpus,'split_audit':audit,'stats_sha256':c.metrics_prior.shash(stats)})
    files=['scripts/build_paper_canonical_corpus.py','scripts/run_n1_candidate_screen.py','src/paper_bdtf/prefix_curve_reconstruction.py',
        'baselines/BatteryMFormer/data_provider/data_loader_soh_optimized.py','report/N37_MAIN_REPORT.md']
    c.cwrite(c.ROOT/'results/n44_mechanism/SAMPLING_UNITS_BY_DOMAIN.csv',rows)
    c.jwrite(c.ROOT/'results/n44_mechanism/SAMPLING_SEMANTICS.json',{'source_code_sha256':{f:c.sha(c.ROOT/f) for f in files},
        'canonical_coordinate':'Verified directly against float16 linspace(0,1,300); not a measured or protocol SOC channel.',
        'current_voltage_mode_loader_units':{'voltage':'V','current':'A / nominal Ah = C-rate','capacity':'Ah (no nominal division in current_voltage branch)'},
        'loader_phase_intention':'charge150 then discharge150 after phase parsing; sign fractions are observations, not proof of physical alignment.',
        'cache_provenance_limit':'Reuse N37: 29 source reconstructions match capacity branch; not a global proof for every cached trajectory.',
        'corpora':receipts,'raw_files_reread':False,'normalization_changed':False,'forecast_inputs_changed':False})
    print(json.dumps({'rows':len(rows),'all_coordinate_linspace':all(r['coordinate_exact_linspace_fraction']==1 for r in rows)}))

if __name__=='__main__':main()
