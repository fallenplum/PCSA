"""Read-only statistical cross-check; default mode uses synthetic risks only.

--actual is fail-closed until the full new source seal and COMPLETE exist.
No model construction, prediction, optimizer or target-driven selection occurs.
"""
from pathlib import Path
import argparse, csv, json, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.multiprefix_signal_confirmation import common as c
from scripts.multiprefix_signal_confirmation import report as frozen


def close(a,b,label):
    if a is None or b is None:
        assert a is b,label
    else:
        assert abs(float(a)-float(b))<=1e-11*max(1.,abs(float(b))),label


def reference_bootstrap(groups,coverage):
    rng=np.random.default_rng(20261103)
    draws=[]
    for fold in c.FOLDS:
        values=np.asarray(groups[fold],np.float64)
        assert len(values)
        # Sampling paired differences, never separately resampling model arms.
        draws.append(rng.choice(values,size=(10000,len(values)),replace=True).mean(axis=1))
    estimates=np.asarray(draws).sum(axis=0)/len(c.FOLDS)
    lo=(1.-coverage)/2.
    return dict(estimate=sum(np.mean(groups[f]) for f in c.FOLDS)/len(c.FOLDS),
        lower=float(np.quantile(estimates,lo)),upper=float(np.quantile(estimates,1.-lo)))


def synthetic_review():
    units=[dict(arm=a,seed=s,fold=f,name=f'synthetic_{f}_{a}_{s}')
        for a in frozen.ARMS for s in frozen.SEEDS for f in c.FOLDS]
    table=frozen.Tables(units)
    errors={'P-SINGLE':(3.,-2.,4.),'P-MULTI':(2.,-2.,2.),
        'O-SINGLE':(4.,-3.,6.),'O-MULTI':(1.,-4.,2.)}
    for ai,arm in enumerate(frozen.ARMS):
        for si,seed in enumerate(frozen.SEEDS):
            for fi,fold in enumerate(c.FOLDS):
                rows=[]
                for window,names in [('full',('a','b','c','d')),('near',('a','b','c')),
                    ('far1000',('b','c','d'))]:
                    for j,name in enumerate(names):
                        magnitude=abs(errors[arm][si])*(1.+.03*fi+.1*j)
                        rows.append(dict(battery_id=name,domain=fold,window=window,points=10,
                            MAPE=magnitude,MAE=magnitude*.01,RMSE=magnitude*.012,
                            signed_bias=0.,level_MSE=0.,centered_MSE=magnitude*.0001))
                # Deliberately vary serialization order by arm and seed.
                if (ai+si)%2:rows.reverse()
                table.cache[(f'synthetic_{fold}_{arm}_{seed}','target')]=rows
    averaged=table.cells('O-MULTI',frozen.SEEDS)
    expected=sum(abs(x) for x in errors['O-MULTI'])/3.
    close(averaged[c.FOLDS[0]]['a']['MAPE'],expected,'seed_risk_average')
    assert abs(expected-abs(sum(errors['O-MULTI'])/3.))>.1,'fixture_must_separate_risk_and_prediction_average'
    domain=frozen.differences(table,'O-MULTI','O-SINGLE',frozen.SEEDS)
    for fi,row in enumerate(domain):
        wanted=(sum(abs(x) for x in errors['O-SINGLE'])-sum(abs(x) for x in errors['O-MULTI']))/3.*(1.+.03*fi+.15)
        close(row['MAPE_gain'],wanted,'ID_paired_seed_average')
    windows=frozen.joint_windows(table,'O-MULTI','O-SINGLE',frozen.SEEDS)
    assert all(r['cells']==2 for r in windows),'near_far_intersection_not_union'
    # Unequal cell counts must not turn the primary estimand into cell pooling.
    groups=dict(zip(c.FOLDS,([0.,2.],[2.,4.,6.],[0.]*5,[9.]*7)))
    got=frozen.paired_bootstrap(groups,.975);want=reference_bootstrap(groups,.975)
    for key in want:close(got[key],want[key],'independent_bootstrap_'+key)
    close(got['estimate'],3.5,'four_domain_equal_point')
    assert abs(got['estimate']-np.mean(np.concatenate(list(groups.values()))))>.5
    assert got['coverage']==.975 and got['replicates']==10000
    assert got==frozen.paired_bootstrap(groups,.975),'fixed_seed_determinism'
    # Analytic Binomial(8,.5)/8 fixture: 97.5% limits are 1/8 and 7/8.
    binomial={f:[0.,1.] for f in c.FOLDS}
    iv=frozen.paired_bootstrap(binomial,.975)
    close(iv['estimate'],.5,'binomial_point');close(iv['lower'],.125,'binomial_lower');close(iv['upper'],.875,'binomial_upper')
    # A favorable same-training increment need not imply positive interaction.
    p_single,p_multi,o_single,o_multi=10.,6.,8.,5.
    assert p_multi-o_multi>0 and (o_single-o_multi)-(p_single-p_multi)<0
    return dict(status='PASS',mode='synthetic_only',new_target_files_read=0,
        model_forward_calls=0,optimizer_updates=0,checks=[
        'same_battery_seed_risks_averaged_before_resampling',
        'serialized_ID_order_does_not_change_method_pairing',
        'unequal_domain_sample_sizes_keep_four_domain_equal_weight',
        'paired_difference_resampling_matches_independent_choice_reference',
        'fixed_seed_10000_replicates_and_975_interval',
        'analytic_binomial_interval_fixture',
        'near_far_same_cell_intersection_not_union',
        'same_training_increment_distinguished_from_interaction'])


def actual_review():
    assert (c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json').exists(),'NO_NEW_SOURCE_SEAL_NO_TARGET_ACCESS'
    assert (c.PUBLIC/'COMPLETE.json').exists(),'REVIEW_REQUIRES_ALL_48_EVALUATIONS_COMPLETE'
    assert c.read(c.PUBLIC/'COMPLETE.json')['status']=='COMPLETE_VERIFIED'
    c.verify_lock()
    units=c.units();by={(u['arm'],u['seed'],u['fold']):u for u in units}
    data={}
    for unit in units:
        rows=c.read(c.PRIVATE/'evaluations'/unit['name']/'target_cells.json')
        for window in frozen.WINDOWS:
            selected={r['battery_id']:r for r in rows if r['window']==window}
            assert len(selected)==sum(r['window']==window for r in rows)
            data[unit['arm'],unit['seed'],unit['fold'],window]=selected
    # All methods and seeds use identical cells and legal point counts per window.
    for fold in c.FOLDS:
        for window in frozen.WINDOWS:
            reference=data['P-SINGLE',42,fold,window]
            for arm in frozen.ARMS:
                for seed in frozen.SEEDS:
                    value=data[arm,seed,fold,window]
                    assert set(value)==set(reference),f'SUPPORT_DIFFERENCE {arm} {seed} {fold} {window}'
                    for name in value:assert value[name]['points']==reference[name]['points']
    def average(arm,fold,window,key,seeds=frozen.SEEDS):
        names=sorted(data[arm,seeds[0],fold,window])
        return {i:sum(data[arm,s,fold,window][i][key] for s in seeds)/len(seeds) for i in names}
    def read_csv(name):
        with (c.PUBLIC/(name+'.csv')).open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))
    primary=read_csv('PRIMARY_RESULTS');per_seed=read_csv('PER_SEED');winrows=read_csv('WINDOW_RESULTS')
    checks=0
    for arm in frozen.ARMS:
        for key in ('MAPE','MAE','RMSE'):
            maps=[average(arm,f,'full',key) for f in c.FOLDS]
            domain_risk=sum(np.mean(list(m.values())) for m in maps)/4.
            battery_risk=np.mean([v for m in maps for v in m.values()])
            r=next(r for r in primary if r['group']=='ALL_THREE' and r['arm']==arm and r['role']=='target')
            close(float(r[key]),domain_risk,'primary_domain_equal');close(float(r['battery_equal_'+key]),battery_risk,'battery_equal_sensitivity');checks+=2
            for seed in frozen.SEEDS:
                wanted=sum(np.mean(list(average(arm,f,'full',key,(seed,)).values())) for f in c.FOLDS)/4.
                row=next(r for r in per_seed if r['arm']==arm and int(r['seed'])==seed and r['role']=='target' and r['window']=='full')
                close(float(row[key]),wanted,'per_seed_full');checks+=1
        for window in frozen.WINDOWS:
            maps=[average(arm,f,window,'MAE') for f in c.FOLDS]
            nonempty=[m for m in maps if m]
            row=next(r for r in winrows if r['group']=='ALL_THREE' and r['arm']==arm and r['role']=='target' and r['window']==window)
            close(float(row['MAE']) if row['MAE']!='' else None,np.mean([np.mean(list(m.values())) for m in nonempty]) if nonempty else None,'window_support_macro')
            assert int(row['cell_appearances'])==sum(map(len,maps));checks+=2
    saved=c.read(c.PUBLIC/'PAIRED_INTERVALS.json')['comparisons'];interval_results={}
    for label,candidate,control,coverage in frozen.COMPARISONS:
        interval_results[label]={}
        for key in ('MAPE','MAE'):
            groups={}
            for fold in c.FOLDS:
                a,b=average(candidate,fold,'full',key),average(control,fold,'full',key)
                groups[fold]=[b[i]-a[i] for i in sorted(a)]
            reference=reference_bootstrap(groups,coverage)
            for k in reference:close(saved[label][key][k],reference[k],label+'.'+key+'.'+k);checks+=1
            close(saved[label][key]['coverage'],coverage,label+'.coverage');checks+=1
            interval_results[label][key]=reference
    interaction={}
    for key in ('MAPE','MAE'):
        groups={}
        for fold in c.FOLDS:
            ps,pm,os,om=(average(a,fold,'full',key) for a in ('P-SINGLE','P-MULTI','O-SINGLE','O-MULTI'))
            groups[fold]=[(os[i]-om[i])-(ps[i]-pm[i]) for i in sorted(ps)]
        reference=reference_bootstrap(groups,.95);interaction[key]=reference
        actual=c.read(c.PUBLIC/'INTERACTION.json')['G_O_minus_G_P'][key]
        for k in reference:close(actual[k],reference[k],'interaction.'+key+'.'+k);checks+=1
    joint_rows=read_csv('NEAR_FAR_SAME_CELL');neutral=[];risk_results={}
    for label,candidate,control,_ in frozen.COMPARISONS:
        joint_means={w:[] for w in ('near','far1000')}
        domain_MAPE=[];domain_MAE=[];domain_relative=[]
        for fold in c.FOLDS:
            ca,co=average(candidate,fold,'full','MAPE'),average(control,fold,'full','MAPE')
            x,y=np.mean(list(ca.values())),np.mean(list(co.values()))
            domain_MAPE.append(float(y-x));domain_relative.append(float((y-x)/y))
            ca,co=average(candidate,fold,'full','MAE'),average(control,fold,'full','MAE')
            domain_MAE.append(float(np.mean(list(co.values()))-np.mean(list(ca.values()))))
            cn,cf,un,uf=(average(a,fold,w,'MAE') for a,w in ((candidate,'near'),(candidate,'far1000'),(control,'near'),(control,'far1000')))
            names=sorted(set(cn)&set(cf)&set(un)&set(uf));dn=np.asarray([un[i]-cn[i] for i in names]);df=np.asarray([uf[i]-cf[i] for i in names])
            row=next(r for r in joint_rows if r['comparison']==label and r['group']=='ALL_THREE' and r['fold']==fold)
            expected=dict(cells=len(names),both_improved=int(((dn>0)&(df>0)).sum()),both_worse=int(((dn<0)&(df<0)).sum()),near_good_far_bad=int(((dn>0)&(df<0)).sum()),near_bad_far_good=int(((dn<0)&(df>0)).sum()))
            for k,v in expected.items():assert int(row[k])==v;checks+=1
            tied=int(((dn==0)|(df==0)).sum());assert sum(expected[k] for k in expected if k!='cells')+tied==len(names)
            neutral.append(dict(comparison=label,fold=fold,common_cells=len(names),one_or_both_windows_tied=tied))
            if names:
                joint_means['near'].append((np.mean([cn[i] for i in names]),np.mean([un[i] for i in names])))
                joint_means['far1000'].append((np.mean([cf[i] for i in names]),np.mean([uf[i] for i in names])))
        seed_positive=[]
        for seed in frozen.SEEDS:
            effects=[]
            for key in ('MAPE','MAE'):
                effects.append(np.mean([np.mean(list(average(control,f,'full',key,(seed,)).values()))-
                    np.mean(list(average(candidate,f,'full',key,(seed,)).values())) for f in c.FOLDS]))
            seed_positive.append(all(v>0 for v in effects))
        total_control=np.mean([np.mean(list(average(control,f,'full','MAPE').values())) for f in c.FOLDS])
        criteria=dict(relative_MAPE_at_least2pct=np.mean(domain_MAPE)/total_control>=.02,
            native_MAE_gain_at_least0005=np.mean(domain_MAE)>=.0005,
            all_three_seed_directions_positive=all(seed_positive),
            at_least_three_domains_MAPE_positive=sum(v>0 for v in domain_MAPE)>=3,
            no_domain_MAPE_degradation_over5pct=all(v>=-.05 for v in domain_relative),
            same_cell_domain_equal_window_safety=all(v and np.mean([a for a,b in v])<=1.05*np.mean([b for a,b in v]) for v in joint_means.values()))
        criteria={k:bool(v) for k,v in criteria.items()}
        filename={'G_O':'MULTIPREFIX_REPRODUCIBILITY','G_P':'POOLED_MULTIPREFIX_GAIN','OBSERVER_INCREMENT':'OBSERVER_INCREMENT_OVER_POOLED'}[label]
        assert c.read(c.PUBLIC/(filename+'.json'))['criteria']==criteria,'PRACTICAL_CRITERIA_DIFFERENCE '+label
        risk_results[label]=criteria;checks+=len(criteria)
    return dict(status='PASS',mode='all_48_complete_read_only',checks=checks,
        intervals_independently_recomputed=interval_results,interaction_independently_recomputed=interaction,
        practical_criteria_independently_recomputed=risk_results,same_cell_neutral_support=neutral,
        positive_same_training_increment_does_not_establish_positive_interaction=True,
        new_model_forward_calls=0,new_optimizer_updates=0,
        primary_tables_or_classification_criteria_changed=False)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--actual',action='store_true');args=parser.parse_args()
    source=ROOT/'scripts/multiprefix_signal_confirmation/report.py';before=c.sha(source)
    result=actual_review() if args.actual else synthetic_review()
    assert c.sha(source)==before,'FROZEN_REPORT_CHANGED_DURING_REVIEW'
    result.update(frozen_report_sha256=before,review_script_sha256=c.sha(Path(__file__)))
    name='STATISTICAL_LOGIC_REVIEW_ACTUAL.json' if args.actual else 'STATISTICAL_LOGIC_REVIEW_SYNTHETIC.json'
    c.write(c.REPORT/name,result)
    print('STATISTICAL_LOGIC_REVIEW_PASS',result['mode'],flush=True)


if __name__=='__main__':main()
