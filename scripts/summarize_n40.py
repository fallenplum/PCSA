"""Pure artifact summary; no training, reselection or held-out access."""
from n40_common import *
import collections


def collect():
    rows=[]
    for path in sorted(OUT.glob('*/*/outer_*/seed*/manifest.json')):
        manifest=json.loads(path.read_text())
        if manifest['status']=='COMPLETE':
            row=dict(manifest['summary_row'])
            row['stage']=path.relative_to(OUT).parts[0]
            row['manifest_path']=str(path.relative_to(ROOT))
            rows.append(row)
    return rows


def pair(rows,candidate,control):
    a={(r['task'],r['seed']):r for r in rows if r['cell']==candidate}
    b={(r['task'],r['seed']):r for r in rows if r['cell']==control}
    keys=sorted(a.keys()&b.keys())
    assert len(keys)==len(a)==len(b), ('MISSING_PAIR',candidate,control)
    gains=[b[k]['inner_holdout_mape_percent']-a[k]['inner_holdout_mape_percent'] for k in keys]
    bydomain=collections.defaultdict(list)
    byseed=collections.defaultdict(list)
    for k,gain in zip(keys,gains):
        bydomain[a[k]['inner_domain']].append(gain); byseed[k[1]].append(gain)
    return {'candidate':candidate,'control':control,'paired_fits':len(keys),
        'mean_gain_pp':float(np.mean(gains)),'positive_fits':int(sum(x>0 for x in gains)),
        'domains':len(bydomain),'positive_domains':int(sum(np.mean(v)>0 for v in bydomain.values())),
        'worst_domain_gain_pp':float(min(np.mean(v) for v in bydomain.values())),
        'positive_seed_means':int(sum(np.mean(v)>0 for v in byseed.values())),
        'domain_gains':{k:float(np.mean(v)) for k,v in bydomain.items()}}


def gate(rows,candidate,controls):
    rules=json.loads(LOCK.read_text())['expansion_rule']
    checks=[]
    for control in controls:
        x=pair(rows,candidate,control)
        threshold=rules['mean_gain_vs_E0_pp'] if control=='E0' else rules['mean_gain_vs_each_strong_control_pp']
        checks.append({**x,'required_gain_pp':threshold,
            'pass':x['mean_gain_pp']>=threshold and x['positive_domains']>=3
              and (control!='E0' or x['worst_domain_gain_pp']>=rules['worst_gain_vs_E0_pp'])})
    return {'candidate':candidate,'pass':all(x['pass'] for x in checks),'comparisons':checks}


def main():
    rows=collect()
    cwrite(OUT/'ALL_ACTUAL_FITS.csv',rows)
    domains=[]; resources=[]; routing=[]; horizons=[]
    for stage in sorted({r['stage'] for r in rows}):
        sr=[r for r in rows if r['stage']==stage]
        for cell in sorted({r['cell'] for r in sr}):
            cr=[r for r in sr if r['cell']==cell]
            resources.append({'stage':stage,'cell':cell,'fits':len(cr),
                'decoder_params':cr[0]['decoder_params'],'active_params':cr[0]['active_params'],
                'total_params':cr[0]['total_params'],'mean_fit_seconds':float(np.mean([r['wall_time_seconds'] for r in cr])),
                'mean_epochs':float(np.mean([r['epochs_ran'] for r in cr])),
                'mean_epoch_seconds':float(np.mean([r['wall_time_seconds']/r['epochs_ran'] for r in cr])),
                'max_peak_vram_bytes':max(r['peak_vram_bytes'] for r in cr)})
            for domain in sorted({r['inner_domain'] for r in cr}):
                dr=[r for r in cr if r['inner_domain']==domain]
                values=[r['inner_holdout_mape_percent'] for r in dr]
                domains.append({'stage':stage,'cell':cell,'inner_domain':domain,
                    'seeds':','.join(str(r['seed']) for r in dr),'seed_count':len(dr),
                    'mean_mape_percent':float(np.mean(values)),'std_mape_percent':float(np.std(values)),
                    'inner_batteries':dr[0]['inner_battery_count']})
        if stage=='screen' and len(sr)==24:
            jwrite(OUT/'SCREEN_DECISION.json',gate(sr,'E4',['E0','E1','E2','E3','E5']))
    for row in rows:
        run=ROOT/row['manifest_path'];run=run.parent
        diagnostic=run/'selected_decoder_diagnostics_corrected.json'
        if not diagnostic.exists(): diagnostic=run/'selected_decoder_diagnostics.json'
        diag=json.loads(diagnostic.read_text())
        if diag.get('route_present'):
            routing.append({'stage':row['stage'],'cell':row['cell'],'task':row['task'],'seed':row['seed'],
                'joint_gate_mean':diag['gate_mean'][0],'joint_gate_std':diag['gate_std'][0],
                'mean_horizon_std':diag['mean_horizon_std'],'mean_between_battery_std':diag['mean_between_battery_std'],
                'mean_entropy':diag['mean_entropy'],'joint_contribution_abs_soh_pp':diag['joint_contribution_abs_soh_pp'],
                'mlp_contribution_abs_soh_pp':diag['mlp_contribution_abs_soh_pp']})
        import csv
        with (run/'metrics_by_battery.csv').open(newline='') as f:
            batteryrows=list(csv.DictReader(f))
        for window in ('h1_100','h101_500','h501_plus','h1001_plus'):
            values=[float(v[window+'_mape_percent']) for v in batteryrows if v.get(window+'_mape_percent')]
            horizons.append({'stage':row['stage'],'cell':row['cell'],'task':row['task'],
                'domain':row['inner_domain'],'seed':row['seed'],'window':window,
                'eligible_batteries':len(values),'mean_mape_percent':float(np.mean(values)) if values else None})
    cwrite(OUT/'DOMAIN_RESULTS.csv',domains);cwrite(OUT/'RESOURCE_SUMMARY.csv',resources)
    cwrite(OUT/'ROUTING_SUMMARY.csv',routing);cwrite(OUT/'HORIZON_RESULTS.csv',horizons)
    print(json.dumps({'actual_completed_fits':len(rows),'screen_means':{
        c:float(np.mean([r['inner_holdout_mape_percent'] for r in rows if r['stage']=='screen' and r['cell']==c]))
        for c in sorted({r['cell'] for r in rows if r['stage']=='screen'})}},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
