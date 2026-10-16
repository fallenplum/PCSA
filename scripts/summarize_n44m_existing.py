"""Paired existing evidence only; no training and no change to original artifacts."""
import csv,json
from collections import defaultdict
import numpy as np
import n44b_common as c

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    tasks=json.loads(c.LOCK.read_text())['tasks'][:4];out=c.ROOT/'results/n44_mechanism'
    comparisons=[];risks=[];horizons=[]
    for task in tasks:
        name=c.taskname(task);entries={}
        for cell in ('M0','M1','M2','M3','M4','M5','M6','M7','S0','S1'):
            run=c.OUT/'diagnostic'/cell/name/'seed2024';m=json.loads((run/'manifest.json').read_text());row=m['summary_row']
            inner=read(run/'metrics_by_battery.csv');entries[cell]={r['battery_id']:r for r in inner}
            for split,filename in [('inner','metrics_by_battery.csv'),('source_val','source_validation_metrics_by_battery.csv')]:
                grouped=defaultdict(list)
                for r in read(run/filename):grouped[r['dataset']].append(r)
                for domain,rr in grouped.items():
                    risks.append({'task':name,'cell':cell,'split':split,'domain':domain,'n':len(rr),
                        'mape_percent':float(np.mean([float(r['mape_percent']) for r in rr])),
                        'signed_bias_soh_pp':20*float(np.mean([float(r['bias_encoded']) for r in rr])),
                        'source_selected_epoch':row['best_epoch']})
            for window in ('window_100_150','window_100_300','window_500_5000'):
                values=[float(r[window+'_mape_percent']) for r in inner];finite=np.isfinite(values)
                horizons.append({'task':name,'cell':cell,'window':window,'n':int(finite.sum()),
                    'mape_percent':float(np.asarray(values)[finite].mean()) if finite.any() else float('nan')})
        for cell in ('M0','M4','M6','M7','S0'):
            a=entries[cell];b=entries['S1'];assert set(a)==set(b)
            gains=np.asarray([float(b[k]['mape_percent'])-float(a[k]['mape_percent']) for k in a])
            comparisons.append({'task':name,'inner_domain':task['inner_holdout'],'cell':cell,'control':'S1','n':len(gains),
                'mean_gain_pp':float(gains.mean()),'median_gain_pp':float(np.median(gains)),
                'positive_battery_fraction':float(np.mean(gains>0)),
                'mean_bias_real_soh_pp':20*float(np.mean([float(r['bias_encoded']) for r in a.values()]))})
    c.cwrite(out/'EXISTING_PAIRED_COMPARISONS.csv',comparisons);c.cwrite(out/'EXISTING_SOURCE_INNER_RISKS.csv',risks);c.cwrite(out/'EXISTING_HORIZON_RISKS.csv',horizons)
    print(json.dumps({'Stanford': [r for r in comparisons if r['inner_domain']=='Stanford_2']}))

if __name__=='__main__':main()
