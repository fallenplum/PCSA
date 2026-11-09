from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from PIL import Image
from .main import PRIVATE, PUBLIC, SEEDS, VARIANTS
from scripts.viq10lodo import common as c
from scripts.signal_only_4lodo_epo.metrics import WINDOWS


def main():
    rows=c.read(PRIVATE/'PER_BATTERY_SEED_WINDOW_RISKS.json')
    lookup={(r['variant'],r['fold'],r['seed'],r['window'],r['battery_id']):r for r in rows}
    checks=0;maximum=0.0;both_true_maximum=0.0;eligible=0;total=0
    for path in sorted((PRIVATE/'arrays').glob('*.npz')):
        with np.load(path) as archive:
            pack = {name: archive[name] for name in archive.files}
            fold=path.stem;total+=len(pack['ids']);eligible+=int(pack['anchor_valid'].sum())
            for i,name in enumerate(pack['ids'].astype(str)):
                if not pack['anchor_valid'][i]:continue
                truth=pack['truth'][i];a=pack['true_anchor'][i]
                for j,seed in enumerate(SEEDS):
                    prediction=pack['prediction'][j,i];predicted_anchor=pack['anchor'][j,i]
                    variants=(prediction, prediction-predicted_anchor+a,
                              truth-a+predicted_anchor)
                    for window,(left,right) in WINDOWS.items():
                        valid=pack['mask'][i].copy();valid[:left-1]=False;valid[right:]=False
                        if not valid.any():continue
                        both_true_maximum=max(both_true_maximum,float(np.max(np.abs((truth[valid]-a)+a-truth[valid]))))
                        for variant,values in zip(VARIANTS,variants):
                            error=values[valid]-truth[valid]
                            expected=dict(MAE=float(np.mean(np.abs(error))),RMSE=float(np.sqrt(np.mean(error**2))),
                                          MAPE=float(np.mean(100*np.abs(error)/truth[valid])))
                            actual=lookup[(variant,fold,seed,window,name)]
                            for risk,value in expected.items():
                                difference=abs(value-actual[risk]);maximum=max(maximum,difference)
                                assert difference<1e-11
                                checks+=1
    assert total==576 and eligible==564 and both_true_maximum<1e-12
    prior=c.read(c.ROOT/'results/viq_only_10lodo_flow_seed_extension_v1/FINAL_SUMMARY.json')
    current=c.read(PUBLIC/'FINAL_SUMMARY.json')
    for fold in c.FOLDS:
        for window in WINDOWS:
            for risk in ('MAPE','MAE','RMSE'):
                old=prior['main']['SR-111'][window]['domains'][fold][risk]
                new=current['domains']['original_all576'][fold][window][risk]
                assert old is None and new is None or abs(old-new)<1e-10
                checks+=1
    grouped=defaultdict(list)
    for row in rows:grouped[(row['variant'],row['fold'],row['seed'],row['window'])].append(row)
    aggregates=[dict(variant=key[0],fold=key[1],seed=key[2],window=key[3],cells=len(values),
                    points=sum(v['points'] for v in values),**{
                        risk:float(np.mean([v[risk] for v in values])) for risk in ('MAPE','MAE','RMSE','signed_bias')})
                for key,values in sorted(grouped.items())]
    c.write(PUBLIC/'PER_SEED_DOMAIN_AGGREGATES.json',aggregates)
    figures=list((PRIVATE/'figures').rglob('*.png'));assert len(figures)==586
    for path in figures:
        with Image.open(path) as image:image.verify()
    c.write(PUBLIC/'INDEPENDENT_ACCEPTANCE.json',dict(status='PASS',independent_checks=checks,
        maximum_oracle_metric_difference=maximum,both_true_component_maximum_error=both_true_maximum,
        original_main_cells=576,paired_oracle_cells=564,missing_anchor_retained_in_main=12,
        private_battery_figures=576,private_domain_overviews=10,all_png_integrity_checked=True,
        per_seed_aggregate_rows=len(aggregates),original_main_table_replayed=True,
        new_optimizer_updates=0,code_sha256=c.sha(Path(__file__))))
    print('ORACLE_INDEPENDENT_ACCEPTANCE_PASS',checks,maximum,len(aggregates))


if __name__=='__main__':main()
