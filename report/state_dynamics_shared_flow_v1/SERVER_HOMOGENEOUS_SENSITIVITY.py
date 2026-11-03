"""Predeclared environment sensitivity: existing risk rows, no model calls."""
from pathlib import Path
import csv,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.state_dynamics_shared_flow import common as c
from scripts.state_dynamics_shared_flow.report import csv_write


def run():
    spec=c.read(c.PUBLIC/'SERVER_HOMOGENEOUS_SENSITIVITY_REGISTRATION.json')
    assert (c.PUBLIC/'COMPLETE.json').exists()
    with (c.PUBLIC/'PER_DOMAIN.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    selected=c.read(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')['selected_backbone']
    arms=['C0','C-'+selected+'S','C-'+selected+'U','CPTransformer-VIQ-FAIR','BatteryMFormer-VIQ-FAIR']
    out=[];domains=[]
    for arm in arms:
        for role in ['source','target']:
            for window in ['full','near','mid','far800','far1000','tail']:
                group=[r for r in rows if r['arm']==arm and int(r['seed']) in spec['seeds'] and r['role']==role and r['window']==window]
                assert len(group)==8
                valid=[r for r in group if r['MAPE']!='']
                out.append(dict(arm=arm,role=role,window=window,seeds='3407/2024',
                    supported_seed_contexts=len(valid),
                    **{k:float(np.mean([float(r[k]) for r in valid])) if valid else None for k in ['MAPE','MAE','RMSE']}))
                for fold in c.FOLDS:
                    rr=[r for r in group if r['fold']==fold];assert len(rr)==2
                    use=[r for r in rr if r['MAPE']!='']
                    domains.append(dict(arm=arm,fold=fold,role=role,window=window,seeds='3407/2024',
                        supported_seeds=len(use),cells_per_seed=rr[0]['cells'],points_per_seed=rr[0]['points'],
                        **{k:float(np.mean([float(r[k]) for r in use])) if use else None for k in ['MAPE','MAE','RMSE']}))
    csv_write('SERVER_HOMOGENEOUS_SEED_SENSITIVITY',out)
    csv_write('SERVER_HOMOGENEOUS_PER_DOMAIN',domains)
    c.write(c.PUBLIC/'SERVER_HOMOGENEOUS_SENSITIVITY_COMPLETION.json',dict(status='COMPLETE_REPORTING_ONLY',
        registration_sha256=c.sha(c.PUBLIC/'SERVER_HOMOGENEOUS_SENSITIVITY_REGISTRATION.json'),
        script_sha256=c.sha(Path(__file__)),new_optimizer_updates=0,new_model_forwards=0,
        main_registered_tables_replaced=False,seeds_averaged_as_risks_not_predictions=True,
        training_environment_effects_claimed_eliminated_from_original_3seed_table=False))
    print('SERVER_HOMOGENEOUS_SENSITIVITY_COMPLETE',flush=True)


if __name__=='__main__':run()
