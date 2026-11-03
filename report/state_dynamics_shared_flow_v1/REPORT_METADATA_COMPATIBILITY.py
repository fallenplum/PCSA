"""Report-only legacy metadata compatibility; numerical arrays are unchanged."""
from pathlib import Path
import inspect,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.state_dynamics_shared_flow import common as c
from scripts.state_dynamics_shared_flow import report as original


def main():
    seal=c.read(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')
    units=list(seal['all_units']);selected=seal['selected_backbone']
    if selected:
        for arm in ['CPTransformer-VIQ-FAIR','BatteryMFormer-VIQ-FAIR']:
            for fold in c.FOLDS:
                units.append(dict(stage='P3',arm=arm,fold=fold,seed=42,
                    name=f'P3_{fold}_{arm}_seed42',action='EXACT_FAIR_SELECTED_WEIGHT_REUSE'))
    assert all((c.PUBLIC/'evaluation_receipts'/(u['name']+'.json')).exists() for u in units)
    source=inspect.getsource(original.generate)
    before="active_parameters=rr['build']['active_parameters']"
    after="active_parameters=rr['build'].get('active_parameters')"
    assert source.count(before)==1
    namespace=dict(vars(original));exec(compile(source.replace(before,after),str(__file__),'exec'),namespace)
    c.write(c.PUBLIC/'REPORT_METADATA_COMPATIBILITY.json',dict(status='APPLIED_REPORT_ONLY',
        missing_legacy_active_parameter_count=None,unknown_is_not_zero=True,
        numerical_aggregation_changes=False,model_or_loss_or_selection_changes=False,
        new_optimizer_updates=0,script_sha256=c.sha(Path(__file__)),
        original_report_sha256=c.sha(Path(original.__file__))))
    namespace['generate'](units,selected)


if __name__=='__main__':main()
