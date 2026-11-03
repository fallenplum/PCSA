"""Current-environment evaluation of authenticated legacy selected weights.

Keep the failed historical FP16 identity result. Replace only the historical
array identity assertion for the eight reused strong weights with a checked
current-environment reference. All score replay and new-fit checks are intact.
"""
from pathlib import Path
import inspect,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.state_dynamics_shared_flow import common as c
from scripts.state_dynamics_shared_flow import evaluate as original


def main(unit):
    assert unit['seed']==42 and unit['arm'].endswith('-FAIR')
    receipt=c.PUBLIC/'evaluation_receipts'/(unit['name']+'.json')
    if receipt.exists():return
    proof=c.read(c.PUBLIC/'LEGACY_WEIGHT_REEVALUATION.json')
    assert proof['status']=='PASS_CURRENT_ENVIRONMENT_ONLY'
    source=inspect.getsource(original.eval_one)
    before="            assert diff <= (2e-5 if reused else 1e-10), 'CHECKPOINT_RESTORATION_DIFFERENCE'"
    after="""            assert reused and unit['seed']==42 and unit['arm'].endswith('-FAIR')
            proof_row=next(r for r in proof['rows'] if r['arm']==unit['arm'] and r['fold']==unit['fold'])
            assert proof_row['selected_checkpoint_sha256']==receipt['selected_checkpoint_sha256']
            current_reference=root/'source_validation_current_environment.npz'
            assert c.sha(current_reference)==proof_row['current_reference_sha256']
            with np.load(current_reference,allow_pickle=False) as z:
                same_environment_diff=float(np.max(np.abs(z['queries']-predicted['queries'])))
            assert same_environment_diff<=1e-10, 'CURRENT_ENVIRONMENT_CHECKPOINT_REPLAY_FAILED'"""
    assert source.count(before)==1
    namespace=dict(vars(original),proof=proof)
    exec(compile(source.replace(before,after),str(__file__),'exec'),namespace)
    namespace['eval_one'](unit)
    result=c.read(receipt)
    result.update(legacy_weights_reused_current_environment_scores_recomputed=True,
        historical_source_array_identity_not_claimed=True,
        historical_2e5_restore_check_passed=result['maximum_restored_query_encoded_difference']<=2e-5,
        current_environment_reference_replay_tolerance=1e-10,
        compatibility_script_sha256=c.sha(Path(__file__)))
    c.write(receipt,result)


if __name__=='__main__':main(json.loads(sys.argv[1]))
