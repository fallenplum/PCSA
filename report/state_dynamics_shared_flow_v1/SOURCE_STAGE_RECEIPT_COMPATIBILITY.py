"""Administrative P3 trigger receipt, without changing stage choices or fitting.

The frozen stage driver reads P3_SOURCE_DECISION.json at the source seal, but
does not write its triggered-path receipt. This companion materializes that
receipt from the existing P1 gate and P2 completion only. No target read.
"""
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.state_dynamics_shared_flow import common as c


def main():
    while not (c.PUBLIC/'P2_SOURCE_DECISION.json').exists():time.sleep(5)
    p1=c.read(c.PUBLIC/'P1_SOURCE_DECISION.json')
    p2=c.read(c.PUBLIC/'P2_SOURCE_DECISION.json')
    assert p1['selected_backbone'] and p2['P3_triggered']
    assert p2['status']=='COMPLETE_NO_IMPLEMENTATION_FAILURE'
    target=c.PUBLIC/'P3_SOURCE_DECISION.json'
    receipt=dict(status='TRIGGERED_BY_PREREGISTERED_SOURCE_RULE',
        selected_backbone=p1['selected_backbone'],authorized_new_fits=28,
        basis='P1_SOURCE_GATE_AND_P2_IMPLEMENTATION_INTEGRITY',
        P1_decision_sha256=c.sha(c.PUBLIC/'P1_SOURCE_DECISION.json'),
        P2_decision_sha256=c.sha(c.PUBLIC/'P2_SOURCE_DECISION.json'),
        target_results_read=False,new_optimizer_updates=0,
        compatibility_scope='missing_administrative_trigger_receipt_only',
        script_sha256=c.sha(Path(__file__)))
    if target.exists():assert c.read(target)==receipt
    else:c.write(target,receipt)
    print('P3_TRIGGER_RECEIPT_MATERIALIZED',flush=True)


if __name__=='__main__':main()
