"""Declare one response-calibration revision after all initial results."""
from n40_common import *
from summarize_n40 import collect
from run_n40_revision import build as revision_build
import time


def main():
    path=ROOT/'configs/N40_REVISION_LOCK.json'
    assert not path.exists(),'ONLY_ONE_REVISION_ALLOWED'
    rows=[r for r in collect() if r['stage']=='screen']
    assert len(rows)==24
    decision=json.loads((OUT/'SCREEN_DECISION.json').read_text())
    assert not decision['pass']
    lock=json.loads(LOCK.read_text())
    lock['protocol']='N40_SINGLE_TEMPERATURE_RESPONSE_REVISION_V1'
    lock.update(created_at_unix=time.time(),revision_round=1,screen_lock_sha256=sha(LOCK),
        cells=['E3R','E4R'],temperature=.1,temperature_search=False,
        candidate='E4R',static_control='E3R',unchanged_single_control='screen/E5',
        reasoning='E4 improves E0/E2/E5 but loses to static E3. Selected gates remain near0.5 with very small history/time variation. Set one fixed T=.1 in both dynamic/static routes; preserve exact weights, zero start, feature FiLM and loss. No temperature sweep or router auxiliary loss.',
        first_screen_decision=decision,
        expansion_comparisons=['E0','E1','E2','E3','E3R','E5'],
        revision_initial_checks={})
    torch.set_num_threads(4)
    for cell,parent in [('E3R','E3'),('E4R','E4')]:
        a,_,_=build(parent,2024,torch.device('cpu'))
        b,_,_=revision_build(cell,2024,torch.device('cpu'))
        assert thash(a.state_dict())==thash(b.state_dict())
        assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())
        lock['revision_initial_checks'][cell]={'full_state_identical_to':parent,
            'state_hash':thash(a.state_dict()),'same_parameter_count':True,
            'only_changed_forward':'gate logits divided by fixed0.1'}
    for p in ['src/models/n40_adaptive_refinement/revision.py','scripts/run_n40_revision.py',
              'scripts/prepare_n40_revision.py','scripts/n40_corrected_diagnostics.py']:
        lock['source_code_sha256'][p]=sha(ROOT/p)
    jwrite(path,lock)
    print(json.dumps({'status':'READY_FOR_ONE_REVISION','fits':8,'temperature':.1,'lock_sha256':sha(path)}))


if __name__=='__main__':
    main()
