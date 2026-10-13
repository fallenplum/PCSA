"""Additional postfit implementation checks; never alter the frozen model."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from n36_common import *

def test_first100_reference_boundary():
    torch.set_num_threads(4)
    x=torch.zeros(2,103,4,300);m=torch.ones(2,103,dtype=torch.bool)
    a=reference_change(x,m);x[:,100:]=1234;b=reference_change(x,m)
    assert all(torch.equal(u,v) for u,v in zip(a,b))

def test_learned_delta_detects_opposite_operational_trends():
    x=torch.zeros(2,100,4,300);m=torch.ones(2,100,dtype=torch.bool)
    trend=torch.linspace(0,1,100)[:,None,None]
    x[0,:,:3]=trend;x[1,:,:3]=-trend
    model,_,_=build('A2',2024,torch.device('cpu'));model.eval()
    with torch.no_grad():v=model.representations(x,torch.zeros(2,100,3),m)['z_delta']
    assert not torch.equal(v[0],v[1])

def test_same_structure_input_controls_share_initialized_state():
    hashes=[]
    for c in ['A2','A3','A4','A5','A6','A7','A8','A9','A10','A13','A14','A15']:
        model,_,_=build(c,2024,torch.device('cpu'));hashes.append(thash(model.state_dict()))
    assert len(set(hashes))==1

def test_histories_and_final_scores_are_frozen():
    lock=json.loads(LOCKPATH.read_text())
    for p,h in lock['source_code_sha256'].items():assert sha(ROOT/p)==h
    for path in (OUT/'P2').glob('*/*/seed*/manifest.json'):
        manifest=json.loads(path.read_text())
        assert manifest['status']=='COMPLETE' and manifest['inner_assessment_count']==1
        for p,h in manifest['artifact_sha256'].items():assert sha(path.parent/p)==h
