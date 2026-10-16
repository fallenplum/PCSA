"""Record the single-output sklearn shape fix without changing experiment choices."""
import json
import n44b_common as c

def main():
    path=c.ROOT/'configs/N45_RETRIEVAL_LOCK.json';old=json.loads(path.read_text());oldsha=c.sha(path)
    previous=c.ROOT/'configs/N45_RETRIEVAL_LOCK_v0.json';assert not previous.exists()
    previous.write_bytes(path.read_bytes())
    run=c.ROOT/'results/n45/outer_HUST__inner_ISU_ILCC'
    replay=json.loads((run/'M4_REPLAY_VERIFICATION.json').read_text());assert replay['status']=='MATCH'
    old['source_preparation_lock_sha256']=oldsha
    old['protocol_repair']={'reason':'sklearn single-output predict returned 1D; explicit reshape to (n_query,n_horizons).',
        'stage':'first source-validation Ridge evaluation, before N45 inner retrieval metrics',
        'experimental_choices_changed':False,'first_completed_replay':replay,
        'discarded_replay_seconds':replay['replay_seconds'],'replay_required_again_because_no_checkpoint_saved':True}
    for p in ('scripts/n45_retrieval.py','scripts/run_n45_gate_a.py'):old['source_code_sha256'][p]=c.sha(c.ROOT/p)
    c.jwrite(path,old)
    c.jwrite(c.ROOT/'report/n45/PROTOCOL_REPAIR.json',{'original_lock_sha256':oldsha,'repaired_lock_sha256':c.sha(path),**old['protocol_repair']})
    print(json.dumps({'repair_recorded':True,'old_sha':oldsha,'new_sha':c.sha(path)}))

if __name__=='__main__':main()
