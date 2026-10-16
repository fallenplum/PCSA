"""Seal mechanism scope and original selected-state replay matrix before diagnostics."""
import json,time
import n44b_common as c

def main():
    path=c.ROOT/'configs/N44M_LOCK.json';assert not path.exists(),'LOCK_ALREADY_EXISTS'
    base=json.loads(c.LOCK.read_text());tasks=base['tasks'][:4]
    files=dict(base['source_code_sha256'])
    for name in ('run_n44m_replay.py','n44m_analysis.py','n44m_shift.py','prepare_n44m.py'):
        p='scripts/'+name;files[p]=c.sha(c.ROOT/p)
    protocol=c.ROOT/'report/n44_mechanism/PROTOCOL.md'
    matrix=[]
    for task in tasks:
        for cell in ('M0','M4','M6','M7'):
            p=c.ROOT/'results/n44_bmf_core/diagnostic'/cell/c.taskname(task)/'seed2024/manifest.json'
            original=json.loads(p.read_text());assert original['status']=='COMPLETE'
            matrix.append({'task':task,'cell':cell,'seed':2024,'selected_epoch':original['summary_row']['best_epoch'],
                'selected_hash':original['selected_state_hash'],'original_manifest_sha256':c.sha(p)})
    c.jwrite(path,{'experiment':'N44 selected-state mechanism follow-up, not architecture search',
        'parent_commit':'bec8abd965c4ecc842f17308b47d2b5b4cf52296','created':time.time(),'tasks':tasks,'cells':['M0','M4','M6','M7'],
        'replays':matrix,'source_code_sha256':files,'original_N44_lock_sha256':c.sha(c.LOCK),
        'protocol_sha256':c.sha(protocol),'permutation_seeds':[4401,4402,4403],
        'ridge_alpha':10,'gradient_batches':4,'gradient_batch_size':32,
        'gradient_mode':'FP32, dropout off, selected model, source-train only, no optimizer step',
        'no_new_forecasting_architecture':True,'outer_target_excluded':True,
        'storage':'RAM model states and representation arrays; only compact evidence tables written'})
    print(json.dumps({'replays':len(matrix),'lock_sha256':c.sha(path)}))

if __name__=='__main__':main()
