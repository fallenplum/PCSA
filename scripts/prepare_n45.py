"""Seal fixed decisions before any N45 internal forecasting metric is computed."""
import json,subprocess,time
import n44b_common as c

def main():
    path=c.ROOT/'configs/N45_RETRIEVAL_LOCK.json';assert not path.exists(),'LOCK_EXISTS'
    parent='b78ebc6f35ae15e69ecc1e3e6c133fb56826ce3a'
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=c.ROOT,text=True).strip()==parent
    old=json.loads((c.ROOT/'configs/N44M_LOCK.json').read_text())
    files=dict(old['source_code_sha256'])
    for p in c.ROOT.glob('scripts/*n45*.py'):files[p.relative_to(c.ROOT).as_posix()]=c.sha(p)
    c.jwrite(path,{'experiment':'N45 Gate A source-only future-value retrieval','parent_commit':parent,'created':time.time(),
        'tasks':old['tasks'],'seed':2024,'top_m':5,'temperature':.1,'alpha':.25,'ridge_alpha':10.,
        'support_min_count':2,'support_min_weight_mass':.20,'support_threshold':'max(.8,source_train_LOO_coverage_quantile_.1)',
        'value_permutation_seed':4501,'gate_mean_gain_pp':.03,'gate_positive_domains':3,'gate_max_domain_loss_pp':.20,
        'gate_control_wins_each':3,'source_code_sha256':files,
        'protocol_sha256':c.sha(c.ROOT/'report/n45/PROTOCOL.md'),
        'user_prompt_sha256':c.sha(c.ROOT.parent/'N45_Retrieval_Memory_Research_Experiment_Prompt.md'),
        'replay_reference':old['replays'],'outer_target_excluded':True,'no_gate_B_before_A':True})
    print(json.dumps({'locked':True,'sha256':c.sha(path),'new_code_files':len(files)-len(old['source_code_sha256'])}))

if __name__=='__main__':main()
