"""Prospective confirmation of an explicitly exploratory screening winner."""
import csv,time
import n44_common as c

LOCK=c.ROOT/'configs/N44_C3_CONFIRMATION_LOCK.json'

def main():
    assert not LOCK.exists()
    parent=c.json.loads(c.LOCK.read_text())
    decision=c.json.loads((c.OUT/'SCREEN_DECISION.json').read_text())
    assert decision['promote'] is False
    sources=dict(parent['source_code_sha256'])
    sources.update({p:c.sha(c.ROOT/p) for p in ['scripts/prepare_n44_c3.py','scripts/run_n44_c3.py']})
    with (c.OUT/'SCREEN_MATRIX.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    reuse=list(parent['reuse'])
    for r in rows:
        if r['cell'] in ('C2','C3','C4'):
            reuse.append({'task':r['task'],'cell':r['cell'],'seed':int(r['seed']),
                          'manifest':r['manifest'],'sha256':c.sha(c.ROOT/r['manifest'])})
    lock=dict(parent,experiment='N44 C3 prospective confirmation after exploratory selection',
        created_unix=time.time(),source_code_sha256=sources,reuse=reuse,
        cells={x:c.LABELS[x] for x in ('C0','C1','C2','C3','C4')},
        parent_screen_lock_sha256=c.sha(c.LOCK),parent_screen_decision_sha256=c.sha(c.OUT/'SCREEN_DECISION.json'),
        candidate_selection='post hoc among seven screened cells; never claimed as original-primary success',
        confirmation_protocol_sha256=c.sha(c.ROOT/'report/n44/C3_CONFIRMATION_PROTOCOL.md'),
        gate={'candidate':'C3','comparators':['C0','C1','C2','C4'],
              'primary_seeds':[42,3407],'full_seeds':[42,2024,3407],
              'minimum_mean_gain_pp':.03,'minimum_positive_domains':4,'maximum_domain_harm_pp':.2,
              'minimum_positive_primary_seed_macros':2,'minimum_positive_full_seed_macros':2,
              'all_comparisons_and_both_scopes_required':True,
              'failure':'stop C3, retain negative confirmation; do not adjust lambda or protocol'})
    c.jwrite(LOCK,lock);print(c.json.dumps({'lock_sha256':c.sha(LOCK),'reuse':len(reuse),'new_fits':42,'entries':90}))

if __name__=='__main__':main()
