"""Select identities without opening raw/SOH values; private manifest only."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--n46-root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    out=args.out.resolve();protocol=json.loads((out/'AUDIT_PROTOCOL.json').read_text(encoding='utf-8'))
    private=out/'local_private';private.mkdir(exist_ok=True)
    target=private/'selection.json'
    if target.exists():raise RuntimeError('Selection already frozen; do not replace identities')
    lock=json.loads((args.n46_root/'configs/N46_E02_EXECUTION_LOCK.json').read_text(encoding='utf-8'))
    contracts=lock['source_contracts'];exposure=defaultdict(set)
    for task,c in contracts.items():
        for role,r in c['roles'].items():
            for bid in r['ids']:exposure[bid].add((task,role))
    assert len(exposure)==576
    first=contracts['outer_HUST__inner_ISU_ILCC']['corpus_path']
    with np.load(first,allow_pickle=False) as z:ids=z['battery_id'].astype(str);domains=z['canonical_dataset_id'].astype(str)
    assert len(set(ids))==len(ids)
    by_domain=defaultdict(list)
    for bid,domain in zip(ids,domains):
        if bid in exposure:by_domain[str(domain)].append(str(bid))
    assert sum(map(len,by_domain.values()))==576 and len(by_domain)==10
    rows=[{'domain':d,'battery_id':sorted(names)[0],'eligible_records':len(names),
           'exposure_roles':[{'task':t,'role':r} for t,r in sorted(exposure[sorted(names)[0]])]} for d,names in sorted(by_domain.items())]
    result={'audit_id':protocol['audit_id'],'selected_utc':datetime.now(timezone.utc).isoformat(),
            'rule':protocol['selection'],'selected':rows,'raw_or_SOH_files_opened_before_selection':0,
            'physical_cell_identity_certified':False,'private_do_not_publish':True}
    with target.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    summary={'status':'SELECTION_FROZEN','records':10,'cohort':576,'IDs_exported_to_public_outputs':False,
             'domain_counts':{d:len(n) for d,n in sorted(by_domain.items())},'selection_used_values_or_scores':False}
    with (out/'SELECTION_DONE.json').open('x',encoding='utf-8') as f:json.dump(summary,f,indent=2);f.write('\n')
    print(json.dumps(summary))

if __name__=='__main__':main()
