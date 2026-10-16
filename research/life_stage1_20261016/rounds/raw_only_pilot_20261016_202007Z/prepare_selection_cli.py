"""Freeze the requested exposed-identity subset; open no raw or outcome arrays."""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse
import collections
import datetime
import hashlib
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--prior-audit',required=True,type=Path)
    ap.add_argument('--n46-root',required=True,type=Path)
    args=ap.parse_args()
    PRIOR=args.prior_audit
    LOCK=args.n46_root/'configs/N46_E02_EXECUTION_LOCK.json'
    freeze=json.loads((OUT/'FREEZE_RECEIPT.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((OUT/'FROZEN_PROTOCOL.json').read_bytes()).hexdigest()==freeze['protocol_sha256']
    private=OUT/'local_private';private.mkdir(exist_ok=True)
    if (private/'SELECTION.json').exists():
        raise RuntimeError('Selection already frozen; no replacement')
    lock=json.loads(LOCK.read_text(encoding='utf-8-sig'))
    contracts=lock['source_contracts']
    exposed=set()
    for c in contracts.values():
        assert set(c['roles'])=={'train','val','inner'}
        for role in ('train','val','inner'):
            exposed.update(c['roles'][role]['ids'])
    assert len(exposed)==576
    # Only two identity/domain members of the registered N46 fold are read.
    # No SOH/target/mask arrays or historical183/170 role files are opened.
    source=contracts['outer_HUST__inner_ISU_ILCC']['corpus_path']
    with np.load(source,allow_pickle=False) as z:
        ids=z['battery_id'].astype(str)
        domains=z['canonical_dataset_id'].astype(str)
    assert len(ids)==len(domains) and len(set(ids))==len(ids)
    by_domain=collections.defaultdict(list)
    for bid,domain in zip(ids,domains):
        if bid in exposed:
            by_domain[str(domain)].append(str(bid))
    assert sum(map(len,by_domain.values()))==576 and len(by_domain)==10
    old_selection=json.loads((PRIOR/'local_private/selection.json').read_text(encoding='utf-8'))
    old_first={r['domain']:r['battery_id'] for r in old_selection['selected']}
    locations=json.loads((PRIOR/'local_private/located_files.json').read_text(encoding='utf-8'))
    roots={str(Path(r['raw'][0]['path']).parent.parent) for r in locations['records']}
    assert len(roots)==1
    root=Path(next(iter(roots))).resolve()
    selected=[]
    for domain,names in sorted(by_domain.items()):
        ordered=sorted(names)
        assert ordered[0]==old_first[domain]
        folder=root/domain
        actual=list(folder.iterdir()) if folder.is_dir() else []
        for rank,bid in enumerate(ordered[:10],1):
            assert bid.endswith('.pkl') and '/' not in bid and '\\' not in bid
            matches=[p for p in actual if p.is_file() and p.name==bid]
            paths=[]
            for p in matches:
                resolved=p.resolve()
                assert resolved.is_relative_to(root)
                st=resolved.stat()
                paths.append({'path':str(resolved),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns})
            selected.append({'domain':domain,'battery_id':bid,'stable_id':domain+'\x1f'+bid,
                             'lexicographic_rank':rank,'raw_candidates':paths})
    assert len(selected)<=100 and len({r['stable_id'] for r in selected})==len(selected)
    obj={'status':'FROZEN','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'private_do_not_publish':True,'raw_root':str(root),'selected':selected,
         'population':576,'replacement_allowed':False,
         'source_identity_members_only':['battery_id','canonical_dataset_id']}
    with (private/'SELECTION.json').open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2);f.write('\n')
    summary={'status':'FROZEN','selected_entities':len(selected),'population':576,
             'selected_by_domain':dict(collections.Counter(r['domain'] for r in selected)),
             'previous_ten_first_identities_included':True,'replacements':0,
             'raw_files_opened':0,'processed_files_opened':0,
             'old183_170_role_files_opened':0,
             'unique_raw_candidates':sum(len(r['raw_candidates'])==1 for r in selected),
             'missing_raw_candidates':sum(len(r['raw_candidates'])==0 for r in selected),
             'ambiguous_raw_candidates':sum(len(r['raw_candidates'])>1 for r in selected)}
    with (OUT/'SELECTION_SUMMARY.json').open('x',encoding='utf-8') as f:
        json.dump(summary,f,indent=2);f.write('\n')
    print(json.dumps(summary))

if __name__=='__main__':
    main()
