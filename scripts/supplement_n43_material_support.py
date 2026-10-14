"""Metadata-only chemical-family support; preserve locked raw-string probes."""
from n43_common import *
from collections import Counter


def family(text):
    s=str(text).upper().replace(' ','')
    if 'NCM+NCA' in s or 'NMC+NCA' in s:return 'NMC+NCA blend'
    if s in ['LFP','LIFEPO4']:return 'LFP'
    if s=='LICOO2':return 'LCO'
    if 'NCA' in s or ('NI' in s and 'CO' in s and 'AL' in s):return 'NCA'
    if 'NMC' in s or 'NCM' in s or ('NI' in s and 'MN' in s and 'CO' in s):return 'NMC'
    return 'UNKNOWN'


def main():
    lock=json.loads(LOCK.read_text());raw=json.loads((OUT/'ARCHIVED_METADATA.json').read_text())
    mapping={r['battery_id']:family(r['cathode_material']) for r in raw}
    aliases=[]
    for label in sorted({str(r['cathode_material']) for r in raw}):
        rows=[r for r in raw if str(r['cathode_material'])==label]
        aliases.append({'archived_cathode':label,'canonical_family':family(label),'batteries':len(rows),
            'datasets':','.join(sorted({r['domain'] for r in rows})),
            'resolution':'family only; exact stoichiometry is preserved in archived string'})
    support=[]
    for task in lock['tasks']:
        tid=taskname(task);contract=lock['source_contracts'][tid]
        counts=Counter(mapping[b] for b in contract['ids']['train'])
        target=Counter(mapping[b] for b in contract['ids']['inner'])
        support.append({'task':tid,'source_family_counts':json.dumps(counts,sort_keys=True),
            'inner_family_counts':json.dumps(target,sort_keys=True),
            'inner_batteries':sum(target.values()),'inner_family_supported_min5':sum(n for k,n in target.items() if counts[k]>=5),
            'exact_composition_support':'not established for generic NMC/NCA labels'})
    cwrite(OUT/'CATHODE_FAMILY_ALIASES.csv',aliases);cwrite(OUT/'CATHODE_FAMILY_SUPPORT.csv',support)
    jwrite(OUT/'MATERIAL_SUPPORT_NOTE.json',{'purpose':'correct raw-string aliases in coverage interpretation',
        'literal_LiFePO4_and_LFP_same_family':True,'metadata_only':True,'forecast_inputs_changed':False,
        'old_results_overwritten':False,'dataset_name_used_for_material_mapping':False,
        'cathode_families':dict(Counter(mapping.values())),
        'limitation':'Family support is weaker than matched stoichiometry, format and protocol support',
        'reference':'https://www.nature.com/articles/s41467-020-15355-0',
        'source_metadata_sha256':sha(OUT/'ARCHIVED_METADATA.json'),'script_sha256':sha(Path(__file__))})
    print(json.dumps(support))


if __name__=='__main__':main()
