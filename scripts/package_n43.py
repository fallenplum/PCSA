"""Hash all N43 deliverables, validate paper protocol code, preserve older stages."""
from n43_common import *


def main():
    lock=json.loads(LOCK.read_text())
    for name,digest in lock['source_code_sha256'].items():assert sha(ROOT/name)==digest
    for name,digest in lock['inherited_source_code_sha256'].items():assert sha(ROOT/name)==digest
    assert json.loads((OUT/'VERIFICATION.json').read_text())['status']=='PASS'
    assert json.loads((OUT/'DONE.json').read_text())['status']=='COMPLETE'
    code=list((ROOT/'scripts').glob('*n43*.py'))
    files=code+[LOCK]+list(OUT.rglob('*.json'))+list(OUT.rglob('*.csv'))+list((ROOT/'report/n43').rglob('*'))
    files=sorted({p for p in files if p.is_file() and p.name!='DELIVERY_MANIFEST.json'})
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in files}
    jwrite(OUT/'DELIVERY_MANIFEST.json',{'status':'COMPLETE','experiment':'N43 information conditions',
        'branch':'codex/n43-early-prefix-information-conditions','parent_commit':lock['parent_commit'],
        'lock_sha256':sha(LOCK),'inherited_N1_N42_code_unchanged':True,
        'formal_primary_fits':512,'unique_condition_fits':624,'condition_split_count':78,
        'source_code_and_artifact_sha256':hashes,'external_inputs':{
            'prefix_operating_features_sha256':lock['features_sha256'],
            'fold_corpora':'existing BatteryLife per-fold corpora hashes in lock'},
        'neural_checkpoints_saved':False,'raw_data_saved':False,
        'figure_QA':'Python PNG inspected; labels, legend and error bars visible',
        'experimental_gate_pass':False,'material_alias_supplement_is_metadata_only':True})
    print(json.dumps({'files':len(hashes),'delivery_sha256':sha(OUT/'DELIVERY_MANIFEST.json')}))


if __name__=='__main__':main()
