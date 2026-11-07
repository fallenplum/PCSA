"""Independent coordinate arithmetic and preservation checks, without models."""
from pathlib import Path
import numpy as np
from . import common as c


def run():
    rows=c.read(c.PRIVATE/'CELL_COORDINATE_CROSSWALK.json')['rows']
    labels=c.read(c.PRIVATE/'LABEL_COORDINATE_CROSSWALK.json')['rows']
    assert len(rows)==len(labels)==576
    assert {r['battery_id'] for r in rows}=={r['battery_id'] for r in labels}
    raw=c.read(c.PRIVATE/'RAW_IDENTITIES_VERIFIED.json')['rows']
    raw_index={r['battery_id']:r for r in raw}
    changed=set()
    excess=0
    for row in rows:
        number=np.asarray(row['prefix_supplied_cycles'],np.int64)
        assert number.shape==(100,) and np.all(np.diff(number)>0)
        authentication=raw_index[row['battery_id']]
        stat=Path(row['raw_path']).stat()
        assert (stat.st_size,stat.st_mtime_ns)==(authentication['bytes'],authentication['mtime_ns'])
        assert row['raw_expected_sha256']==authentication['raw_sha256']
        for k in c.CUTOFFS:
            proof=row['cutoffs'][str(k)]
            mapping=np.asarray(proof['candidate_slot_to_original_record'])
            for cycle in range(1,k+1):
                matches=np.where(number==cycle)[0]
                assert mapping[cycle-1]==(int(matches[0]) if len(matches) else -1)
            outside=int(sum(int(v)>k for v in number[:k]))
            assert outside==proof['beyond_cutoff_records']
            assert proof['beyond_cutoff_network_visible_records']<=outside
            assert len(proof['missing_supplied_cycle_slots'])==k-int((number<=k).sum())
            assert np.all(mapping[mapping>=0]<k)
        if not np.array_equal(number,np.arange(1,101)):
            changed.add(row['battery_id'])
        excess+=int((number>100).sum())
    assert len(changed)==70 and excess==121
    for row in labels:
        assert row['raw_prefix_and_label_prefix_coordinates_equal']
    selected=[]
    fit_root=c.SOURCE/'.cache/self_reference_selection_factorial_v1/fits'
    for path in (c.SOURCE/'results/self_reference_selection_factorial_v1/fits').glob('*.json'):
        receipt=c.read(path)
        checkpoint=fit_root/receipt['unit']['name']/'selected.pt'
        assert c.sha(checkpoint)==receipt['selected_checkpoint_sha256']
        selected.append(receipt['unit']['name'])
    bindings=c.read(c.SOURCE/'.cache/self_reference_selection_factorial_v1/BASE_BINDINGS.json')
    assert len(selected)==72 and len(bindings)==8
    for binding in bindings.values():
        assert c.sha(c.SOURCE/binding['selected_path'])==binding['selected_checkpoint_sha256']
    old=c.read(c.SOURCE/'.cache/self_reference_selection_factorial_v1/FINAL_DELIVERY_COMPLETE.json')
    assert c.sha(c.SOURCE/'report/self_reference_selection_factorial_v1/FINAL_REPORT.md')==old['final_report_sha256']
    cutoff=c.read(c.PUBLIC/'MATR_ACTUAL_CUTOFF_VERIFICATION.json')
    covered=0
    for path in (c.PRIVATE/'original_MATR').glob('batch*_all_cutoffs.json'):
        data=c.read(path)
        assert data['status']=='COMPLETE'
        batch=path.stem.split('_')[0]
        directory=c.PRIVATE/'original_MATR'/batch
        for block in data['range_receipt']['ranges']:
            assert c.sha(directory/block['file'])==block['sha256']
        for row in data['rows']:
            if row['unique_expected_match']:
                assert len(row['original_waveform_index_matches'])==1
                assert row['original_experiment_counters'][0] in (101,102)
        covered+=len(data['rows'])
    assert covered==cutoff['battery_cutoffs_compared']
    result=dict(status='PASS',cohort_coordinate_rows_checked=576,
        cutoff_mapping_assertions=576*sum(c.CUTOFFS),
        supplied_coordinate_changed_cells=len(changed),provided_records_beyond_supplied100=excess,
        source_target_coordinate_pairs_checked=576,
        original_PM16_checkpoints_unchanged=8,original_new_selected_checkpoints_unchanged=72,
        original_80_unit_final_report_unchanged=True,
        original_MATR_actual_cutoffs_checked=covered,
        original_MATR_verification_status=cutoff['status'],
        full_all_domain_physical_aging_mapping_certified=False,
        numerical_SOH_or_model_errors_recomputed=False,new_model_forwards=0,new_training=0)
    c.write(c.PUBLIC/'INDEPENDENT_AUDIT_REVIEW.json',result)
    print('INDEPENDENT_COORDINATE_REVIEW_PASS',covered,flush=True)
    return result


if __name__=='__main__':run()
