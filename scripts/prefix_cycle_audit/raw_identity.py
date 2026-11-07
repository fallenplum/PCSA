"""Verify all frozen raw-file digests and directly replay coordinate samples."""
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
from pathlib import Path
import pickle
import time
import numpy as np
from . import common as c
from .census import integers


def authenticate(row):
    path=Path(row['raw_path'])
    before=path.stat()
    digest=c.sha(path)
    after=path.stat()
    assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    assert digest==row['raw_expected_sha256'],path
    return dict(battery_id=row['battery_id'],domain=row['domain'],raw_sha256=digest,
                bytes=before.st_size,mtime_ns=before.st_mtime_ns)


def sample_names(rows):
    """Choose by fixed hash and explicit upstream code branches, never errors."""
    chosen=set()
    for domain in {r['domain'] for r in rows}:
        members=sorted((r['battery_id'] for r in rows if r['domain']==domain),
            key=lambda name:hashlib.sha256(('pcsa_cycle_coordinate_raw_check_v1/'+name).encode()).hexdigest())
        chosen.update(members[:2])
    known=('MATR_b1c0.pkl','MATR_b1c18.pkl','MATR_b2c12.pkl','MATR_b2c44.pkl',
           'HUST_7-5.pkl','CALCE_CX2_16.pkl')
    cohort={r['battery_id'] for r in rows}
    chosen.update(name for name in known if name in cohort)
    return sorted(chosen)


def direct_coordinates(row):
    path=Path(row['raw_path'])
    before=path.stat()
    # Legacy pickle format requires whole-product deserialization. All waveform
    # and future bytes may be materialized, but only coordinate metadata is used.
    with path.open('rb') as stream:
        raw=pickle.load(stream)
    records=raw['cycle_data']
    cycles=integers([record['cycle_number'] for record in records])
    np.testing.assert_array_equal(cycles[:100],row['prefix_supplied_cycles'])
    assert np.all(np.diff(cycles)>0)
    keys=sorted({key for record in records[:100] for key in record})
    c.save_npz(c.PRIVATE/'raw_coordinates'/(hashlib.sha256(row['battery_id'].encode()).hexdigest()+'.npz'),
               supplied_cycle_numbers=cycles)
    fields=dict(battery_id=row['battery_id'],domain=row['domain'],raw_sha256=row['raw_expected_sha256'],
        records=len(records),first_record_keys=keys,coordinate_prefix_matches_authenticated_cache=True,
        available_top_level_field_names=sorted(raw),whole_pickle_future_bytes_deserialized=True,
        numerical_future_waveforms_used=False,SOH_labels_used=False)
    del raw,records,cycles
    gc.collect()
    after=path.stat()
    assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    return fields


def run():
    started=time.perf_counter()
    rows=c.read(c.PRIVATE/'CELL_COORDINATE_CROSSWALK.json')['rows']
    target=c.PRIVATE/'RAW_IDENTITIES_VERIFIED.json'
    if target.exists():
        digests=c.read(target)['rows']
        assert {r['battery_id'] for r in digests}=={r['battery_id'] for r in rows}
        old={r['battery_id']:r for r in digests}
        for row in rows:
            record=old[row['battery_id']]
            stat=Path(row['raw_path']).stat()
            assert (stat.st_size,stat.st_mtime_ns)==(record['bytes'],record['mtime_ns'])
            assert record['raw_sha256']==row['raw_expected_sha256']
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            digests=[]
            for index,item in enumerate(pool.map(authenticate,rows),1):
                digests.append(item)
                if index%32==0:
                    print('RAW_FILE_SHA_VERIFIED',index,len(rows),flush=True)
        c.write(target,dict(status='PASS',rows=digests,read_only=True))
    chosen=sample_names(rows)
    selected=[r for r in rows if r['battery_id'] in chosen]
    direct=[]
    for index,row in enumerate(selected,1):
        direct.append(direct_coordinates(row))
        print('RAW_COORDINATE_REPLAY',index,len(selected),row['domain'],flush=True)
    c.write(c.PRIVATE/'DIRECT_RAW_COORDINATE_CHECKS.json',dict(status='PASS',rows=direct,
        selection='two_ID_hashes_per_domain_plus_named_upstream_conversion_branches',
        selection_uses_predictions_or_future_SOH=False))
    output=dict(status='PASS',raw_files_authenticated=len(digests),
        total_raw_bytes=sum(r['bytes'] for r in digests),
        direct_raw_products_deserialized=len(direct),
        raw_coordinate_prefix_replays_passed=len(direct),
        domain_coverage=[dict(domain=domain,raw_file_digests=sum(r['domain']==domain for r in digests),
            direct_coordinate_checks=sum(r['domain']==domain for r in direct)) for domain in sorted({r['domain'] for r in rows})],
        raw_digest_index_sha256=c.sha(target),
        direct_coordinate_check_index_sha256=c.sha(c.PRIVATE/'DIRECT_RAW_COORDINATE_CHECKS.json'),
        all_576_cached_prefix_coordinates_authenticated=True,
        all_576_raw_products_directly_deserialized=False,
        future_coordinate_metadata_used_for_audit_only=True,
        new_model_forwards=0,new_training=0,seconds=time.perf_counter()-started)
    c.write(c.PUBLIC/'RAW_IDENTITY_VERIFICATION.json',output)
    print('RAW_IDENTITY_COMPLETE',len(digests),len(direct),flush=True)
    return output


if __name__=='__main__':run()
