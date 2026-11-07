"""Bounded original-MAT cycle-counter recovery and prefix waveform matching."""
import hashlib
from pathlib import Path
import pickle
import gc
import h5py
import numpy as np
from . import common as c
from scripts.raw_signal_strong_baseline.metadata_recovery import HTTPRangeReader, SOURCES


POLICY_CACHE=c.BATTERYLIFE/'dataset/MATR_policy_metadata_20261029'
ALL_SOURCES=(*SOURCES,(4,'2019-01-24_batchdata.mat',
    'https://data.matr.io/1/api/v1/file/5dcef152110002c7215b2c90/download'))


class OriginalMetadataReader(HTTPRangeReader):
    def __init__(self,batch,url):
        old=POLICY_CACHE/f'batch{batch}_original_policies.json'
        self.previous=c.read(old)['range_source'] if old.exists() else None
        self.old_folder=POLICY_CACHE/f'batch{batch}_metadata_ranges'
        self.old_blocks={int(r['start'])//65536:r for r in self.previous['ranges']} if self.previous else {}
        super().__init__(url,c.PRIVATE/'original_MATR'/f'batch{batch}',max_bytes=16*1024*1024,timeout=25)
        if self.previous:
            assert self.size==self.previous['full_file_bytes'] and self.etag==self.previous['source_etag']

    def _get_block(self,index):
        if index in self.memory:
            return self.memory[index]
        if index and index in self.old_blocks:
            row=self.old_blocks[index]
            path=self.old_folder/row['file']
            value=path.read_bytes()
            assert hashlib.sha256(value).hexdigest()==row['sha256']
            new=self.cache_dir/path.name
            if new.exists():
                assert new.read_bytes()==value
            else:
                new.write_bytes(value)
            self.memory[index]=value
            self.records.append(dict(row,reused_authenticated_old_range=True))
            return value
        return super()._get_block(index)


def prefix_vector(dataset,maximum=128):
    if dataset.ndim==1:
        value=dataset[:maximum]
    elif dataset.shape[0]==1:
        value=dataset[0,:maximum]
    else:
        assert dataset.shape[1]==1
        value=dataset[:maximum,0]
    return np.asarray(value,np.float64).ravel(),int(np.prod(dataset.shape))


def expected_index(name,number):
    shifted=((name=='MATR_b1c0.pkl' and number>=11) or
             (name=='MATR_b1c18.pkl' and number>=39) or
             (name=='MATR_b2c12.pkl' and number>=252) or
             (name=='MATR_b2c44.pkl' and number>=247))
    return number+int(shifted)


def recover_batch(batch,filename,url,cohort):
    members=[r for r in cohort if r['domain']=='MATR' and r['battery_id'].startswith(f'MATR_b{batch}c')]
    if not members:
        return None
    chosen=sorted(members,key=lambda r:hashlib.sha256(
        ('pcsa_original_matr_waveform_alignment_v1/'+r['battery_id']).encode()).hexdigest())[:1]
    chosen_ids={r['battery_id'] for r in chosen}
    chosen_ids.update(r['battery_id'] for r in members if r['battery_id'] in ('MATR_b1c0.pkl','MATR_b1c18.pkl'))
    reader=OriginalMetadataReader(batch,url)
    rows=[]
    checks=[]
    try:
        with h5py.File(reader,'r') as source:
            group=source['batch']
            for row in members:
                name=row['battery_id']
                index=int(name.split('c')[-1].split('.')[0])
                summary=source[group['summary'][index,0]]
                values=np.asarray(summary['cycle'][0,:103],np.float64).ravel()
                assert len(values)>=102 and np.isfinite(values).all()
                assert np.all(values==values.astype(np.int64))
                supplied=np.asarray(row['prefix_supplied_cycles'])
                positions=np.asarray([expected_index(name,int(k)) for k in supplied],np.int64)
                counters=values[positions].astype(np.int64)
                rows.append(dict(battery_id=name,original_batch=batch,
                    original_summary_cycle_first103=values.astype(np.int64).tolist(),
                    converter_expected_waveform_indices=positions.tolist(),
                    inferred_original_cycle_counters=counters.tolist(),
                    provided_field_to_original_counter_identity=bool(np.array_equal(supplied,counters)),
                    assumption='inspected_BatteryLife_converter_rule;sample_waveforms_validate_lineage;not_all_cells_rebuilt'))
                if name not in chosen_ids:
                    continue
                with Path(row['raw_path']).open('rb') as stream:
                    product=pickle.load(stream)
                cycles=source[group['cycles'][index,0]]
                for ordinal in (0,99):
                    record=product['cycle_data'][ordinal]
                    number=int(record['cycle_number'])
                    matches=[]
                    for original_index in sorted({number-1,number,number+1}):
                        equal=True
                        for key,field in (('V','voltage_in_V'),('I','current_in_A')):
                            original,total=prefix_vector(source[cycles[key][original_index,0]])
                            actual=np.asarray(record[field],np.float64)
                            equal=equal and len(actual)==total and np.array_equal(actual[:len(original)],original)
                        if equal:
                            matches.append(original_index)
                    checks.append(dict(battery_id=name,provided_ordinal=ordinal+1,
                        supplied_cycle_number=number,original_waveform_index_matches=matches,
                        expected_original_waveform_index=expected_index(name,number),
                        expected_converter_rule_matches=matches==[expected_index(name,number)],
                        matched_original_summary_counter=[int(values[j]) for j in matches],
                        compared_channels=['V','I'],first_points_per_channel=128,
                        whole_record_length_checked=True))
                del product
                gc.collect()
        receipt=reader.receipt()
    finally:
        reader.close()
    result=dict(status='COMPLETE',batch=batch,source_original_filename=filename,rows=rows,
        prefix_waveform_checks=checks,range_receipt=receipt,
        source_summary_health_or_cycle_life_decoded=False,
        declared_coordinate_fields_decoded=['summary/cycle'],
        waveform_access_for_lineage_only=True,
        unrequested_raw_fields_in_HTTP_blocks_not_numerically_decoded=True)
    c.write(c.PRIVATE/'original_MATR'/f'batch{batch}_coordinate_audit.json',result)
    print('ORIGINAL_MATR_BATCH',batch,'COUNTERS',len(rows),'WAVEFORM_CHECKS',len(checks),
          'MATCHED',sum(v['expected_converter_rule_matches'] for v in checks),
          'NEW_BYTES',receipt['downloaded_range_bytes'],flush=True)
    return result


def run():
    cohort=c.read(c.PRIVATE/'CELL_COORDINATE_CROSSWALK.json')['rows']
    results=[]
    failures=[]
    for batch,filename,url in ALL_SOURCES:
        try:
            result=recover_batch(batch,filename,url,cohort)
            if result:
                results.append(result)
        except Exception as error:
            failures.append(dict(batch=batch,exception_type=type(error).__name__,reason=str(error)))
            c.write(c.PRIVATE/'original_MATR'/f'batch{batch}_failure.json',failures[-1])
            print('ORIGINAL_MATR_UNRESOLVED',batch,type(error).__name__,str(error),flush=True)
    rows=[r for batch in results for r in batch['rows']]
    checks=[r for batch in results for r in batch['prefix_waveform_checks']]
    counters=[r['inferred_original_cycle_counters'][-1] for r in rows]
    public=dict(status='COMPLETE' if not failures else 'PARTIAL',
        original_summary_coordinate_vectors_recovered=len(rows),
        cohort_MATR_cells=sum(r['domain']=='MATR' for r in cohort),
        inferred_nonidentity_prefixes=sum(not r['provided_field_to_original_counter_identity'] for r in rows),
        representative_waveform_comparisons=len(checks),
        representative_converter_matches=sum(r['expected_converter_rule_matches'] for r in checks),
        first100_last_original_counter_minimum=min(counters) if counters else None,
        first100_last_original_counter_maximum=max(counters) if counters else None,
        new_downloaded_bytes=sum(r['range_receipt']['downloaded_range_bytes'] for r in results),
        failures=failures,all_103_waveform_prefixes_individually_verified=False,
        physical_cycle_origin_certified=False,neural_training_or_scoring=0,
        batch_receipt_sha256={str(r['batch']):c.sha(c.PRIVATE/'original_MATR'/f"batch{r['batch']}_coordinate_audit.json") for r in results})
    c.write(c.PUBLIC/'ORIGINAL_MATR_COORDINATE_AUDIT.json',public)
    return public


if __name__=='__main__':run()
