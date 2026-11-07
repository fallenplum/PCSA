"""Directly authenticate the current 100th record for every MATR battery."""
import gc
import hashlib
from pathlib import Path
import pickle
import h5py
import numpy as np
from . import common as c
from .matr_coordinates import ALL_SOURCES,OriginalMetadataReader,prefix_vector,expected_index


class CachedRepairReader(OriginalMetadataReader):
    """Reuse authenticated-reader residue after a bounded metadata interruption."""
    def __init__(self,batch,url):
        folder=c.PRIVATE/'original_MATR'/f'batch{batch}'
        self.repair_cache={int(p.stem.split('_')[-1],16):dict(
            start=int(p.stem.split('_')[-1],16)*65536,
            end=int(p.stem.split('_')[-1],16)*65536+p.stat().st_size-1,
            bytes=p.stat().st_size,file=p.name,sha256=c.sha(p)) for p in folder.glob('block_*.bin')}
        c.write(folder/'REPAIR_INPUT_CACHE_MANIFEST.json',dict(
            status='FROZEN_BEFORE_REPAIR',blocks=list(self.repair_cache.values()),
            origin='same_ETag_enforcing_reader;includes_residue_before_byte_budget_exception'))
        super().__init__(batch,url)
        # A repair may fetch at most four additional MiB. The initial pass was
        # bounded by sixteen MiB including coordinate recovery for this batch.
        self.max_bytes=4*1024*1024

    def _get_block(self,index):
        if index in self.memory:
            return self.memory[index]
        if index and index in self.repair_cache:
            row=self.repair_cache[index]
            value=(self.cache_dir/row['file']).read_bytes()
            assert hashlib.sha256(value).hexdigest()==row['sha256']
            self.memory[index]=value
            self.records.append(dict(row,reused_interrupted_authenticated_reader_cache=True))
            return value
        return super()._get_block(index)


def verify_batch(batch,url,members,repair=False):
    previous=c.read(c.PRIVATE/'original_MATR'/f'batch{batch}_coordinate_audit.json')
    original_receipt=previous['range_receipt']
    reader=CachedRepairReader(batch,url) if repair else OriginalMetadataReader(batch,url)
    assert reader.size==original_receipt['full_file_bytes'] and reader.etag==original_receipt['source_etag']
    if not repair:
        reader.old_folder=reader.cache_dir
        reader.old_blocks={int(r['start'])//65536:r for r in original_receipt['ranges']}
        reader.max_bytes=16*1024*1024-original_receipt['downloaded_range_bytes']
    mappings={r['battery_id']:r for r in previous['rows']}
    rows=[]
    complete=False
    try:
        with h5py.File(reader,'r') as source:
            group=source['batch']
            for row in members:
                name=row['battery_id']
                with Path(row['raw_path']).open('rb') as stream:
                    product=pickle.load(stream)
                current=product['cycle_data'][99]
                number=int(current['cycle_number'])
                index=int(name.split('c')[-1].split('.')[0])
                cycles=source[group['cycles'][index,0]]
                coordinate=mappings[name]['original_summary_cycle_first103']
                matches=[]
                for candidate in (number-1,number,number+1):
                    equal=True
                    for key,field in (('V','voltage_in_V'),('I','current_in_A')):
                        original,length=prefix_vector(source[cycles[key][candidate,0]])
                        converted=np.asarray(current[field],np.float64)
                        equal=equal and len(converted)==length and np.array_equal(converted[:len(original)],original)
                    if equal:
                        matches.append(candidate)
                unique=matches==[expected_index(name,number)]
                rows.append(dict(battery_id=name,original_batch=batch,supplied_cycle_number=number,
                    original_waveform_index_matches=matches,
                    unique_expected_match=unique,
                    original_experiment_counters=[int(coordinate[j]) for j in matches]))
                c.write(c.PRIVATE/'original_MATR'/f'batch{batch}_cutoff_progress.json',dict(
                    rows=rows,source_etag=reader.etag,additional_range_bytes=reader.downloaded_bytes))
                del product,current
                gc.collect()
                if len(rows)%8==0:
                    print('MATR_ACTUAL_CUTOFF_MATCH',batch,len(rows),len(members),flush=True)
        complete=True
        receipt=reader.receipt()
    finally:
        c.write(c.PRIVATE/'original_MATR'/f'batch{batch}_last_cutoff_attempt.json',dict(
            status='COMPLETE' if complete else 'PARTIAL',rows=rows,
            range_receipt=reader.receipt(),repair_used=repair))
        reader.close()
    c.write(c.PRIVATE/'original_MATR'/f'batch{batch}_all_cutoffs.json',dict(
        status='COMPLETE',rows=rows,range_receipt=receipt,
        repair_used=repair,
        cumulative_new_bytes_bound=20*1024*1024 if repair else 16*1024*1024))
    return rows,receipt


def run():
    cohort=c.read(c.PRIVATE/'CELL_COORDINATE_CROSSWALK.json')['rows']
    rows=[]
    receipts=[]
    failures=[]
    prior_path=c.PUBLIC/'MATR_ACTUAL_CUTOFF_VERIFICATION.json'
    previous=c.read(prior_path) if prior_path.exists() else None
    if previous:
        c.write(c.PUBLIC/'MATR_CUTOFF_INITIAL_ATTEMPT.json',previous)
    for batch,filename,url in ALL_SOURCES:
        members=[r for r in cohort if r['domain']=='MATR' and r['battery_id'].startswith(f'MATR_b{batch}c')]
        try:
            complete_path=c.PRIVATE/'original_MATR'/f'batch{batch}_all_cutoffs.json'
            if complete_path.exists():
                complete=c.read(complete_path)
                assert complete['status']=='COMPLETE'
                results,receipt=complete['rows'],complete['range_receipt']
            else:
                results,receipt=verify_batch(batch,url,members,repair=previous is not None)
            rows.extend(results);receipts.append(receipt)
        except Exception as error:
            failures.append(dict(batch=batch,exception_type=type(error).__name__,reason=str(error)))
            c.write(c.PRIVATE/'original_MATR'/f'batch{batch}_cutoff_failure.json',failures[-1])
            print('MATR_CUTOFF_UNRESOLVED',batch,type(error).__name__,str(error),flush=True)
    output=dict(status='PASS' if len(rows)==103 and all(r['unique_expected_match'] for r in rows) else 'PARTIAL',
        battery_cutoffs_compared=len(rows),unique_expected_cutoff_matches=sum(r['unique_expected_match'] for r in rows),
        matched_original_counter101=sum(r['original_experiment_counters']==[101] for r in rows),
        matched_original_counter102=sum(r['original_experiment_counters']==[102] for r in rows),
        decoded_waveform_channels=['V','I'],points_per_channel=128,whole_waveform_length_checked=True,
        comparison_candidates_relative_to_supplied_number=[-1,0,1],
        first99_records_individually_replayed=False,
        first_aging_cycle_origin_independent_of_formation_certified=False,
        failures=failures,extra_HTTP_bytes=sum(r['downloaded_range_bytes'] for r in receipts),
        transfer_byte_sum_covers_successful_receipts_only=True,
        cumulative_network_bytes_not_reported_as_exact=True,
        per_original_batch_new_byte_budget_including_first_pass=(20 if previous else 16)*1024*1024,
        bounded_read_repair_used=previous is not None,
        new_model_training_or_inference=0,
        private_receipt_sha256={str(batch):c.sha(c.PRIVATE/'original_MATR'/f'batch{batch}_all_cutoffs.json')
            for batch,_,_ in ALL_SOURCES if (c.PRIVATE/'original_MATR'/f'batch{batch}_all_cutoffs.json').exists()})
    c.write(c.PUBLIC/'MATR_ACTUAL_CUTOFF_VERIFICATION.json',output)
    print('ALL_MATR_CUTOFF_VERIFICATION',output,flush=True)
    return output


if __name__=='__main__':run()
