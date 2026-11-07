"""Authenticate the complete frozen cohort and census existing coordinate maps."""
from pathlib import Path
import numpy as np
from . import common as c


def integers(values):
    result=[]
    for value in values:
        assert not isinstance(value,(bool,np.bool_))
        number=float(value)
        assert np.isfinite(number) and number.is_integer() and number>0
        result.append(int(number))
    return np.asarray(result,dtype=np.int64)


def compare_prefix(cycles, point_mask, cutoff):
    """No physical-cycle semantics are inferred from a supplied integer field."""
    cycles=integers(cycles)
    assert np.all(np.diff(cycles)>0)
    assert cutoff<=len(cycles)
    current=cycles[:cutoff]
    beyond=current>cutoff
    used=point_mask[:cutoff].reshape(cutoff,-1).any(-1)
    allowed=cycles[cycles<=cutoff]
    missing=np.setdiff1d(np.arange(1,cutoff+1),allowed)
    mapping=np.full(cutoff,-1,np.int64)
    mapping[allowed-1]=np.flatnonzero(cycles<=cutoff)
    return dict(cutoff=cutoff,
        current_last_supplied_cycle=int(current[-1]),
        current_first_supplied_cycle=int(current[0]),
        supplied_coordinate_identity=bool(np.array_equal(current,np.arange(1,cutoff+1))),
        beyond_cutoff_records=int(beyond.sum()),
        beyond_cutoff_network_visible_records=int((beyond & used).sum()),
        beyond_cutoff_network_visible_points=int(point_mask[:cutoff][beyond].sum()),
        supplied_cycles_within_cutoff=len(allowed),
        missing_supplied_cycle_slots=missing.tolist(),
        candidate_slot_to_original_record=mapping.tolist())


def summarize(rows):
    public=[]
    for domain in sorted({r['domain'] for r in rows}):
        members=[r for r in rows if r['domain']==domain]
        for cutoff in c.CUTOFFS:
            values=[r['cutoffs'][str(cutoff)] for r in members]
            last=np.asarray([v['current_last_supplied_cycle'] for v in values])
            public.append(dict(domain=domain,cutoff=cutoff,batteries=len(members),
                identity_coordinate_batteries=sum(v['supplied_coordinate_identity'] for v in values),
                changed_coordinate_batteries=sum(not v['supplied_coordinate_identity'] for v in values),
                batteries_with_visible_records_beyond_cutoff=sum(v['beyond_cutoff_network_visible_records']>0 for v in values),
                records_beyond_supplied_cutoff=sum(v['beyond_cutoff_records'] for v in values),
                visible_records_beyond_supplied_cutoff=sum(v['beyond_cutoff_network_visible_records'] for v in values),
                visible_points_beyond_supplied_cutoff=sum(v['beyond_cutoff_network_visible_points'] for v in values),
                missing_supplied_slots=sum(len(v['missing_supplied_cycle_slots']) for v in values),
                last_supplied_cycle_minimum=int(last.min()),
                last_supplied_cycle_median=float(np.median(last)),
                last_supplied_cycle_maximum=int(last.max())))
    return public


def run():
    path=c.SIGNAL/'.cache/signal_only_4lodo_epo_v1/DATA_MANIFEST.json'
    manifest=c.read(path)
    provenance_path=c.C_ROOT/'dataset/hcld_causal_v1/PROVENANCE_MANIFEST.json'
    original=c.read(provenance_path)
    assert c.sha(provenance_path)==manifest['frozen_inputs']['C_prefix_provenance']['sha256']
    entries={row['battery_id']:row for row in original['entries']}
    assert set(entries)==set(manifest['cells']) and len(entries)==576
    physical=c.read(c.SOURCE/'.cache/self_reference_selection_factorial_v1/PHYSICAL_BINDINGS.json')['cells']
    rows=[]
    for name,cell in sorted(manifest['cells'].items()):
        entry=entries[name]
        receipt_path=Path(cell['receipt_absolute_path'])
        prefix_path=Path(cell['prefix_absolute_path'])
        trace_path=c.C_ROOT/entry['source_target_trace_path']
        for p,digest in ((receipt_path,cell['receipt_sha256']),
                         (prefix_path,cell['prefix_sha256']),
                         (trace_path,entry['source_target_trace_sha256'])):
            assert c.sha(p)==digest,p
        receipt=c.read(receipt_path)
        with np.load(trace_path,allow_pickle=False) as archive:
            keep=archive['supplied_record'].copy()
            supplied=archive['supplied_cycle_number'][keep].copy()
        cycles=integers(supplied)
        assert len(cycles)>=100 and np.all(np.diff(cycles)>0)
        np.testing.assert_array_equal(cycles[:100],integers(receipt['supplied_record_coordinates']['supplied_cycle_number']))
        with np.load(prefix_path,allow_pickle=False) as archive:
            mask=archive['point_valid'].copy()
        # Establish that the investigated mapping belongs to actual SR inputs.
        current_path=c.SOURCE/physical[name]['path']
        assert c.sha(current_path)==physical[name]['sha256']
        assert physical[name]['original_prefix_sha256']==cell['prefix_sha256']
        with np.load(current_path,allow_pickle=False) as archive:
            np.testing.assert_array_equal(mask,archive['point_mask'])
        raw_path=Path(entry['raw_path'])
        row=dict(battery_id=name,domain=cell['domain'],raw_path=str(raw_path),
            raw_expected_sha256=entry['raw_sha256'],raw_file_bytes=raw_path.stat().st_size,
            cached_coordinate_trace_sha256=entry['source_target_trace_sha256'],
            original_receipt_sha256=cell['receipt_sha256'],
            current_physical_prefix_sha256=physical[name]['sha256'],
            trace_records=len(cycles),trace_truncated_at_5000_records=len(cycles)==5000,
            prefix_supplied_cycles=cycles[:100].tolist(),
            cutoffs={str(k):compare_prefix(cycles,mask,k) for k in c.CUTOFFS})
        rows.append(row)
    private=c.PRIVATE/'CELL_COORDINATE_CROSSWALK.json'
    c.write(private,dict(rows=rows,raw_waveform_deserializations=0,
        future_coordinate_metadata_read=True,future_SOH_arrays_decoded=False))
    source_rows=[]
    index={r['battery_id']:r for r in rows}
    for fold in c.FOLDS:
        binding=manifest['folds'][fold]['roles']
        role_path=c.SIGNAL/'.cache/signal_only_4lodo_epo_v1'/binding['path']
        assert c.sha(role_path)==binding['sha256']
        roles=c.read(role_path)
        if 'roles' in roles:
            roles=roles['roles']
        for role in ('train','val','test'):
            names=roles[role]
            selected=[index[name] for name in names]
            for cutoff in c.CUTOFFS:
                values=[r['cutoffs'][str(cutoff)] for r in selected]
                source_rows.append(dict(fold=fold,role=role,cutoff=cutoff,appearances=len(names),
                    changed_coordinate_batteries=sum(not v['supplied_coordinate_identity'] for v in values),
                    visible_records_beyond_cutoff=sum(v['beyond_cutoff_network_visible_records'] for v in values)))
    result=dict(status='SUPPLIED_COORDINATE_CENSUS_COMPLETE',unique_batteries=576,
        physical_cycle_certified_by_integer_match=False,
        original_manifest_sha256=c.sha(path),original_provenance_sha256=c.sha(provenance_path),
        private_crosswalk_sha256=c.sha(private),
        raw_files_total_bytes=sum(r['raw_file_bytes'] for r in rows),
        domain_cutoff_rows=summarize(rows),lodo_role_rows=source_rows,
        new_neural_training=0,new_model_forwards=0,new_input_datasets=0,new_scaler_fits=0,
        old_outputs_modified=False,source_contexts_overlap=True)
    c.write(c.PUBLIC/'SUPPLIED_COORDINATE_CENSUS.json',result)
    print('COORDINATE_CENSUS',json_summary(result),flush=True)
    return result


def json_summary(value):
    return dict(unique_batteries=value['unique_batteries'],
        raw_GiB=value['raw_files_total_bytes']/2**30,
        rows=[r for r in value['domain_cutoff_rows'] if r['cutoff']==100])


if __name__=='__main__':run()
