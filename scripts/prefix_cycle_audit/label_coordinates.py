"""Inspect label-coordinate joins without decoding SOH or scoring models."""
from pathlib import Path
import numpy as np
from . import common as c


def run():
    manifest=c.read(c.SIGNAL/'.cache/signal_only_4lodo_epo_v1/DATA_MANIFEST.json')
    prefix={r['battery_id']:r for r in c.read(c.PRIVATE/'CELL_COORDINATE_CROSSWALK.json')['rows']}
    query=np.rint(np.linspace(101,5000,128)).astype(np.int64)
    rows=[]
    for name,cell in sorted(manifest['cells'].items()):
        path=Path(cell['support_mapping_absolute_path'])
        assert c.sha(path)==cell['support_mapping_sha256']
        with np.load(path,allow_pickle=False) as archive:
            ordinal=archive['processed_ordinal_index'].copy()
        present=ordinal>=0
        assert len(np.unique(ordinal[present]))==int(present.sum())
        inverse=np.full(5000,-1,np.int64)
        inverse[ordinal[present]]=np.flatnonzero(present)+1
        first=inverse[:100]
        input_cycles=np.asarray(prefix[name]['prefix_supplied_cycles'])
        active=inverse>=0
        row=dict(battery_id=name,domain=cell['domain'],
            raw_prefix_and_label_prefix_coordinates_equal=bool(np.array_equal(input_cycles,first)),
            first100_label_coordinate_identity=bool(np.array_equal(first,np.arange(1,101))),
            label_row100_supplied_cycle=int(inverse[99]),
            label_row101_supplied_cycle=int(inverse[100]),
            mapped_label_rows=int(active.sum()),
            all_mapped_label_rows_identity=bool(np.array_equal(inverse[active],np.flatnonzero(active)+1)),
            fixed_query_coordinate_changes=int(((inverse[query-1]>=0)&(inverse[query-1]!=query)).sum()),
            fixed_query_mapped_positions=int((inverse[query-1]>=0).sum()),
            first100_label_supplied_cycles=first.tolist(),
            fixed_query_supplied_cycles=inverse[query-1].tolist())
        rows.append(row)
    c.write(c.PRIVATE/'LABEL_COORDINATE_CROSSWALK.json',dict(rows=rows,numerical_SOH_decoded=False))
    domain=[]
    for name in sorted({r['domain'] for r in rows}):
        rr=[r for r in rows if r['domain']==name]
        a=np.asarray([r['label_row100_supplied_cycle'] for r in rr])
        domain.append(dict(domain=name,batteries=len(rr),
            raw_input_and_label_prefix_mismatch_cells=sum(not r['raw_prefix_and_label_prefix_coordinates_equal'] for r in rr),
            first100_label_coordinate_changed_cells=sum(not r['first100_label_coordinate_identity'] for r in rr),
            any_label_coordinate_changed_cells=sum(not r['all_mapped_label_rows_identity'] for r in rr),
            changed_fixed_query_coordinate_positions=sum(r['fixed_query_coordinate_changes'] for r in rr),
            mapped_fixed_query_positions=sum(r['fixed_query_mapped_positions'] for r in rr),
            label_row100_supplied_cycle_minimum=int(a.min()),
            label_row100_supplied_cycle_median=float(np.median(a)),
            label_row100_supplied_cycle_maximum=int(a.max())))
    result=dict(status='PASS',domain_rows=domain,
        coordinate_mapping_semantics='legacy_processed_ordinal_to_supplied_product_cycle_number',
        physical_cycle_certified=False,SOH_values_decoded=False,predictions_loaded=False,
        private_coordinate_index_sha256=c.sha(c.PRIVATE/'LABEL_COORDINATE_CROSSWALK.json'))
    c.write(c.PUBLIC/'LABEL_COORDINATE_AUDIT.json',result)
    print('LABEL_COORDINATE_AUDIT',domain,flush=True)
    return result


if __name__=='__main__':run()
