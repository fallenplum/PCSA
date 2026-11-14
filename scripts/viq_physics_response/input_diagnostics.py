"""Read-only shape support and source-only response redundancy summaries."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--response-bank', required=True)
    parser.add_argument('--source-train-ids', required=True)
    parser.add_argument('--results-dir', required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    with np.load(args.response_bank, allow_pickle=False) as bank:
        ids, domains = bank['ids'].astype(str), bank['domains'].astype(str)
        values, valid = bank['features'], bank['feature_mask']
        shape, shape_mask = bank['shape_viq'], bank['shape_mask']
    source_ids = np.load(args.source_train_ids, allow_pickle=False).astype(str)
    lookup = {value: index for index, value in enumerate(ids)}
    source = np.asarray([lookup[value] for value in source_ids])
    assert len(source)==len(set(source_ids))==352
    output = Path(args.results_dir)
    rows = []
    for domain in sorted(set(domains)):
        for phase in range(2):
            mask = shape_mask[domains==domain, :, phase]
            observed = mask.any(axis=-1)
            curve = shape[domains==domain, :, phase]
            row = dict(domain=str(domain), phase=phase, cells=int((domains==domain).sum()),
                       phase_records=int(observed.size), available_phase_records=int(observed.sum()),
                       cells_any_available=int(observed.any(axis=1).sum()),
                       cells_all100_available=int(observed.all(axis=1).sum()))
            for channel, name in enumerate(('Vtilde','Itilde','xi')):
                data = curve[...,channel][mask]
                row[name+'_minimum'] = float(data.min()) if len(data) else None
                row[name+'_maximum'] = float(data.max()) if len(data) else None
            rows.append(row)
    write_csv(output/'RESPONSE_SHAPE_SUPPORT.csv', rows)
    correlated = []
    components = ['delta_Q_Ah','E_Q_Wh','V025_V','V050_V','V075_V','slope_IQR_V','signed_area_V']
    for phase in range(2):
        columns = [*range(6*phase,6*(phase+1)),12+phase]
        source_values, source_valid = values[source][:,:,columns], valid[source][:,:,columns]
        for first in range(7):
            for second in range(first+1,7):
                paired = source_valid[...,first]&source_valid[...,second]
                a, b = source_values[...,first][paired].astype(np.float64), source_values[...,second][paired].astype(np.float64)
                centered_a, centered_b = a-a.mean(), b-b.mean()
                norm = np.linalg.norm(centered_a)*np.linalg.norm(centered_b)
                coefficient = float(np.dot(centered_a,centered_b)/norm) if len(a)>1 and norm>0 else None
                correlated.append(dict(source_context='outer_HUST__inner_ISU_ILCC',phase=phase,
                    feature_a=components[first],feature_b=components[second],paired_records=len(a),
                    paired_cells=int(paired.any(axis=1).sum()),Pearson=coefficient,
                    status='DEFINED' if coefficient is not None else 'INSUFFICIENT_VARIATION',
                    inferential_p_value=None,feature_selected_or_removed=False))
    write_csv(output/'CORE_SIGNATURE_SOURCE_REDUNDANCY.csv',correlated)
    receipt = dict(status='COMPLETED_READONLY_INPUT_SUPPLEMENT',source_train_cells=352,
        shape_domain_phase_rows=len(rows),source_only_pairwise_correlations=len(correlated),
        source_ID_order_sha256=hashlib.sha256('\n'.join(source_ids).encode()).hexdigest(),
        response_bank_sha256=hashlib.sha256(Path(args.response_bank).read_bytes()).hexdigest(),
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        explicit_label_reads=0,prediction_reads=0,new_model_forwards=0,optimizer_updates=0,
        wall_seconds=time.perf_counter()-started,
        limitations=['Records within a battery are dependent; pooled correlations are descriptive.',
                     'Source-domain differences can contribute to pooled correlations.',
                     'No target SOH is read and no feature is removed or selected using these summaries.',
                     'Endpoint-normalized voltage can leave [0,1] under the inherited near-monotonic qualification.'])
    (output/'INPUT_DIAGNOSTIC_SUPPLEMENT.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(dict(status=receipt['status'],shape_rows=len(rows),correlations=len(correlated)),indent=2))


if __name__=='__main__':
    main()
