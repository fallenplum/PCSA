"""Incremental response audit on authenticated prefix inputs, without raw PKLs."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
import traceback

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.viq_physics_response import features
from scripts.srsr_physics_v2 import features as old_features


PHYSICAL_SHA = '01068c66a527b339873d67a7d70945f08a345dbd1f8fdb3b9e3dfa7b7840413d'
V2_SHA = '918b7a9c8f44aa835433047bc532d2953bad8314deb15ca1b267ae1884a26fed'
SOURCE_IDS_SHA = '523a345a86499d1804ef1d5c937972ab61faeee8868c52e43e9bfb535cdfac50'
MODEL_KEYS = ('core', 'core_mask', 'signature_area', 'signature_mask', 'shape_viq', 'shape_mask')
RECORDS = (1, 5, 10, 20, 40, 60, 80, 100)
BANK_NAMES = (*features.CORE_NAMES, *features.SIGNATURE_AREA_NAMES,
              *old_features.FEATURE_NAMES[1], *old_features.FEATURE_NAMES[2])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, values):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _compare(first, second, cutoff):
    for key in MODEL_KEYS:
        np.testing.assert_array_equal(first[key][:cutoff], second[key][:cutoff])
    for key in ('signature_full', 'signature_full_mask', 'phase_reason'):
        np.testing.assert_array_equal(first['diagnostics'][key][:cutoff], second['diagnostics'][key][:cutoff])


def _cell(index, physical, mask):
    baseline = features.extract_response_bundle(physical, mask)
    for cutoff in (40, 60, 80):
        changed, changed_mask = physical.copy(), mask.copy()
        changed[cutoff:] = np.nan
        changed_mask[cutoff:] = False
        _compare(baseline, features.extract_response_bundle(changed, changed_mask), cutoff)
    for value in (np.nan, np.finfo(np.float32).max, -np.finfo(np.float32).max):
        changed = physical.copy()
        changed[~mask] = value
        _compare(baseline, features.extract_response_bundle(changed, mask), 100)
    core, core_mask = baseline['core'], baseline['core_mask']
    assert core.dtype == np.float32 and core_mask.dtype == bool
    assert np.isfinite(core).all() and not core[~core_mask].any()
    assert np.array_equal(core_mask[:, :6], np.repeat(baseline['signature_mask'][:, :1], 6, axis=1))
    assert np.array_equal(core_mask[:, 6:], np.repeat(baseline['signature_mask'][:, 1:], 6, axis=1))
    assert np.isin(baseline['shape_mask'].sum(axis=-1), (0, 150)).all()
    assert np.array_equal(baseline['signature_mask'], baseline['shape_mask'].any(axis=-1))
    assert not baseline['shape_viq'][~baseline['shape_mask']].any()
    valid = baseline['signature_mask']
    residuals = baseline['diagnostics']['signature_identity_residuals_FP64'][valid]
    maximum = np.max(np.abs(residuals), axis=0) if len(residuals) else np.zeros(5)
    return index, baseline, dict(suffix_tests=3, masked_tests=3,
        invalid_input_points=int((~mask).sum()), supported_phase_records=int(valid.sum()),
        maximum_signature_identity_residual=maximum.tolist())


class Resources:
    def __init__(self):
        self.stop = threading.Event()
        self.samples = []
        self.cpu = {}

    def sample(self):
        parent = psutil.Process()
        while not self.stop.is_set():
            rss = 0
            for process in [parent, *parent.children(recursive=True)]:
                try:
                    rss += process.memory_info().rss
                    times = process.cpu_times()
                    self.cpu[process.pid] = max(self.cpu.get(process.pid, 0.), times.user + times.system)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            self.samples.append(dict(tree_rss_bytes=rss, system_available_bytes=psutil.virtual_memory().available))
            self.stop.wait(.5)

    def summary(self):
        return dict(samples=len(self.samples), sampled_tree_peak_rss_bytes=max((r['tree_rss_bytes'] for r in self.samples), default=0),
                    sampled_system_minimum_available_bytes=min((r['system_available_bytes'] for r in self.samples), default=0),
                    sum_observed_process_maximum_CPU_seconds=sum(self.cpu.values()),
                    limitation='point samples; process startup CPU and unsampled process tails are not fully captured')


def _numerical_audit(physical, masks, ids, domains, source_ids):
    lookup = {value: index for index, value in enumerate(ids)}
    selected = sorted(source_ids, key=lambda value: hashlib.sha256(value.encode()).hexdigest())[:8]
    details = []
    for name in selected:
        cell = lookup[name]
        for record in RECORDS:
            for phase in range(2):
                result = features.compare_response_numerics(physical[cell, record-1, phase], masks[cell, record-1, phase])
                details.append(dict(cell_id=name, domain=str(domains[cell]), record=record, phase=phase, result=result))
    rows = []
    for method in features.DIAGNOSTIC_METHODS:
        for case in ('original', 'voltage_jitter', 'capacity_jitter'):
            changes, reasons, transitions = [], Counter(), Counter()
            original_count, perturbed_count = 0, 0
            for item in details:
                original = item['result']['cases']['original'][method]
                altered = item['result']['cases'][case][method]
                original_count += original['core'] is not None
                perturbed_count += altered['core'] is not None
                reasons[altered['reason']] += 1
                transitions[original['reason'] + ' -> ' + altered['reason']] += 1
                if original['core'] is not None and altered['core'] is not None:
                    changes.append(np.asarray([*altered['core'], altered['signature_area']])
                                   - np.asarray([*original['core'], original['signature_area']]))
            magnitude = np.abs(np.asarray(changes)) if changes else None
            rows.append(dict(method=method, case=case, attempted_phase_records=len(details),
                original_supported=original_count, changed_supported=perturbed_count, shared_supported=len(changes),
                lost_support=original_count-len(changes), gained_support=perturbed_count-len(changes),
                failure_reasons=dict(reasons), reason_transitions=dict(transitions),
                paired_mean_absolute_change=magnitude.mean(axis=0).tolist() if changes else None,
                paired_maximum_absolute_change=magnitude.max(axis=0).tolist() if changes else None))
    return details, dict(status='COMPLETED_FIXED_SOURCE_INPUT_NUMERICAL_AUDIT',
        source_context='outer_HUST__inner_ISU_ILCC', source_role='train', source_pool_cells=len(source_ids),
        selected_cells=len(selected), selection='first8_by_ID_SHA256', records=list(RECORDS),
        compared_phase_records=len(details), default_method=features.DEFAULT_METHOD,
        perturbation_plan=features.PERTURBATION_PLAN, comparisons=rows,
        difference_columns=[*features.CORE_COMPONENTS, 'signed_area_V'],
        method_or_threshold_selection_performed=False, labels_or_predictions_used=False,
        limitation='A numerical baseline is not known physical feature truth; this small sample does not cover every source.')


def run(args):
    started = time.perf_counter()
    private, public = Path(args.private_dir), Path(args.results_dir)
    private.mkdir(parents=True, exist_ok=True)
    public.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    attempt = private / 'incremental_audit_attempts' / stamp
    attempt.mkdir(parents=True)
    resources = Resources()
    sampler = threading.Thread(target=resources.sample, daemon=True)
    sampler.start()
    try:
        assert 1 <= args.workers <= 4
        assert sha(args.physical_prefix_archive) == PHYSICAL_SHA
        assert sha(args.v2_feature_archive) == V2_SHA
        assert sha(args.source_train_ids) == SOURCE_IDS_SHA
        code_sha = sha(features.__file__)
        with np.load(args.physical_prefix_archive, allow_pickle=False) as archive:
            ids, domains = archive['ids'].astype(str), archive['domains'].astype(str)
            physical, masks = archive['physical_viq'], archive['point_mask']
        with np.load(args.v2_feature_archive, allow_pickle=False) as archive:
            old_ids = archive['ids'].astype(str)
            order = {value: index for index, value in enumerate(old_ids)}
            old = archive['features'][[order[value] for value in ids]].reshape(576, 100, 4, 12)
        assert len(set(ids)) == 576 and physical.shape == (576, 100, 2, 150, 3)
        assert physical.dtype == np.float32 and masks.shape == (576, 100, 2, 150)
        assert np.isin(masks, (False, True)).all()
        masks = masks.astype(bool)
        source_ids = np.load(args.source_train_ids, allow_pickle=False).astype(str)
        assert len(set(source_ids)) == len(source_ids) == 352 and set(source_ids) <= set(ids)
        core, core_mask = np.zeros((576,100,12),np.float32), np.zeros((576,100,12),bool)
        area, area_mask = np.zeros((576,100,2),np.float32), np.zeros((576,100,2),bool)
        shape, shape_mask = np.zeros_like(physical), np.zeros_like(masks)
        full_signature, full_mask = np.zeros((576,100,2,6),np.float32), np.zeros((576,100,2,6),bool)
        reasons = np.full((576,100,2), '', dtype='<U64')
        starts, ends = np.full((576,100,2),-1,np.int16), np.full((576,100,2),-1,np.int16)
        residuals = np.zeros((576,100,2,5),np.float64)
        audits = [None] * 576
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            jobs = {executor.submit(_cell, i, physical[i], masks[i]): i for i in range(576)}
            for future in as_completed(jobs):
                index, result, receipt = future.result()
                core[index], core_mask[index] = result['core'], result['core_mask']
                area[index], area_mask[index] = result['signature_area'], result['signature_mask']
                shape[index], shape_mask[index] = result['shape_viq'], result['shape_mask']
                diag = result['diagnostics']
                full_signature[index], full_mask[index] = diag['signature_full'], diag['signature_full_mask']
                reasons[index], starts[index], ends[index] = diag['phase_reason'], diag['segment_start'], diag['segment_end']
                residuals[index] = diag['signature_identity_residuals_FP64']
                audits[index] = receipt
        bank = np.concatenate((core, area, old[:,:,1,:6], old[:,:,2,:6]),axis=-1)
        bank_mask = np.concatenate((core_mask, area_mask, old[:,:,1,6:]==1, old[:,:,2,6:]==1),axis=-1)
        assert bank.shape == bank_mask.shape == (576,100,26)
        assert np.isfinite(bank).all() and not bank[~bank_mask].any()
        arrays = dict(ids=ids, domains=domains, features=bank, feature_mask=bank_mask,
                      shape_viq=shape, shape_mask=shape_mask,
                      signature_full=full_signature, signature_full_mask=full_mask)
        output = private / 'RESPONSE_PREFIX_BANK.npz'
        if output.exists():
            with np.load(output, allow_pickle=False) as archive:
                assert set(archive.files)==set(arrays), 'EXISTING_BANK_SCHEMA_DIFFERS'
                for key,value in arrays.items():
                    np.testing.assert_array_equal(archive[key],value)
        else:
            np.savez_compressed(output,**arrays)
        np.savez_compressed(attempt/'NEW_FEATURE_DIAGNOSTICS.npz', ids=ids, domains=domains,
            phase_reasons=reasons, segment_start=starts, segment_end=ends,
            signature_identity_residuals_FP64=residuals)
        write(attempt/'PER_CELL_ISOLATION_PRIVATE.json', [dict(cell_id=str(ids[i]),**row) for i,row in enumerate(audits)])
        coverage = []
        for domain in sorted(set(domains)):
            keep = domains==domain
            for column,name in enumerate(BANK_NAMES):
                available = bank_mask[keep,:,column]
                phase = column//6 if column<12 else column-12 if column<14 else (column-14)%2
                group = 'core' if column<12 else 'signature_area' if column<14 else 'ICA_reused' if column<20 else 'DVA_reused'
                if column<14:
                    missing = Counter(reasons[keep,:,phase][~available].tolist())
                else:
                    missing = {'REUSED_V2_UNAVAILABLE':int((~available).sum())} if not available.all() else {}
                coverage.append(dict(domain=str(domain), group=group, column=column, feature=name, phase=phase,
                    cells=int(keep.sum()), records=int(available.size), available_records=int(available.sum()),
                    cells_any_available=int(available.any(axis=1).sum()), cells_all100_available=int(available.all(axis=1).sum()),
                    unavailable_reasons=json.dumps(missing,sort_keys=True)))
        write_csv(public/'INCREMENTAL_FEATURE_COVERAGE.csv',coverage)
        numeric_details, numeric = _numerical_audit(physical,masks,ids,domains,source_ids)
        write(attempt/'SOURCE_NUMERICAL_DETAIL_PRIVATE.json',numeric_details)
        write(public/'RESPONSE_SOURCE_NUMERICAL_ROBUSTNESS.json',numeric)
        source_lookup = {value:i for i,value in enumerate(ids)}
        source_positions = np.asarray([source_lookup[value] for value in source_ids])
        supported = area_mask[source_positions]
        source_residuals = residuals[source_positions][supported]
        redundancy = dict(status='ANALYTIC_AND_SOURCE_TRAIN_ARRAY_CHECKED', path='original_qualified_polygonal_xi_V',
            six_coordinates=list(features.SIGNATURE_NAMES), source_context='outer_HUST__inner_ISU_ILCC',
            source_train_cells=352, source_supported_phase_records=int(supported.sum()),
            maximum_absolute_FP64_identity_residuals=np.max(np.abs(source_residuals),axis=0).tolist() if len(source_residuals) else None,
            residual_names=['Sxi-1','Sxixi-0.5','SxiV+SVxi-Sxi*SV','SVV-0.5*SV^2','area-((Vend+Vstart)/2-E/dQ)'],
            retained_for_model='one_half_SxiV_minus_SVxi_per_phase;2_columns_total', units='V',
            discarded='constant_Sxi_and_Sxixi;endpoint_SV_and_SVV;shuffle_redundant_mixed_coordinate',
            algebraic_link='area=(Vend+Vstart)/2-E_Q/delta_Q', independent_new_measurement_claim=False,
            all_576_signature_arrays_kept_private_for_replay=True, target_labels_used=False)
        write(public/'SIGNATURE_SECOND_ORDER_REDUNDANCY.json',redundancy)
        assert sha(features.__file__)==code_sha, 'FEATURE_IMPLEMENTATION_CHANGED_DURING_AUDIT'
        resources.stop.set()
        sampler.join()
        costs = dict(wall_seconds=time.perf_counter()-started, CPU_workers=args.workers,
                     resources=resources.summary(), python=platform.python_version(), platform=platform.platform(),
                     explicit_label_reads=0, prediction_reads=0, raw_PKLs_reopened=0, model_forwards=0, optimizer_updates=0)
        write(public/'INCREMENTAL_P0_COST.json',costs)
        complete = dict(status='PASS', feature_version=features.VERSION, feature_implementation_sha256=code_sha,
            qualification_source_sha256=features.QUALIFICATION_SHA256, physical_prefix_archive_sha256=PHYSICAL_SHA,
            reused_V2_feature_archive_sha256=V2_SHA, source_train_ID_array_sha256=SOURCE_IDS_SHA,
            response_bank_sha256=sha(output), cells=576, phase_records=115200, model_bank_columns=26,
            bank_names=list(BANK_NAMES), model_bank_layout='core12_area2_ICA6_DVA6_separate_mask',
            shape_input='qualified_segment_resampled_to150_uniform_xi;Vtilde_I_over_medianabsI_xi',
            suffix_K40_K60_K80_tests=sum(row['suffix_tests'] for row in audits),
            masked_NaN_positive_negative_FP32_extreme_tests=sum(row['masked_tests'] for row in audits),
            cells_with_invalid_input_positions=sum(row['invalid_input_points']>0 for row in audits),
            new_qualified_phase_records=int(area_mask.sum()), ICA_DVA_reextracted=False,
            all_six_signature_coordinates_audited=True, only_two_signed_areas_enter_model=True,
            exact_nonzero_normalizers=True, additive_denominator_epsilon=0., denominator_reject_threshold=1e-12,
            physical_archive_members_decoded=['ids','domains','physical_viq','point_mask'],
            V2_archive_members_decoded=['ids','features'], full_NPZ_members_decoded_before_cell_selection=True,
            original_R_changed=False, source_scaler_certification='handled_by_independent_source_data_stage',
            explicit_label_reads=0, prediction_reads=0, raw_PKLs_reopened=0, optimizer_updates=0,
            new_audit_code_sha256=sha(__file__), costs=costs,
            scientific_limits=['retained records are not certified physical cycles','phase indices have no globally certified charge/discharge roles',
              'charge progress is not SOC','signed area has an explicit energy/endpoint identity','inherited upstream static-capacity phase-mask dependency remains',
              'qualification failures remain masked; none replaced by a different proxy'])
        write(attempt/'COMPLETE.json',complete)
        write(public/'INCREMENTAL_P0_ACCEPTANCE.json',complete)
        write(private/'INCREMENTAL_P0_COMPLETE.json',complete)
        print(json.dumps(dict(status=complete['status'],cells=576,new_qualified_phase_records=complete['new_qualified_phase_records'],
            suffix_tests=complete['suffix_K40_K60_K80_tests'],mask_tests=complete['masked_NaN_positive_negative_FP32_extreme_tests'],
            bank_sha256=complete['response_bank_sha256'],wall_seconds=costs['wall_seconds']),indent=2),flush=True)
        return complete
    except Exception as error:
        resources.stop.set()
        sampler.join()
        failure = dict(status='FAILED_ENGINEERING',error_type=type(error).__name__,error=str(error),
            traceback=traceback.format_exc(),explicit_label_reads=0,raw_PKLs_reopened=0,optimizer_updates=0,
            feature_implementation_sha256=sha(features.__file__),wall_seconds=time.perf_counter()-started)
        write(attempt/'FAILURE_PRIVATE.json',failure)
        raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--physical-prefix-archive',required=True)
    parser.add_argument('--v2-feature-archive',required=True)
    parser.add_argument('--source-train-ids',required=True)
    parser.add_argument('--private-dir',required=True)
    parser.add_argument('--results-dir',required=True)
    parser.add_argument('--workers',type=int,default=4)
    run(parser.parse_args())


if __name__=='__main__':
    main()
