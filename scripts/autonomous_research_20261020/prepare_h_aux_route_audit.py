"""Freeze the new functional graph after acceptance; opaque old-file hashes only."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import h_aux_route_common as c


def plan():
    c.need(not c.LOCK.exists(), 'DO_NOT_OVERWRITE_H_AUX_ROUTE_EXECUTION_LOCK')
    c.need(not (c.PRIVATE / 'runs').exists(), 'FORMAL_RUNS_PRECEDE_EXECUTION_LOCK')
    acceptance_path = c.REPORT / 'ENGINEERING_ACCEPTANCE.json'
    acceptance = c.read(acceptance_path)
    sources = {name: c.sha(path) for name, path in c.source_paths().items()}
    c.need(acceptance.get('status') == 'PASS' and acceptance.get('source_sha256') == sources,
           'CURRENT_H_AUX_ROUTE_IMPLEMENTATION_NOT_ACCEPTED')
    c.need(acceptance.get('real_source_debug_steps') == acceptance.get('new_formal_fits') == 0 and
           acceptance.get('synthetic_optimizer_step_calls') == 8,
           'ENGINEERING_BUDGET_OR_REAL_DATA_SCOPE_CHANGED')
    qualification_path = c.PUBLIC / 'SYNTHETIC_OPTIMIZER_QUALIFICATION.json'
    qualification = c.read(qualification_path)
    c.need(qualification.get('status') == 'PASS_EIGHT_STEP_SYNTHETIC_QUALIFICATION' and
           qualification.get('optimizer_step_calls_completed') == 8 and
           qualification.get('optimizer_step_attempts') == 8 and
           qualification.get('real_array_reads') == qualification.get('new_formal_fits') == 0,
           'EXACT_EIGHT_STEP_QUALIFICATION_REQUIRED')
    for name, expected in qualification['code_sha256'].items():
        c.need(c.sha(ROOT / name) == expected, 'SYNTHETIC_QUALIFIED_CODE_CHANGED')
    binding = c.collect_old_binding(verify_artifacts=True)
    initialization = {str(seed): c.initial_identity(seed) for seed in c.SEEDS}
    for name, baseline in binding['H_STRONG_reuse'].items():
        seed = name.rsplit('seed', 1)[1]
        c.need(seed in initialization and baseline['initial_state_sha256'] == initialization[seed]['base_state_sha256'] and
               baseline['common_head_initial_sha256'] == initialization[seed]['base_head_sha256'],
               'NEW_BASE_INITIALIZATION_NOT_ORIGINAL_H_STRONG')
    old_done = c.legacy.PUBLIC / 'FINALIZATION_DONE.json'
    scored = c.legacy.PRIVATE / 'HELD_CELL_RECORDS.json'
    c.need(c.read(old_done).get('status') == 'COMPLETE' and scored.is_file(),
           'COMPLETED_OLD_REFERENCE_RESULTS_REQUIRED')
    code_base = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, check=True,
                               capture_output=True, text=True).stdout.strip()
    lock = {'schema': 'H_AUX_ROUTE_AUDIT_EXECUTION_LOCK_V1',
            'status': 'FROZEN_H_AUX_ROUTE_SOURCE_FUNCTION_AUDIT', 'date': '2026-10-23',
            'code_base_commit': code_base,
            'code_identity': 'exact_sha256_files_including_uncommitted_new_stage_published_with_this_lock',
            'contract': c.CONTRACT, 'environment': c.runtime_environment(),
            'units': c.units(), 'initialization': initialization, 'old_binding': binding,
            'old_scoring_binding': {'old_finalization_done_sha256': c.sha(old_done),
                                    'old_held_cell_records_sha256': c.sha(scored)},
            'code_sha256': sources, 'protocol_sha256': c.sha(c.REPORT / 'PROTOCOL.md'),
            'acceptance_sha256': c.sha(acceptance_path),
            'synthetic_qualification_sha256': c.sha(qualification_path),
            'new_formal_fits_planned': 192, 'old_H_STRONG_fits_reused': 64,
            'new_formal_fits_completed_at_freeze': 0,
            'synthetic_optimizer_step_calls_spent': 8,
            'real_source_debug_steps': 0, 'new_source_array_reads_during_plan': 0,
            'weight_deserializations_during_plan': 0,
            'source_only': True, 'inner_outer_evaluations_allowed': 0,
            'source_completion_publication_required_before_held_scoring': True,
            'historical_development_exposure_retained': True,
            'old_STOP_STATIC_REFERENCE_TRANSFER_retained': True}
    c.need(len(lock['units']) == 192, 'EXACT_192_UNITS_REQUIRED')
    c.jwrite(c.LOCK, lock)
    c.IO.write_receipt(c.PRIVATE / 'PLAN_IO_RECEIPT.json')
    return {'status': lock['status'], 'lock_sha256': c.sha(c.LOCK),
            'new_formal_fits_completed': 0, 'planned_new_formal_fits': 192,
            'synthetic_optimizer_step_calls_spent': 8}


if __name__ == '__main__':
    print(json.dumps(plan()))
