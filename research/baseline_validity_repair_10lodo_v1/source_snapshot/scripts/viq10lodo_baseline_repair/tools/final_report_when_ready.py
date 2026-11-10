"""Build the fixed comparison only after the complete evaluation receipt exists."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    args = parser.parse_args()
    project = args.project.resolve()
    sys.path.insert(0, str(project))
    from scripts.viq10lodo_baseline_repair import common as c
    from scripts.viq10lodo_baseline_repair import build_final_report as report

    state_path = c.PUBLIC / 'REPORT_BUILD_STATUS.json'
    code_sha = hashlib.sha256(Path(report.__file__).read_bytes()).hexdigest()
    complete_path = c.PUBLIC / 'EVALUATION_MATRIX_COMPLETE.json'
    while not complete_path.is_file():
        c.write(state_path, dict(status='WAIT_ALL210_TARGET_EVALUATIONS',
                                report_code_sha256=code_sha, target_arrays_opened=0))
        time.sleep(60)
    receipt = c.read(complete_path)
    if receipt.get('status') != 'ALL210_EVALUATIONS_COMPLETE':
        raise ValueError('UNEXPECTED_EVALUATION_COMPLETION_IDENTITY')
    manifest = c.PRIVATE / 'SR_REFERENCE_MANIFEST.json'
    c.write(state_path, dict(status='BUILDING_VERIFIED_REPORT', report_code_sha256=code_sha))
    try:
        report.make_sr_manifest(project, manifest)
        summary = report.build(project, manifest, c.PUBLIC / 'final_aggregates')
    except Exception as error:
        c.write(state_path, dict(status='REPORT_VERIFICATION_FAILED',
                                error_type=type(error).__name__, message=str(error),
                                report_code_sha256=code_sha))
        raise
    c.write(state_path, dict(status='COMPLETE', comparison_status=summary['status'],
                            report_code_sha256=code_sha, target_models=8,
                            target_arrays_replayed=240, new_optimizer_updates=0))
    print('FINAL_RESEARCH_REPORT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
