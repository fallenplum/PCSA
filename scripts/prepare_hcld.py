"""Inspect HCLD readiness without substituting historical cached data."""
from __future__ import annotations
import argparse
import json
from hcld_common import PACKAGE,REPORT,read_json,sha
from hcld_data import DataContractBlocked,require_c_contract


def engineering_readiness():
    receipt=read_json(REPORT/'PACKAGE_RECEIPT.json');readiness=read_json(REPORT/'DATA_READINESS.json')
    return dict(package=receipt['status'],data=readiness['status'],
                new_C_records=readiness['read_boundaries']['new_C_records_materialized'],
                formal_fit_allowed=False,missing_package_files=receipt['missing_required_package_components'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('status','prepare-c'))
    args=parser.parse_args()
    if args.action=='status':print(json.dumps(engineering_readiness(),ensure_ascii=False,indent=2));return
    try:require_c_contract(PACKAGE)
    except DataContractBlocked as error:raise SystemExit('BLOCKED_BEFORE_C_MATERIALIZATION: '+str(error))


if __name__=='__main__':main()
