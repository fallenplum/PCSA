"""Inventory actual HCLD completions; absence never becomes a negative score."""
from __future__ import annotations
import csv
import itertools
from hcld_common import RESULTS,REPORT,VARIANTS,SEEDS,TASKS,read_json,sha,write_json


def inventory():
    rows=[]
    for task,variant,sd in itertools.product(TASKS,VARIANTS,SEEDS):
        key=f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"
        directory=RESULTS/'P1'/key/variant/f'seed_{sd}'
        selected=directory/'SELECTED.json';done=directory/'DONE.json'
        rows.append(dict(task=key,variant=variant,seed=sd,
            status='REQUIRES_IDENTITY_REPLAY' if done.exists() else 'SOURCE_SELECTED_INNER_SEALED' if selected.exists() else 'NOT_STARTED',
            selected_sha256=sha(selected) if selected.exists() else '',done_sha256=sha(done) if done.exists() else ''))
    return rows


def main():
    RESULTS.mkdir(parents=True,exist_ok=True);rows=inventory()
    with (RESULTS/'P1_STATUS.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    source_selected=sum(bool(r['selected_sha256']) for r in rows);complete=sum(bool(r['done_sha256']) for r in rows)
    if source_selected or complete:
        raise RuntimeError('FORMAL_ARTIFACTS_PRESENT: complete data-bound replay/scoring before using this partial inventory')
    # A marker alone is insufficient: a real completion requires selected-weight
    # replay and point/cohort provenance after the data contract is implemented.
    value=dict(status='PARTIAL_NO_P1_PERFORMANCE_CLAIM',expected_formal_units=len(rows),source_selected=source_selected,
        completion_markers=complete,verified_formal_completions=0,source_selection_barrier_passed=False,
        inner_access_authorized=False,new_inner_evaluations=0,new_outer_evaluations=0,
        reason='C data contract missing; orchestration and cohort scoring not implemented or executed',
        research_recommendation='NO_P1_EVIDENCE',
        empirical_gain_claim=None,component_necessity_claim=None)
    write_json(REPORT/'EXPERIMENT_STATUS.json',value)
    print(value)


if __name__=='__main__':main()
