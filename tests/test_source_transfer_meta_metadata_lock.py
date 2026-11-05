"""Bounded concurrent counter check; no network, labels, virtual gradient, or optimizer."""
import ast,multiprocessing,sys
from pathlib import Path
import pytest
from scripts.source_transfer_meta import common as c


def reserve_many(root,index):
    from scripts.source_transfer_meta import common as local
    from scripts.source_transfer_meta.train import reserve_virtual
    local.PRIVATE=Path(root)
    unit=dict(name='SYNTHETIC_METADATA_'+str(index));directory=local.PRIVATE/unit['name']
    (directory/'virtual_dispatches').mkdir(parents=True)
    for step in range(20):
        path,number=reserve_virtual(directory,unit,dict(attempt=step,update=step))
        entry=local.read(path);entry['status']='COMPLETE';local.write(path,entry)
        assert number==step+1


@pytest.mark.skipif(sys.platform!='linux',reason='The repaired production lock is Linux flock')
def test_four_concurrent_metadata_writers_no_lost_updates(tmp_path):
    context=multiprocessing.get_context('spawn')
    processes=[context.Process(target=reserve_many,args=(str(tmp_path),i)) for i in range(4)]
    for process in processes:process.start()
    for process in processes:process.join(timeout=40)
    assert all(p.exitcode==0 for p in processes)
    budget=c.read(tmp_path/'VIRTUAL_BUDGET.json')
    assert budget['reserved']==80 and set(budget['by_unit'].values())=={20}
    rows=[c.read(p) for p in tmp_path.glob('SYNTHETIC_METADATA_*/virtual_dispatches/*.json')]
    assert len(rows)==80 and {r['global_reservation'] for r in rows}==set(range(1,81))
    assert all(not r['parameters_written_back'] and not r['actual_optimizer_step'] and r['status']=='COMPLETE' for r in rows)


def test_scientific_training_AST_and_original_lock_are_preserved():
    report=c.REPORT;record=c.read(report/'EXECUTION_METADATA_LOCK_REPAIR.json')
    assert record['original_source_lock_sha256']==c.sha(report/'EXPERIMENT_LOCK.json')
    for name,allowed in [('train.py','reserve_virtual'),('common.py','verify_lock')]:
        def nodes(path):
            return [ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text(encoding='utf-8')).body
                if not isinstance(n,ast.FunctionDef) or n.name!=allowed]
        assert nodes(c.ROOT/'scripts/source_transfer_meta'/name)==nodes(report/'metadata_lock_repair_before'/name)
    lock=c.read(report/'EXPERIMENT_LOCK.json')
    for relative,digest in lock['code_sha256'].items():
        if relative in record['code_sha256_overrides']:continue
        assert c.sha(c.ROOT/relative)==digest
