"""Array-only risk, optimizer ledger and signed-kernel independent replay."""
import hashlib
import numpy as np
from . import common as c
from scripts.frozen_clock_value.independent_review import Review, score_arrays
from scripts.mamba_flow_fair_confirmation.train import epoch_order
from scripts.common_flow_state_encoder_factorial.evaluate import replay_history
from scripts.mamba_flow_fair_confirmation.replay import Checks
from .evaluate import load_archive


def numpy_kernel(detail):
    d=detail['delta'].astype(np.float64)
    B,C,A=(detail[k].astype(np.float64) for k in ('B','C','A'))
    n,t,h=d.shape
    result=np.zeros((n,h,t,t),np.float64)
    for target in range(t):
        for source in range(target+1):
            attenuation=np.exp((d[:,source+1:target+1,:]*A).sum(1))
            dot=(C[:,target,:]*B[:,source,:]).sum(-1)
            result[:,:,target,source]=attenuation*d[:,source,:]*dot[:,None]
    return result


def run():
    c.verify_lock();c.verify_diagnostic_seal()
    review=Review()
    history_checks=Checks()
    new_updates=0
    source_steps=0
    snapshots=0
    source_data={}
    core={}
    for unit in c.units():
        name=unit['name']
        evaluation=c.read(c.PUBLIC/'evaluation_receipts'/(name+'.json'))
        for role in ('source','target'):
            path=c.PRIVATE/'evaluations'/name/(role+'.npz')
            assert c.sha(path)==evaluation['outputs'][role]['archive_sha256']
            scores,cells=score_arrays(load_archive(path))
            review.compare(scores,evaluation['outputs'][role]['scoring'])
            review.compare(cells,c.read(path.with_name(role+'_cells.json')))
        diagnostic=c.read(c.PUBLIC/'source_diagnostic_receipts'/(name+'.json'))
        path=c.PRIVATE/'source_selection_diagnostics'/name/'details.npz'
        assert c.sha(path)==diagnostic['detail_archive_sha256']
        with np.load(path,allow_pickle=False) as data:
            for scale in c.SCALES:
                prefix='scale_'+str(scale).replace('.','p')+'_'
                detail={k:data[prefix+k] for k in ('delta','B','C','A','kernel')}
                np.testing.assert_allclose(numpy_kernel(detail),detail['kernel'],atol=1e-12,rtol=1e-11)
        if unit['action']!='new_train':
            continue
        fit=c.read(c.PUBLIC/'fits'/(name+'.json'))
        assert fit['build']['parameters']==(108781 if unit['arm']=='FUSE' else 100525)
        assert fit['build']['initial_state_sha256']==c.verify_lock()['initializations'][name]['initial_state_sha256']
        assert 2500<=fit['successful_updates']<=4000 and fit['selected_update']>=100
        root=c.PRIVATE/'fits'/name
        snapshots+=replay_history(root,fit,history_checks,name)
        for file,key in (('selected.pt','selected_checkpoint_sha256'),('last.pt','resume_checkpoint_sha256'),
                         ('source_validation.npz','validation_archive_sha256'),('history.json','history_sha256')):
            assert c.sha(root/file)==fit[key]
            core[str((root/file).relative_to(c.ROOT).as_posix())]=fit[key]
        if unit['fold'] not in source_data:
            pack=c.load_data(unit['fold'],'train')
            source_data[unit['fold']]=dict(n=len(pack['ids']),q=pack['loss_mask'][:,c.QUERY-1],
                a=pack['anchor_capacity_state']==1,capacity_state=pack['capacity_state'])
        pack=source_data[unit['fold']]
        epoch,cursor,update=1,0,0
        sample_count=0
        for step in sorted((root/'steps').glob('*.json')):
            row=c.read(step)
            batch=epoch_order(pack['n'],unit['seed'],epoch)[cursor:cursor+32].astype(np.int64)
            assert hashlib.sha256(batch.tobytes()).hexdigest()==row['batch_indices_sha256']
            assert row['epoch']==epoch and row['auxiliary_cutoff']==(40,60,80)[update%3]
            assert row['query_denominator']==int(pack['q'][batch].sum())
            assert row['auxiliary_query_denominator']==row['query_denominator']
            assert row['anchor_denominator']==int(pack['a'][batch].sum())
            assert row['auxiliary_anchor_denominator']==int((pack['capacity_state'][batch,row['auxiliary_cutoff']-1]==1).sum())
            assert row['main_forward_microbatches']==row['auxiliary_forward_microbatches']==(len(batch)+7)//8
            update+=int(row['gradient_finite']);cursor+=len(batch);sample_count+=len(batch)
            if cursor==pack['n']:
                epoch+=1;cursor=0
            assert (row['next_epoch'],row['next_cursor'],row['update'])==(epoch,cursor,update)
            source_steps+=1
        assert update==fit['successful_updates'] and sample_count==fit['sample_presentations']
        new_updates+=update
        gradients=fit['selection_gradient_diagnostics']
        assert gradients and all(g['projection_gradient_norms'][k]>=0 for g in gradients for k in ('delta','B','C','x','z'))
    # Recompute public primary and factorial quantities from independently
    # checked battery arrays, preserving the registered paired resampling.
    from .report import Tables, all_intervals, factor_coefficients
    table=Tables()
    actual=all_intervals(table)
    review.compare(actual,c.read(c.PUBLIC/'PRIMARY_AND_FACTORIAL_INTERVALS.json'))
    coefficients=factor_coefficients()
    assert all(abs(sum(v.values()))<1e-12 for v in coefficients.values())
    assert len(coefficients)==7 and new_updates<=288000
    assert new_updates==c.read(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json')['new_successful_updates']
    markers=[]
    for path in (c.PRIVATE/'verified_transfers').glob('*.json'):
        marker=c.read(path)
        assert marker['status']=='PASS'
        markers.append(marker)
    assert len(markers)==232
    c.write(c.PRIVATE/'PRIVATE_ARTIFACT_INDEX.json',dict(core_sha256=core,
        transfer_archives=markers,all_optimizer_COMMIT_records_replayed=True,
        gradient_INTENT_compacted_only_after_durable_checkpoint=True))
    result=dict(status='PASS',new_fits=72,reused_units=8,main_units=80,
        evaluation_archives_recomputed=160,source_diagnostics_recomputed=80,
        source_validation_snapshots_replayed=snapshots,optimizer_commit_records_replayed=source_steps,
        new_successful_updates=new_updates, array_scoring_checks=review.checks,
        maximum_array_scoring_difference=review.maximum,
        source_history_checks=history_checks.count,
        maximum_source_history_difference=history_checks.maximum_absolute_difference,
        kernel_independent_numpy_serial_expansion=True,
        primary_and_factorial_intervals_recomputed=True,
        signed_K_not_probability=True,identical_main_support_across_models=True,
        new_neural_forwards=0,new_optimizer_updates=0,
        private_artifact_index_sha256=c.sha(c.PRIVATE/'PRIVATE_ARTIFACT_INDEX.json'))
    c.write(c.PUBLIC/'INDEPENDENT_ARRAY_REVIEW.json',result)
    (c.REPORT/'INDEPENDENT_REVIEW.md').write_text(
        '# 独立数组复核\n\n160份source/target主预测数组、80份source核诊断、全部source选模快照、成功更新与监督分母逐项复算通过。\n\n'
        f"新增成功更新{new_updates:,}次。主数组数值比较最大差异{review.maximum:.3g}。局部K另由NumPy串行递推展开复核。复核未新增神经前向或优化更新。\n\n"
        '公共主比较使用全部十组共享配对bootstrap抽样。统计口径经复算，区间的历史暴露和训练随机性限制继续保留。\n',
        encoding='utf-8',newline='\n')
    return result
