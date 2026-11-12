from copy import deepcopy
import json
from . import common as c
from scripts.viq10lodo.protocol import configurations as old_configurations
def unit_name(arm,fold,seed):
    return arm.replace('-','_')+'__outer_'+fold+'__seed_'+str(seed)
def registered_units():
    result=[dict(name=unit_name(arm,fold,seed),arm=arm,fold=fold,seed=seed,action='new_train',reuse=False)
            for seed in c.SEEDS for fold in c.FOLDS for arm in c.ARMS]
    assert len(result)==160
    return result
def configurations():
    old=old_configurations(8)
    return {arm:deepcopy(old[arm]) for arm in c.ARMS}
def specification():
    cfg=configurations()
    return dict(schema_version='flow_seed_extension_v1',stage=c.STAGE,
        cohort=dict(batteries=576,domains={fold:None for fold in c.FOLDS},
                    cohort_or_splits_redrawn=False,source_data_contract='reuse_frozen_viq_only_v1',
                    original_stage='viq_only_10lodo_v1'),
        folds=list(c.FOLDS),seeds=list(c.SEEDS),arms=list(c.ARMS),
        units=registered_units(),configurations=cfg,
        reuse=dict(existing_seeds=[3407,2024],new_seed_count=8,old_lock_sha256='253745ea71c09be0ca5bd51b531070fa846f5964ed11add24f0274f203eece0f'),
        evaluation=dict(source_selection='full_K100_native_point_weighted_MAPE',
                        target_after_all_source_selection=True,query_count=128,
                        metrics=['MAPE','MAE','RMSE'],bootstrap_seed=20261107),
        training=dict(max_successful_updates=4000,new_fits=160,optimizer='AdamW',
                      learning_rate=0.0003,weight_decay=0.01,effective_batch=32,microbatch=8,
                      precision='FP32',gradient_clip=1.0,auxiliary_cutoffs=[40,60,80],
                      auxiliary_cutoff_weight=0.25))
def prepare():
    c.CONFIG.mkdir(parents=True,exist_ok=True)
    if c.SPEC.exists() and c.read(c.SPEC)!=specification(): raise RuntimeError('SPEC_CHANGED')
    c.write(c.SPEC,specification())
    (c.CONFIG/'TASK_SPEC.md').write_text('# SR-111 与 Vanilla Mamba2-Flow 八新增种子扩展\\n\\n'
      '在原VIQ-only十域LODO合同上新增固定种子42、111、555、777、1234、2025、2026、31415。'
      '原数据、划分、scaler、Flow配置、BOTH损失、source选模和query保持一致。'
      '旧实验锁与旧结果只读，新增160个source训练和160个target评价单元。\\n',encoding='utf-8',newline='\n')
    return c.read(c.SPEC)
if __name__=='__main__': print('READY',len(prepare()['units']))
