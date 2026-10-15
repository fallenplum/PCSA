"""Fixed K100 source-internal native-head training, selected states stay in RAM."""
from n44b_common import *
import argparse,time,math

def fit(task,cell,seed,stage,lock):
    device=torch.device('cuda');run=OUT/stage/cell/taskname(task)/f'seed{seed}';mp=run/'manifest.json'
    if mp.exists():
        saved=json.loads(mp.read_text());assert saved['lock_sha256']==sha(LOCK)
        if saved['status']=='COMPLETE':
            for f,h in saved['artifact_sha256'].items():assert sha(run/f)==h
            return saved['summary_row']
        raise RuntimeError('INCOMPLETE_RUN_REQUIRES_REVIEW')
    sets,audit,corpus_hash,stats=get_data(task);contract=lock['source_contracts'][taskname(task)]
    assert audit==contract['split_audit'] and corpus_hash==contract['corpus_sha256']
    assert metrics_prior.shash(stats)==contract['stats_sha256']
    model,initial=build(cell,seed,device);generator=torch.Generator().manual_seed(seed)
    loaders={k:DataLoader(v,batch_size=32,shuffle=k=='train',num_workers=0,pin_memory=True,
        generator=generator if k=='train' else None) for k,v in sets.items()}
    optimizer=torch.optim.AdamW(model.parameters(),lr=1.5e-4,weight_decay=0.)
    scaler=torch.amp.GradScaler('cuda');history=[];orders=[];active=set();nonzero=set();best=math.inf
    state=state40=None;best40=math.inf;stale=selected=0;start=time.time()
    manifest={'status':'RUNNING','cell':cell,'task':task,'seed':seed,'lock_sha256':sha(LOCK),
        'native_initial_hash':initial,'full_initial_hash':thash(model.state_dict()),'split_audit':audit,
        'corpus_sha256':corpus_hash,'stats_sha256':metrics_prior.shash(stats),'inner_assessment_count':0,
        'training_contract':lock['training'],'source_code_sha256':lock['source_code_sha256'],'started_unix':start,
        'weights_storage':'RAM only; no optimizer/checkpoint files'}
    jwrite(mp,manifest);torch.cuda.reset_peak_memory_stats()
    try:
        for epoch in range(1,301):
            if epoch>40 and stale>=30:break
            model.train();sums=[];rec=[];align=[];order=[];et=time.time()
            for raw in loaders['train']:
                b=bdev(raw,device);order.extend(raw['source_index'].tolist());optimizer.zero_grad(set_to_none=True)
                mask=b['target_mask'].clone();mask[:,:100]=0
                with torch.autocast('cuda',dtype=torch.float16):
                    pred,aux=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],target=b['target'],target_mask=mask)
                w=mask.float();pred_loss=((pred.float()-b['target'].float()).square()*w).sum()/w.sum().clamp_min(1)
                recovery=aux.get('recovery',pred_loss.new_zeros(()));alignment=aux.get('alignment',pred_loss.new_zeros(()))
                loss=pred_loss+100*recovery+10*alignment
                assert torch.isfinite(loss),'NONFINITE_OBJECTIVE'
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                if epoch<=2:
                    for name,p in model.named_parameters():
                        if p.grad is not None:
                            active.add(name)
                            if bool(p.grad.abs().sum()>0):nonzero.add(name)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(optimizer);scaler.update();sums.append(float(pred_loss.detach()));rec.append(float(recovery.detach()));align.append(float(alignment.detach()))
            _,metric=evaluate_dense(model,loaders['val'],device);value=metric['dataset_macro_mape_percent']
            history.append({'epoch':epoch,'prediction_mse':float(np.mean(sums)),'recovery_mse':float(np.mean(rec)),
                'alignment_loss':float(np.mean(align)),'source_val_mape_percent':value,'seconds':time.time()-et})
            orders.append({'epoch':epoch,'source_order_sha256':hashlib.sha256(np.asarray(order,np.int64).tobytes()).hexdigest(),'sample_count':len(order)})
            if value<best:
                best=value;stale=0;selected=epoch;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:stale+=1
            if epoch<=40 and value<best40:
                best40=value;ep40=epoch;state40={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            cwrite(run/'training_history.csv',history);cwrite(run/'training_order_hashes.csv',orders)
            if epoch==1 or epoch%20==0:print(json.dumps({'cell':cell,'task':taskname(task),'seed':seed,'epoch':epoch,'val':value,'best':best,'seconds':time.time()-start}),flush=True)
        assert state is not None and state40 is not None
        model.load_state_dict(state);vr,vm=evaluate_dense(model,loaders['val'],device)
        diagnostic=dict(getattr(model,'last',{}));manifest['inner_assessment_count']=2;jwrite(mp,manifest)
        ir,im=evaluate_dense(model,loaders['inner'],device)
        # The 40-epoch state is a pre-declared budget diagnostic, never used to choose architecture.
        model.load_state_dict(state40);i40,m40=evaluate_dense(model,loaders['inner'],device)
        row={'cell':cell,'task':taskname(task),'inner_domain':task['inner_holdout'],'seed':seed,
            'inner_mape_percent':im['dataset_macro_mape_percent'],'inner_40epoch_mape_percent':m40['dataset_macro_mape_percent'],
            'source_val_mape_percent':vm['dataset_macro_mape_percent'],'best_epoch':selected,'best_epoch_within40':ep40,
            'epochs_ran':len(history),'total_params':sum(p.numel() for p in model.parameters()),
            'active_params':sum(p.numel() for n,p in model.named_parameters() if n in active),
            'nonzero_params':sum(p.numel() for n,p in model.named_parameters() if n in nonzero),
            'training_seconds':time.time()-start,'peak_vram_bytes':torch.cuda.max_memory_allocated(),
            'inner_battery_count':im['battery_count'],'selected_state_hash':thash(state),'selected_40_state_hash':thash(state40)}
        cwrite(run/'metrics_by_battery.csv',ir);cwrite(run/'source_validation_metrics_by_battery.csv',vr)
        cwrite(run/'budget40_metrics_by_battery.csv',i40);jwrite(run/'inner_metrics.json',im);jwrite(run/'budget40_metrics.json',m40)
        jwrite(run/'selected_module_diagnostics.json',diagnostic)
        manifest.update(status='COMPLETE',summary_row=row,finished_unix=time.time(),active_parameter_names=sorted(active),
            nonzero_parameter_names=sorted(nonzero),selected_state_hash=thash(state),
            inner_evaluation_scope='one each for predeclared40-budget and final source-val-selected state; neither affects selection',
            artifact_sha256={p.name:sha(p) for p in run.iterdir() if p.is_file() and p!=mp})
        jwrite(mp,manifest);print(json.dumps({'COMPLETE':row}),flush=True);return row
    except Exception as e:
        manifest.update(status='FAILED',error=repr(e));jwrite(mp,manifest);raise
    finally:
        del model,state,state40;gc.collect();torch.cuda.empty_cache()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['diagnostic','innovation','confirmation'],default='diagnostic');args=parser.parse_args()
    torch.set_num_threads(4);lock=json.loads(LOCK.read_text())
    for p,h in lock['source_code_sha256'].items():assert sha(ROOT/p)==h,('CODE_CHANGED',p)
    if args.stage=='diagnostic':cells=['M0','M1','M2','M3','M4','M5','M6','M7','S0','S1'];tasks=lock['tasks'][:4];seeds=[2024]
    elif args.stage=='innovation':
        assert json.loads((OUT/'DIAGNOSTIC_DECISION.json').read_text())['innovation_authorized']
        cells=['C0','C1','C2'];tasks=lock['tasks'][:4];seeds=[2024]
    else:
        assert json.loads((OUT/'INNOVATION_DECISION.json').read_text())['promote']
        cells=['M0','C0','C1','C2','S0','S1'];tasks=lock['tasks'];seeds=lock['seeds']
    rows=[]
    for index,task in enumerate(tasks):
        for s in seeds:
            for cell in cells:
                existing_stage='diagnostic' if cell in ('M0','S0','S1') and index<4 and s==2024 else 'innovation' if cell.startswith('C') and index<4 and s==2024 else args.stage
                row=fit(task,cell,s,existing_stage,lock)
                row.update(task_index=index,manifest=(OUT/existing_stage/cell/taskname(task)/f'seed{s}/manifest.json').relative_to(ROOT).as_posix())
                rows.append(row);cwrite(OUT/f'{args.stage.upper()}_MATRIX.csv',rows)
                jwrite(OUT/'STATUS.json',{'status':'RUNNING','stage':args.stage,'entries':len(rows),'planned':len(tasks)*len(seeds)*len(cells),'latest':[taskname(task),cell,s]})
    jwrite(OUT/'STATUS.json',{'status':'COMPLETE','stage':args.stage,'entries':len(rows),'lock_sha256':sha(LOCK)})

if __name__=='__main__':main()
