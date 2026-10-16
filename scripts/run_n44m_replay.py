"""Replay locked selected epochs; fail closed before interpreting a different state."""
import argparse,csv,hashlib,json,time,gc
import n44b_common as c

OUT=c.ROOT/'results/n44_mechanism'
LOCK=c.ROOT/'configs/N44M_LOCK.json'

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def replay(task,cell):
    lock=json.loads(LOCK.read_text())
    for p,h in lock['source_code_sha256'].items():assert c.sha(c.ROOT/p)==h,('CODE_CHANGED',p)
    origin=c.ROOT/'results/n44_bmf_core/diagnostic'/cell/c.taskname(task)/'seed2024'
    original=json.loads((origin/'manifest.json').read_text());row=original['summary_row']
    run=OUT/cell/c.taskname(task);mp=run/'DONE.json'
    if mp.exists():
        saved=json.loads(mp.read_text());assert saved['lock_sha256']==c.sha(LOCK)
        for p,h in saved['artifact_sha256'].items():assert c.sha(run/p)==h
        return saved
    assert not (run/'RUNNING.json').exists(),'INCOMPLETE_REPLAY_REQUIRES_REVIEW'
    sets,audit,corpus_hash,stats=c.get_data(task)
    assert audit==original['split_audit'] and corpus_hash==original['corpus_sha256']
    assert c.metrics_prior.shash(stats)==original['stats_sha256']
    device=c.torch.device('cuda');model,native_initial=c.build(cell,2024,device)
    assert native_initial==original['native_initial_hash'] and c.thash(model.state_dict())==original['full_initial_hash']
    generator=c.torch.Generator().manual_seed(2024)
    loaders={k:c.DataLoader(v,batch_size=32,shuffle=k=='train',num_workers=0,pin_memory=True,
        generator=generator if k=='train' else None) for k,v in sets.items()}
    optimizer=c.torch.optim.AdamW(model.parameters(),lr=1.5e-4,weight_decay=0.)
    scaler=c.torch.amp.GradScaler('cuda');expected=read(origin/'training_history.csv');orders=read(origin/'training_order_hashes.csv')
    history=[];started=time.time()
    c.jwrite(run/'RUNNING.json',{'cell':cell,'task':task,'selected_epoch':row['best_epoch'],'lock_sha256':c.sha(LOCK),'started':started})
    for epoch in range(1,int(row['best_epoch'])+1):
        model.train();order=[];sums=[]
        for raw in loaders['train']:
            b=c.bdev(raw,device);order.extend(raw['source_index'].tolist());optimizer.zero_grad(set_to_none=True)
            mask=b['target_mask'].clone();mask[:,:100]=0
            with c.torch.autocast('cuda',dtype=c.torch.float16):
                pred,aux=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],target=b['target'],target_mask=mask)
            w=mask.float();pred_loss=((pred.float()-b['target'].float()).square()*w).sum()/w.sum().clamp_min(1)
            loss=pred_loss+100*aux['recovery']+10*aux['alignment'];assert c.torch.isfinite(loss)
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            c.torch.nn.utils.clip_grad_norm_(model.parameters(),1.);scaler.step(optimizer);scaler.update();sums.append(float(pred_loss.detach()))
        _,vm=c.evaluate_dense(model,loaders['val'],device)
        order_sha=hashlib.sha256(c.np.asarray(order,c.np.int64).tobytes()).hexdigest()
        assert order_sha==orders[epoch-1]['source_order_sha256']
        delta=vm['dataset_macro_mape_percent']-float(expected[epoch-1]['source_val_mape_percent'])
        history.append({'epoch':epoch,'prediction_mse':float(c.np.mean(sums)),
            'source_val_mape_percent':vm['dataset_macro_mape_percent'],'original_val_difference_pp':delta,'order_hash_match':True})
        c.cwrite(run/'REPLAY_HISTORY.csv',history)
        if epoch==1 or epoch%25==0:print(json.dumps({'replay':cell,'task':c.taskname(task),'epoch':epoch,'selected':row['best_epoch'],'val_difference':delta,'seconds':time.time()-started}),flush=True)
    selected_hash=c.thash(model.state_dict())
    receipt={'status':'MATCH' if selected_hash==row['selected_state_hash'] else 'HASH_MISMATCH',
        'selected_state_hash':selected_hash,'original_selected_state_hash':row['selected_state_hash'],
        'source_val_max_abs_delta_pp':max(abs(r['original_val_difference_pp']) for r in history),
        'native_initial_hash':native_initial,'replay_seconds':time.time()-started,'selected_epoch':row['best_epoch']}
    c.jwrite(run/'REPLAY_VERIFICATION.json',receipt)
    assert selected_hash==row['selected_state_hash'],'SELECTED_STATE_HASH_MISMATCH_NO_MECHANISM_ATTRIBUTION'
    assert receipt['source_val_max_abs_delta_pp']<1e-9
    del optimizer,scaler;model.zero_grad(set_to_none=True);c.torch.cuda.empty_cache()
    # Analysis is imported only after the original selected state is verified.
    import n44m_analysis as analysis
    analysis.analyze(model,sets,stats,task,cell,run,device)
    assert c.thash(model.state_dict())==selected_hash,'ANALYSIS_MODIFIED_PARAMETERS'
    completed={'status':'COMPLETE','task':task,'cell':cell,'lock_sha256':c.sha(LOCK),
        'state_hash_exact_match':True,'original_results_modified':False,'new_forecast_architecture':False,
        'seconds':time.time()-started,'artifact_sha256':{p.name:c.sha(p) for p in run.iterdir() if p.is_file() and p.name not in ('DONE.json','RUNNING.json')}}
    c.jwrite(mp,completed);(run/'RUNNING.json').unlink()
    del model;gc.collect();c.torch.cuda.empty_cache()
    print(json.dumps({'COMPLETE':cell,'task':c.taskname(task),'seconds':completed['seconds']}),flush=True)
    return completed

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--task-index',type=int);parser.add_argument('--cell');args=parser.parse_args()
    c.torch.set_num_threads(4);tasks=json.loads(c.LOCK.read_text())['tasks'][:4]
    indices=[args.task_index] if args.task_index is not None else [2,0,1,3]
    cells=[args.cell] if args.cell else ['M0','M4','M6','M7']
    assert all(cell in ['M0','M4','M6','M7'] for cell in cells)
    completed=[]
    for index in indices:
        for cell in cells:
            completed.append(replay(tasks[index],cell));c.jwrite(OUT/'QUEUE_STATUS.json',{'status':'RUNNING','completed_by_queue':len(completed),'last':[index,cell]})
    c.jwrite(OUT/'QUEUE_STATUS.json',{'status':'COMPLETE','completed_by_queue':len(completed)})

if __name__=='__main__':main()
