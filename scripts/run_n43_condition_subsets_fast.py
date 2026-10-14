"""Equivalent source-val interpolation optimization; locked model/loss unchanged."""
import copy, time
import n43_common as c
import run_n43_simple_models as simple
import run_n43_condition_subsets as subsets


def fast_mlp_predict(x,tr,va,y,mask,positions,indices,anchor,names,domains,k,seed):
    c.inherited.prior.seed(seed);device=c.torch.device('cuda')
    model=c.torch.nn.Sequential(c.torch.nn.Linear(x.shape[1],64),c.torch.nn.GELU(),c.torch.nn.Dropout(.1),
        c.torch.nn.Linear(64,64),c.torch.nn.GELU(),c.torch.nn.Dropout(.1),c.torch.nn.Linear(64,128)).to(device)
    c.torch.nn.init.zeros_(model[-1].weight);c.torch.nn.init.zeros_(model[-1].bias)
    initial=c.thash(model.state_dict());opt=c.torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    xx=c.torch.from_numpy(x).to(device);yy=c.torch.from_numpy((y[:,indices]-anchor[:,None]).astype(c.np.float32)).to(device)
    mm=c.torch.from_numpy(mask[:,indices].astype(c.np.float32)).to(device)
    generator=c.torch.Generator().manual_seed(seed);history=[];best=float('inf');state=None;stale=0;orders=[]
    for ep in range(1,41):
        model.train();order=c.torch.randperm(len(tr),generator=generator).numpy();losses=[]
        orders.append(c.hashlib.sha256(c.np.asarray(tr[order],c.np.int64).tobytes()).hexdigest())
        for batch in c.np.array_split(tr[order],int(c.np.ceil(len(tr)/32))):
            opt.zero_grad(set_to_none=True);pred=model(xx[batch]);w=mm[batch]
            loss=((pred-yy[batch]).square()*w).sum()/w.sum().clamp_min(1)
            assert c.torch.isfinite(loss);loss.backward();c.torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();losses.append(float(loss.detach()))
        model.eval()
        # Preserve the EXACT same forward batch as the original implementation.
        with c.torch.no_grad():q=model(xx).cpu().numpy()
        # Only interpolate the rows that the original selection metric reads.
        valfull=c.full_prediction(q[va],positions,anchor[va])
        _,score=c.metrics(valfull,y[va],mask[va],c.np.arange(len(va)),names[va],domains[va],k)
        history.append({'epoch':ep,'train_masked_mse':float(c.np.mean(losses)),'source_val_mape_percent':score})
        if score<best:best=score;state=copy.deepcopy(model.state_dict());stale=0;selected=ep
        else:stale+=1
        if stale>=10:break
    model.load_state_dict(state);model.eval()
    with c.torch.no_grad():q=model(xx).cpu().numpy()
    diag={'total_params':sum(p.numel() for p in model.parameters()),'selected_epoch':selected,
        'epochs_ran':len(history),'source_val_mape_percent':best,'initial_state_sha256':initial,
        'selected_state_sha256':c.thash(state),'train_order_sha256':orders,'state_saved':False,'history':history}
    return c.full_prediction(q,positions,anchor),diag


def equivalence_check():
    """Synthetic function-equivalence check, no experiment/validation data used."""
    c.torch.set_num_threads(4);rng=c.np.random.default_rng(43043)
    x=rng.normal(size=(80,35)).astype(c.np.float32);tr=c.np.arange(50);va=c.np.arange(50,65)
    anchor=rng.uniform(.5,1.2,80);h=c.np.arange(5000)/4999
    y=anchor[:,None]-.6*h[None,:]+rng.normal(0,.005,(80,5000));mask=c.np.ones_like(y,bool);mask[:,:25]=False
    names=c.np.array([f'synthetic_{i}' for i in range(80)]);domains=c.np.array(['a' if i%2 else 'b' for i in range(80)])
    pos=c.np.linspace(25,4999,128);qi=c.np.rint(pos).astype(int);args=(x,tr,va,y,mask,pos,qi,anchor,names,domains,25,2024)
    start=time.time();a,da=simple.mlp_predict(*args);oldtime=time.time()-start
    start=time.time();b,db=fast_mlp_predict(*args);newtime=time.time()-start
    assert da==db and c.np.array_equal(a,b),'EVALUATION_OPTIMIZATION_NOT_EQUIVALENT'
    receipt={'status':'PASS','data':'synthetic only','max_prediction_difference':float(c.np.max(c.np.abs(a-b))),
        'histories_orders_selected_state_exact_match':True,'original_seconds':oldtime,'optimized_seconds':newtime,
        'wrapper_sha256':c.sha(c.Path(__file__)),'model_loss_budget_selection_exposure_changed':False,
        'optimization':'interpolate source-val rows only, retain original all-row forward batch',
        'formal_source_data_fits_in_check':0,'checkpoint_saved':False,'lock_sha256':c.sha(c.LOCK)}
    c.jwrite(c.OUT/'EVALUATION_EFFICIENCY_CHECK.json',receipt)
    return receipt


if __name__=='__main__':
    with c.threadpool_limits(limits=1):
        receipt=equivalence_check();print(c.json.dumps(receipt),flush=True)
        subsets.mlp_predict=fast_mlp_predict
        subsets.main()
