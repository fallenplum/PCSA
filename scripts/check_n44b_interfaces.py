"""Real source-train forward/auxiliary equivalence and zero-start checks."""
import n44b_common as c

def main():
    c.torch.set_num_threads(4);device=c.torch.device('cuda')
    task=c.json.loads((c.ROOT/'configs/N41_MECHANISM_LOCK.json').read_text())['tasks'][0]
    sets,*_=c.get_data(task);b=c.bdev(next(iter(c.DataLoader(sets['train'],batch_size=3))),device)
    rows=[]
    for seed in (42,2024,3407):
        model,initial=c.build('M0',seed,device);n=model.native
        args=dict(cycle_curve_data=b['curves'][:,:,:3],curve_attn_mask=b['cycle_mask'],
          aging_condition_embedding=c.torch.zeros(3,1,1024,device=device),soc_input=b['curves'][:,:,3],
          soh_input=b['physical'][:,:,:1],cycle_level_features=b['physical'][:,:,1:],
          soh_trajectory=b['target'],trajectory_mask=b['target_mask'],life_labels=c.torch.zeros(3,device=device))
        model.eval()
        with c.torch.no_grad():
            reference=n(**args).float()+b['anchor_soh'][:,None]
            pred,_=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'])
            diff=float((pred-reference).abs().max());assert diff==0
        for cell in ('C0','C1','C2'):
            other,otherinit=c.build(cell,seed,device);other.eval();assert otherinit==initial
            with c.torch.no_grad():q,_=other(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'])
            delta=float((q-reference).abs().max());assert delta<2e-5
            rows.append({'seed':seed,'cell':cell,'native_forecast_max_difference':diff,
                'zero_start_max_difference':delta,'total_params':sum(p.numel() for p in other.parameters())})
            del other
        model.train();c.torch.manual_seed(991)
        with c.torch.no_grad(),c.torch.autocast('cuda',dtype=c.torch.float16):r=n(**args)
        c.torch.manual_seed(991)
        with c.torch.no_grad(),c.torch.autocast('cuda',dtype=c.torch.float16):p,a=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'],b['target'],b['target_mask'])
        assert float((p-(r[0].float()+b['anchor_soh'][:,None])).abs().max())==0
        assert abs(float(a['recovery']-r[1]))<1e-6 and abs(float(a['alignment']-r[3]))<1e-6
        del model
    assert len({x['total_params'] for x in rows})==1
    c.jwrite(c.OUT/'INTERFACE_CHECK.json',{'status':'PASS','rows':rows,'input_scope':'first3 source-train batteries only',
        'native_auxiliary_equivalence':True,'life_loss_omitted_because_official_weight_zero':True,
        'native_forecast_shape':[3,5000],'native_soc_patches':30,'no_training':True})
    print(c.json.dumps({'status':'PASS','checks':len(rows),'new_model_params':rows[0]['total_params']}))

if __name__=='__main__':main()
