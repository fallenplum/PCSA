"""Numerical contracts on one SOURCE-TRAIN prefix batch, no target scoring."""
import n42_common as c


def main():
    c.torch.set_num_threads(4)
    lock=c.json.loads(c.LOCK.read_text());task=lock['tasks'][0];device=c.torch.device('cuda')
    c.CURRENT['cell']='B2'
    sets,*_=c.get_data(task)
    raw=next(iter(c.DataLoader(sets['train'],batch_size=4,shuffle=False)))
    b=c.bdev(raw,device)
    baseline,initial,common=c.old.build('E5',2024,device);baseline.eval()
    with c.torch.no_grad():
        ref,_=baseline(b['curves'],b['physical'][:,:,:3],b['cycle_mask'],b['anchor_soh'])
    basehash=c.thash(baseline.base.state_dict());rows=[];expected_adapter=None
    for cell in ['B2','B3','B4','B5','B6','B7']:
        model,i,h=c.build(cell,2024,device);model.eval()
        assert (i,h)==(initial,common) and c.thash(model.base.state_dict())==basehash
        with c.torch.no_grad():
            pred,rep=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'])
        diff=float((pred-ref).abs().max());assert diff==0, ('BASELINE_START_DIFF',cell,diff)
        if cell!='B7':
            ah=c.thash(model.adapter.state_dict())
            if expected_adapter is None:expected_adapter=ah
            assert ah==expected_adapter
        row={'cell':cell,'initial_prediction_max_difference':diff,
            'exact_A8_state_preserved':True,'total_params':sum(p.numel() for p in model.parameters()),
            'requires_grad_params':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'frozen_params':sum(p.numel() for p in model.parameters() if not p.requires_grad),
            'cycle_token_shape':[4,100,128],'descriptor_shape':list(rep['descriptor'].shape),
            'adapter_input_shape':[4,100,106],'forecast_query_shape':list(pred.shape)}
        if cell=='B4':
            g=model.transport;enc=model.condition_encoder
            rr=rep['descriptor'][:,:5].mean(1,keepdim=True)
            cc=b['physical'][:,:,3:9]
            a,d,e=enc(cc[:,:1]),enc(cc[:,20:21]),enc(cc[:,60:61])
            with c.torch.no_grad():
                ta,td,te=[g.potential(rr,v) for v in [a,d,e]]
                cocycle=float(((td-ta)+(te-td)-(te-ta)).abs().max())
                shift=(te-ta).abs();bounded=bool((shift<=2*g.rho+1e-6).all())
            row.update(potential_cocycle_max_error=cocycle,bounded_shift=bounded)
            assert cocycle<1e-6 and bounded
        rows.append(row);del model
    c.jwrite(c.OUT/'ARCHITECTURE_CHECK.json',{'status':'PASS','scope':'first4 source-train prefix inputs only',
        'validation_or_inner_metrics_computed':False,'lock_sha256':c.sha(c.LOCK),
        'A8_total_params':sum(p.numel() for p in baseline.parameters()),'models':rows})
    print(c.json.dumps(rows))


if __name__=='__main__':main()
