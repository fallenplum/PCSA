"""One necessary real-input initialization and attention-algebra check."""
import n44_common as c

def main():
    c.torch.set_num_threads(4);device=c.torch.device('cuda')
    parent=c.json.loads((c.ROOT/'configs/N41_MECHANISM_LOCK.json').read_text())
    sets,*_=c.get_data(parent['tasks'][0])
    batch=c.bdev(next(iter(c.DataLoader(sets['train'],batch_size=3,shuffle=False))),device)
    records=[]
    for seed in (42,2024,3407):
        baseline,_,_=c.build('C0',seed,device);baseline.eval()
        with c.torch.no_grad():reference=baseline(batch['curves'],batch['physical'],batch['cycle_mask'],batch['anchor_soh'])[0]
        for cell in list(c.LABELS)[2:]:
            model,_,_=c.build(cell,seed,device);model.eval()
            with c.torch.no_grad():
                pred=model(batch['curves'],batch['physical'],batch['cycle_mask'],batch['anchor_soh'])[0]
                delta=float((pred-reference).abs().max());assert delta==0,(cell,delta)
                module=model.base.history_blocks[0].attn
                x=model.base.history_blocks[0].norm1(model.base.cycle_encoder(batch['curves'],batch['physical'])+model.base.position)
                _,a,b,mix=module.components(x,~batch['cycle_mask'].bool())
                expected=1. if cell=='C2' else .5 if cell=='C3' else 0.
                error=float((mix.sum(-1)-expected).abs().max());assert error<1e-5
                # With fixed maps, constant value offsets are removed iff row mass is zero.
                const=c.torch.ones(3,8,100,16,device=device)
                response=float((mix@const-expected).abs().max());assert response<1e-5
            baseline.train();model.train()
            with c.torch.no_grad(),c.torch.autocast(device_type='cuda',dtype=c.torch.float16):
                c.torch.manual_seed(991)
                ref_train=baseline(batch['curves'],batch['physical'],batch['cycle_mask'],batch['anchor_soh'])[0]
                c.torch.manual_seed(991)
                pred_train=model(batch['curves'],batch['physical'],batch['cycle_mask'],batch['anchor_soh'])[0]
                train_delta=float((ref_train-pred_train).abs().max());assert train_delta==0
                _,_,_,amp_mix=module.components(x,~batch['cycle_mask'].bool())
                assert amp_mix.dtype==c.torch.float32
            baseline.eval()
            records.append({'seed':seed,'cell':cell,'total_params':sum(p.numel() for p in model.parameters()),
                'initial_prediction_max_difference':delta,'row_mass_expected':expected,
                'row_mass_max_error':error,'constant_value_response_error':response,
                'train_amp_prediction_max_difference':train_delta,'attention_map_dtype_under_amp':str(amp_mix.dtype)})
            del model
        del baseline
    assert len({r['total_params'] for r in records})==1
    c.jwrite(c.OUT/'STRUCTURE_CHECK.json',{'status':'PASS','rows':records,
        'input_scope':'first3 source-train batteries only','no_training':True,
        'claim_limit':'fixed attention maps; no invariance of the entire network to raw input offsets'})
    print(c.json.dumps({'status':'PASS','rows':len(records),'matched_params':records[0]['total_params']}))

if __name__=='__main__':main()
