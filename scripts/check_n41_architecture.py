"""Required numerical checks of zero start, shared backbone and capacity."""
from n41_common import *


def main():
    torch.set_num_threads(4)
    device = torch.device('cuda')
    task = json.loads((ROOT/'configs/N40_E3_CONFIRMATION_LOCK.json').read_text())['tasks'][0]
    sets, _, _, _ = get_data(task)
    b = bdev(next(iter(DataLoader(sets['train'],batch_size=2))),device)
    checks = []
    for seed in (42,2024,3407):
        ref, initial, shared = build('A0',seed,device)
        ref.eval()
        with torch.no_grad():
            expected, _ = ref(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'])
        for cell in LABELS:
            model, init, sh = build(cell,seed,device)
            assert init == initial and sh == shared
            model.eval()
            with torch.no_grad():
                pred,_ = model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'])
            error = float((pred-expected).abs().max())
            assert error == 0,(cell,seed,error)
            count = sum(p.numel() for p in model.base.direct_head.parameters())
            checks.append({'cell':cell,'seed':seed,'decoder_params':count,
                           'total_params':sum(p.numel() for p in model.parameters()),
                           'exact_shared_backbone':True,'initial_max_absolute_difference':error})
    refcount = next(r['decoder_params'] for r in checks if r['cell']=='A1')
    for row in checks:
        if row['cell'] in ('A4','A5','A6','A7','A8','A9'):
            row['relative_decoder_capacity_difference'] = abs(row['decoder_params']-refcount)/refcount
            assert row['relative_decoder_capacity_difference'] < .005
    # MHA has cross-node edges; the equal-count replacement has exactly none.
    import copy
    from src.models.n39_joint_decoder.model import FutureInteractionBlock
    from src.models.n41_mechanism import PointwiseQKV
    torch.manual_seed(41041)
    original = FutureInteractionBlock().to(device).eval()
    control = copy.deepcopy(original)
    control.attention = PointwiseQKV(original.attention)
    x = torch.randn(2,128,96,device=device)
    changed = x.clone();changed[:,64] += torch.linspace(-.01,.01,96,device=device)
    with torch.no_grad():
        keep = torch.arange(128,device=device)!=64
        joint_response = float((original(changed)[:,keep]-original(x)[:,keep]).abs().max())
        point_response = float((control(changed)[:,keep]-control(x)[:,keep]).abs().max())
    assert joint_response>0 and point_response==0
    out = {'status':'PASS','actual_source_train_prefix_shapes':{k:list(b[k].shape) for k in ['curves','physical','cycle_mask','anchor_soh']},
           'rows':checks,'future_node_intervention':{'MHA_other_node_max_response':joint_response,
           'pointwise_other_node_max_response':point_response},'inference_mode':'fp32 eval',
           'claim_limit':'zero-start prediction identity; not training-path or risk preservation'}
    jwrite(OUT/'ARCHITECTURE_CHECK.json',out)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
