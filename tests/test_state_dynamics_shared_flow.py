import inspect
import torch
import pytest
from scripts.state_dynamics_shared_flow.model import StateDynamicsFlow, Generator, flow, build
from scripts.mamba_flow_fair_confirmation.train import batch_losses


def sample():
    torch.manual_seed(617)
    raw = torch.randn(2, 100, 2, 150, 3)
    mask = torch.rand(2, 100, 2, 150) > .12
    mask[:, 30:33] = False
    raw[~mask] = float('nan')
    return raw, mask


@pytest.mark.parametrize('backbone', ['M', 'A'])
def test_sharing_forward_gradients_and_common_initialization(backbone):
    s = StateDynamicsFlow(backbone, True).eval()
    u = StateDynamicsFlow(backbone, False).eval()
    raw, mask = sample()
    a, b = s(raw, mask), u(raw, mask)
    torch.testing.assert_close(a['queries'], b['queries'], rtol=0, atol=0)
    assert not hasattr(s, 'generator_f')
    assert u.generator_h is not u.generator_f
    for x, y in zip(u.generator_h.parameters(), u.generator_f.parameters()):
        assert x.data_ptr() != y.data_ptr()
        assert torch.equal(x, y)
    (a['queries'].square().sum()+a['anchor'].square().sum()).backward()
    (b['queries'].square().sum()+b['anchor'].square().sum()).backward()
    for p, h, f in zip(s.generator_h.parameters(), u.generator_h.parameters(), u.generator_f.parameters()):
        torch.testing.assert_close(p.grad, h.grad+f.grad, rtol=3e-5, atol=1e-7)
    for name, p in s.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for name, p in u.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for name, value in s.state_dict().items():
        assert torch.equal(value, u.state_dict()[name]), name


def test_prefix_boundary_missingness_and_anchor_once():
    model = StateDynamicsFlow().eval()
    raw, mask = sample()
    with torch.no_grad():
        out = model(raw, mask, cutoff=40, query_records=[40, 101, 200], return_context=True)
        changed = raw.clone(); changed[:, 40:] = 1e9
        othermask = mask.clone(); othermask[:, 40:] = ~othermask[:, 40:]
        z = model(changed, othermask, cutoff=40, query_records=[40, 101, 200])
        assert torch.equal(out['queries'], z['queries'])
        assert torch.equal(out['queries'][:, 0], out['anchor'])
        constant = model(raw, mask, future_identity=True)
        torch.testing.assert_close(constant['queries'], constant['anchor'][:, None].expand(-1, 128), atol=1e-7, rtol=0)
        missing = model(torch.full_like(raw, float('nan')), torch.zeros_like(mask), return_context=True)
        assert torch.isfinite(missing['queries']).all()
        assert not missing['context']['gate'].any()
        assert (out['context']['state'].abs() <= 1+1e-6).all()
        assert (out['context']['gate'] >= 0).all() and (out['context']['gate'] <= 1).all()
        assert (out['context']['theta_h'][0] > 0).all()
        assert (out['context']['kappa'] > 0).all()
    assert list(inspect.signature(model.decoder.forward).parameters) == ['input']
    assert model.decoder[0].in_features == 16


def test_analytical_flow_semigroup_contraction_and_scan():
    torch.manual_seed(32)
    s = torch.randn(3, 16, dtype=torch.float64).tanh().requires_grad_()
    rate = torch.rand(3, 16, dtype=torch.float64)+.1
    mu = torch.randn(3, 16, dtype=torch.float64).tanh()
    theta = rate, mu
    torch.testing.assert_close(flow(flow(s, .02, theta), .03, theta), flow(s, .05, theta), atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(flow(s, 0., theta), s, atol=0, rtol=0)
    gs = torch.rand(3, 9, 16, dtype=torch.float64)*.1
    ms = torch.randn(3, 9, 16, dtype=torch.float64).tanh()
    x = s
    alpha, beta = torch.ones_like(s), torch.zeros_like(s)
    for k in range(9):
        prior = flow(x, .001, theta)
        x = prior+gs[:, k]*(ms[:, k]-prior)
        a = (1-gs[:, k])*torch.exp(-rate*.001)
        b = (1-gs[:, k])*(-torch.expm1(-rate*.001))*mu+gs[:, k]*ms[:, k]
        alpha, beta = a*alpha, a*beta+b
    other = alpha*s+beta
    torch.testing.assert_close(x, other, atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(torch.autograd.grad(x.sum(), s, retain_graph=True)[0],
        torch.autograd.grad(other.sum(), s)[0], atol=1e-14, rtol=1e-14)
    assert (alpha.abs() <= 1).all() and (x.abs() <= 1).all()


def test_query_batch_independence_and_real_dynamics_path():
    net = StateDynamicsFlow().eval(); raw, mask = sample()
    with torch.no_grad():
        together = net(raw, mask, query_records=[101, 500, 1000])['queries']
        each = torch.cat([net(raw, mask, query_records=[q])['queries'] for q in [101, 500, 1000]], 1)
        torch.testing.assert_close(together, each, atol=1e-7, rtol=1e-6)
        context = net(raw, mask, return_context=True)['context']
        th = context['theta_h']; tf = (th[0]*2, th[1]+.1)
        changed = net(raw, mask, theta_override=(th, tf))['queries']
        assert (changed-net(raw, mask)['queries']).abs().max() > 1e-6
        assert (net(raw*0, mask)['queries']-net(raw, mask)['queries']).abs().max() > 1e-6


def test_loss_scale_nan_safety_and_microbatch_denominators():
    q = torch.randn(4, 128, requires_grad=True); a = torch.randn(4, requires_grad=True)
    mask = torch.rand(4, 128) > .3; am = torch.tensor([True, False, True, False])
    y = torch.randn(4, 128); y[~mask] = float('nan')
    ay = torch.tensor([1., float('nan'), 2., float('nan')])
    full = batch_losses(dict(queries=q, anchor=a), y, mask, ay, am, mask.sum(), am.sum())[0]
    pieces = sum(batch_losses(dict(queries=q[i:i+1], anchor=a[i:i+1]), y[i:i+1], mask[i:i+1], ay[i:i+1], am[i:i+1], mask.sum(), am.sum())[0] for i in range(4))
    torch.testing.assert_close(full, pieces)
    full.backward(); assert torch.isfinite(q.grad).all() and torch.isfinite(a.grad).all()
    torch.testing.assert_close(torch.tensor(.02/.2).square(), torch.tensor(.01))


@pytest.mark.parametrize('arm', ['A-GLOBAL','A-FIXEDGAIN','D-R8','D-R64','T-MULTI-S','T-MULTI-U'])
def test_registered_conditional_variants(arm):
    net, meta = build(arm, 42, 'M'); raw, mask = sample()
    out = net(raw[:1], mask[:1]); out['queries'].square().sum().backward()
    for name,p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    assert meta['parameters'] == meta['active_parameters']


def test_generator_initial_range_and_comparable_counts():
    g = Generator(16)
    rate, mu = g(torch.zeros(2,16))
    torch.testing.assert_close(rate[0],torch.logspace(math_log10(.3),math_log10(30.),16),atol=2e-6,rtol=1e-6)
    counts = {}
    for b in ['M','A']:
        s,_=build('C-'+b+'S',42);u,_=build('C-'+b+'U',42)
        assert sum(p.numel() for p in u.parameters())-sum(p.numel() for p in s.parameters()) == sum(p.numel() for p in g.parameters())
        counts[b]=sum(p.numel() for p in s.condition_blocks[0].parameters())
    assert counts == {'M':28216,'A':28312}


def math_log10(x):
    import math
    return math.log10(x)


def test_exact_optimizer_transaction_recovery_without_new_forward():
    from copy import deepcopy
    from scripts.state_dynamics_shared_flow.train import materialize
    from scripts.signal_only_4lodo_epo.train import rng_state
    from scripts.mamba_flow_fair_confirmation.journal import pack_gradients
    torch.manual_seed(34)
    original=torch.nn.Linear(3,2);replica=deepcopy(original)
    a=torch.optim.AdamW(original.parameters(),lr=3e-4,weight_decay=.01)
    b=torch.optim.AdamW(replica.parameters(),lr=3e-4,weight_decay=.01)
    scale=torch.amp.GradScaler('cuda',enabled=False)
    for step in range(3):
        a.zero_grad(set_to_none=True)
        original(torch.randn(4,3)).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(original.parameters(),1.)
        payload=dict(gradients=pack_gradients(original),
            finite=True,scaler_after={},rng_after_forward=rng_state(),next_state=dict(attempt=step+1))
        a.step()
        state=materialize(replica,b,scale,payload)
        assert state['attempt']==step+1
        for p,q in zip(original.parameters(),replica.parameters()):assert torch.equal(p,q)
        for x,y in zip(a.state.values(),b.state.values()):
            for key in x: assert torch.equal(x[key],y[key]) if torch.is_tensor(x[key]) else x[key]==y[key]


def test_unsupported_metadata_rejected_and_zero_anchor_loss():
    net=StateDynamicsFlow().eval();raw,mask=sample()
    with pytest.raises(TypeError):net(raw,mask,soh100=torch.ones(2))
    q=torch.ones(2,128,requires_grad=True);a=torch.ones(2,requires_grad=True)
    y=torch.ones_like(q);m=torch.ones_like(q,dtype=torch.bool)
    am=torch.zeros(2,dtype=torch.bool);ay=torch.full((2,),float('nan'))
    loss=batch_losses(dict(queries=q,anchor=a),y,m,ay,am,256,0)[0]
    loss.backward();assert torch.isfinite(a.grad).all() and not a.grad.any()


def test_source_only_gate_and_exact_tie_break(tmp_path,monkeypatch):
    from scripts.state_dynamics_shared_flow import common as c,gates
    monkeypatch.setattr(c,'PUBLIC',tmp_path/'public')
    monkeypatch.setattr(c,'PRIVATE',tmp_path/'private')
    monkeypatch.setattr(c,'REPORT',tmp_path/'report')
    c.write(c.PUBLIC/'P0_ACCEPTANCE.json',dict(status='PASS'))
    c.write(c.REPORT/'EXPERIMENT_LOCK.json',dict(initializations={
        'C-MS/42':dict(active_parameters=100),'C-AS/42':dict(active_parameters=101)}))
    reuses={f:dict(source_validation={'full':dict(MAPE=2.,MAE=.02)}) for f in c.FOLDS}
    c.write(c.PUBLIC/'C0_REUSE_AUTHENTICATION.json',reuses)
    for f in c.FOLDS:
        for seed in [42,3407]:
            for arm in c.ARMS:
                n=f'P1_{f}_{arm}_seed{seed}'
                value=dict(MAPE=2.5,MAE=.025) if arm.endswith('U') else dict(MAPE=2.,MAE=.02)
                c.write(c.PUBLIC/'fits'/(n+'.json'),dict(source_validation={'full':value}))
                rows=[dict(window=w,battery_id=i,domain='synthetic',MAE=value['MAE'])
                    for w in ['near','far1000'] for i in ['fake_1','fake_2']]
                c.write(c.PRIVATE/'fits'/n/'source_cells.json',rows)
    result=gates.decide();assert result['status']=='TRIGGERED' and result['selected_backbone']=='M'
    for f in c.FOLDS:
        for arm in ['C-MS','C-AS']:
            n=f'P1_{f}_{arm}_seed3407'
            c.write(c.PUBLIC/'fits'/(n+'.json'),dict(source_validation={'full':dict(MAPE=3.,MAE=.03)}))
    result=gates.decide();assert result['status']=='NOT_TRIGGERED'
    assert result['new_target_results_read'] is False
