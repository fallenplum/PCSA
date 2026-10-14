"""Append prefix conditions; preserve all inherited forecasting contracts."""
from n40_common import *
import n40_common as old
import copy, csv, time
from src.models.n42_crdf import (
    ConditionEncoder, ReferenceTransport, UnconditionalReference, CRDFModel, descriptors)

OUT = ROOT / 'results/n42'
LOCK = ROOT / 'configs/N42_CRDF_LOCK.json'
FEATURES = ROOT / '.cache/n42_inputs/prefix_operating_features.npz'
LABELS = {'B0':'SADT', 'B1':'N41 A8', 'B2':'A8 + direct conditions',
          'B3':'A8 + ordinary difference + conditions', 'B4':'A8 + CRDF',
          'B5':'A8 + unconditional reference', 'B6':'A8 + mismatched conditions',
          'B7':'A8 + matched ordinary input MLP'}
CURRENT = {}
FEATURE_CACHE = None


def feature_table():
    global FEATURE_CACHE
    if FEATURE_CACHE is None:
        lock = json.loads(LOCK.read_text())
        assert sha(FEATURES) == lock['features']['sha256']
        with np.load(FEATURES, allow_pickle=False) as f:
            rate = np.log1p(np.stack([f['current_mean_abs_C_rate'], f['current_p95_abs_C_rate']], -1))
            duration = np.log(np.maximum(f['cycle_duration_seconds'], 1.))[:, :, None]
            tv = f['temperature_valid'].astype(bool)
            tm = np.where(tv, f['temperature_mean_C'], np.nan)[:, :, None]
            ts = np.where(tv, np.log1p(np.maximum(f['temperature_std_C'], 0)), np.nan)[:, :, None]
            c = np.concatenate([rate, duration, tm, ts, tv[:, :, None]], -1).astype(np.float32)
            assert np.isfinite(c[:, :, :3]).all()
            FEATURE_CACHE = {str(b): v for b, v in zip(f['file_name'], c)}
    return FEATURE_CACHE


class ConditionDataset(torch.utils.data.Dataset):
    def __init__(self, original, normalized, mismatch=False):
        self.original, self.normalized, self.mismatch = original, normalized, mismatch

    def __len__(self):
        return len(self.original)

    def __getitem__(self, i):
        r = self.original[i]
        c = self.normalized[r['battery_id']]
        if self.mismatch:
            digest = hashlib.sha256(('N42 within-battery|' + r['battery_id']).encode()).digest()
            perm = np.random.default_rng(int.from_bytes(digest[:8], 'little')).permutation(95) + 5
            c = torch.cat([c[:5], c[torch.as_tensor(perm)]], 0)
        r['physical'] = torch.cat([r['physical'], c], -1)
        return r


def condition_stats(sets):
    table = feature_table()
    train_ids = [r['battery_id'] for r in sets['train'].rows]
    x = np.concatenate([table[i] for i in train_ids])
    mean = np.nanmean(x[:, :5], 0)
    std = np.nanstd(x[:, :5], 0)
    # Training domains with no temperature get a constant zero representation.
    mean = np.nan_to_num(mean); std = np.nan_to_num(std, nan=1.)
    std = np.maximum(std, 1e-6)
    stats = {'mean':mean.tolist(),'std':std.tolist(),'channels':[
        'log1p_mean_abs_C_rate','log1p_p95_abs_C_rate','log_duration_seconds',
        'observed_temperature_mean_C','log1p_temperature_std_C','temperature_available'],
        'fit_scope':'source-train prefix cycles 1:100 only', 'train_ids':sorted(train_ids),
        'train_ids_sha256':hashlib.sha256('\n'.join(sorted(train_ids)).encode()).hexdigest()}
    normalized = {}
    for dataset in sets.values():
        for row in dataset.rows:
            bid = row['battery_id']
            v = table[bid].copy()
            v[:, :5] = (np.where(np.isfinite(v[:, :5]), v[:, :5], mean) - mean) / std
            # No held-out clipping thresholds or fitted target moments.
            assert np.isfinite(v).all(), bid
            normalized[bid] = torch.from_numpy(v)
    return stats, normalized


def pretrain_reference(task, sets, normalized, stats, device):
    name = taskname(task)
    state_path = ROOT / '.cache/n42_reference' / name / 'reference.pt'
    receipt_path = OUT / 'reference_pretraining' / name / 'manifest.json'
    expected = sha(LOCK)
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        assert receipt['lock_sha256'] == expected and receipt['status'] == 'COMPLETE'
        assert sha(state_path) == receipt['checkpoint_sha256']
        for f, h in receipt['artifact_sha256'].items():
            assert sha(receipt_path.parent/f) == h
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        return state, receipt
    rng, crng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    try:
        rows = sets['train'].rows
        u = torch.stack([descriptors(r['curves'][None])[0, :10] for r in rows])
        c = torch.stack([normalized[r['battery_id']][:10] for r in rows])
        r, cref, y = u[:, :5].mean(1, keepdim=True), c[:, :5].mean(1, keepdim=True), u[:, 5:10]
        rho = ((y-r).flatten(0,1).std(0, unbiased=False).clamp_min(.02) * 3)
        torch.manual_seed(424242)
        encoder = ConditionEncoder().to(device)
        transport = ReferenceTransport(rho).to(device)
        control = UnconditionalReference(rho).to(device)
        conditional = torch.nn.ModuleList([encoder, transport])
        optim = torch.optim.AdamW(conditional.parameters(), lr=1e-3, weight_decay=1e-3)
        unoptim = torch.optim.AdamW(control.parameters(), lr=1e-3, weight_decay=1e-3)
        generator = torch.Generator().manual_seed(424242)
        inputs = [v.to(device) for v in [r, c[:, 5:10], cref, y]]
        history = []; start = time.time()
        for epoch in range(1, 13):
            order = torch.randperm(len(rows), generator=generator)
            closs, uloss = [], []
            for ix in order.split(32):
                rr, cc, cr, yy = [v[ix] for v in inputs]
                optim.zero_grad(set_to_none=True)
                pred = transport(rr, cc, cr, encoder)
                loss = (pred-yy).square().mean()
                assert torch.isfinite(loss)
                loss.backward(); optim.step(); closs.append(float(loss.detach()))
                unoptim.zero_grad(set_to_none=True)
                up = control(rr).expand_as(yy)
                ul = (up-yy).square().mean()
                ul.backward(); unoptim.step(); uloss.append(float(ul.detach()))
            history.append({'epoch':epoch,'conditional_reconstruction_mse':float(np.mean(closs)),
                            'unconditional_reconstruction_mse':float(np.mean(uloss)),
                            'order_sha256':hashlib.sha256(order.numpy().tobytes()).hexdigest()})
        with torch.no_grad():
            rr, cc, cr, yy = inputs
            baseline = (rr-yy).square().mean()
            pred = transport(rr, cc, cr, encoder)
            identity = transport(rr, cr, cr, encoder)
            identity_error = float((identity-rr).abs().max())
            assert identity_error < 1e-6
            metrics = {'ordinary_reference_mse':float(baseline),
                'conditional_reference_mse':float((pred-yy).square().mean()),
                'unconditional_reference_mse':float((control(rr)-yy).square().mean()),
                'identity_max_error':identity_error,
                'conditional_reference_displacement_mean':float((pred-rr).abs().mean()),
                'condition_change_mean':float((cc-cr).abs().mean()),
                'rho':rho.tolist(), 'early_health_constancy':'assumed, not guaranteed'}
        state = {'encoder':{k:v.detach().cpu() for k,v in encoder.state_dict().items()},
                 'conditional':{k:v.detach().cpu() for k,v in transport.state_dict().items()},
                 'unconditional':{k:v.detach().cpu() for k,v in control.state_dict().items()},
                 'lock_sha256':expected}
        state_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, state_path)
        cwrite(receipt_path.parent/'training_history.csv', history)
        jwrite(receipt_path.parent/'condition_normalization.json', stats)
        jwrite(receipt_path.parent/'reference_fit_metrics.json', metrics)
        receipt = {'status':'COMPLETE','lock_sha256':expected,'epochs':12,
            'checkpoint_path':state_path.relative_to(ROOT).as_posix(),'checkpoint_sha256':sha(state_path),
            'state_hash':thash({**{'e.'+k:v for k,v in state['encoder'].items()},
                                **{'g.'+k:v for k,v in state['conditional'].items()}}),
            'train_batteries':len(rows),'validation_access':False,'target_label_access':False,
            'reference_cycles':'1:5 mean','fit_target_cycles':'6:10',
            'fixed_epoch_checkpoint':12,'selection':'none','wall_seconds':time.time()-start,
            'artifact_sha256':{p.name:sha(p) for p in receipt_path.parent.iterdir() if p.is_file() and p != receipt_path}}
        jwrite(receipt_path, receipt)
        return state, receipt
    finally:
        torch.set_rng_state(rng); torch.cuda.set_rng_state_all(crng)


def get_data(task):
    base_sets, audit, corpus_hash, main_stats = old.get_data(task)
    key = taskname(task)
    if CURRENT.get('key') != key:
        cell = CURRENT['cell']
        stats, normalized = condition_stats(base_sets)
        state, receipt = pretrain_reference(task, base_sets, normalized, stats, torch.device('cuda'))
        CURRENT.clear(); CURRENT.update(key=key, cell=cell, normalized=normalized, state=state, receipt=receipt)
    cell = CURRENT['cell']
    sets = {k:ConditionDataset(v, CURRENT['normalized'], mismatch=cell=='B6') for k,v in base_sets.items()}
    return sets, audit, corpus_hash, main_stats


def build(cell, seed, device):
    if cell in ('B0','B1'):
        return old.build('E0' if cell=='B0' else 'E5', seed, device)
    baseline, initial, common = old.build('E5', seed, device)
    rng, crng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    torch.manual_seed(seed + 4200)
    state = CURRENT['state']
    encoder = ConditionEncoder(); encoder.load_state_dict(state['encoder'])
    transport = None
    if cell in ('B4','B5','B6'):
        kind = UnconditionalReference if cell=='B5' else ReferenceTransport
        data = state['unconditional' if cell=='B5' else 'conditional']
        transport = kind(data['rho']); transport.load_state_dict(data)
    torch.manual_seed(seed + 4201)
    model = CRDFModel(baseline.base, cell, encoder, transport).to(device)
    torch.set_rng_state(rng); torch.cuda.set_rng_state_all(crng)
    return model, initial, common


def diagnostics(model, loader, device):
    model.eval(); values = []; permutations = []
    with torch.no_grad():
        for raw in loader:
            b = bdev(raw, device)
            _, rep = model(b['curves'], b['physical'], b['cycle_mask'], b['anchor_soh'])
            u, matched = rep['descriptor'], rep['matched_reference']
            simple = u[:, :5].mean(1, keepdim=True)
            values.append([float((u-matched).abs().mean()),float((matched-simple).abs().mean()),
                           float(rep['input_token_correction'].abs().mean())])
            if model.cell=='B6':
                correct = torch.stack([CURRENT['normalized'][bid] for bid in raw['battery_id']]).to(device)
                permutations.append(float((correct-b['physical'][:,:,3:9]).abs().mean()))
    frozen = [p for name,p in model.named_parameters() if name.startswith(('transport.','condition_encoder.'))]
    assert all(not p.requires_grad and p.grad is None for p in frozen)
    return {'scope':'all source-validation prefix features, selected checkpoint',
        'used_for_selection':False,'mean_abs_residual_descriptor':float(np.mean(values,0)[0]),
        'mean_abs_reference_shift':float(np.mean(values,0)[1]),
        'mean_abs_input_token_correction':float(np.mean(values,0)[2]),
        'condition_permutation_mean_change':float(np.mean(permutations)) if permutations else None,
        'frozen_reference_gradient':True,'total_parameters':sum(p.numel() for p in model.parameters()),
        'requires_grad_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'frozen_parameters':sum(p.numel() for p in model.parameters() if not p.requires_grad),
        'reference_checkpoint_sha256':CURRENT['receipt']['checkpoint_sha256']}
