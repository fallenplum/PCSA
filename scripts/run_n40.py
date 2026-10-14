"""Direct forecasting fits; no probe prerequisite or physics gate."""
from n40_common import *
import argparse, time, math, traceback
from torch import nn


def fit(task, cell, s, device, stage, lock):
    run = OUT / stage / cell / taskname(task) / f'seed{s}'
    mp = run / 'manifest.json'
    expected = sha(LOCK)
    if mp.exists():
        old = json.loads(mp.read_text())
        assert old['lock_sha256'] == expected
        if old['status'] == 'COMPLETE':
            for p, h in old['artifact_sha256'].items():
                assert sha(run / p) == h
            return old['summary_row']
        if old.get('inner_assessment_count', 0):
            raise RuntimeError('INTERRUPTED_AFTER_INNER_ASSESSMENT')
    sets, audit, corpus_sha, stats = get_data(task)
    contract = lock['source_contracts'].get(taskname(task))
    if contract is not None:
        assert audit == contract['split_audit'] and corpus_sha == contract['corpus_sha256']
        assert metrics_prior.shash(stats) == contract['stats_sha256']
    model, initial, common = build(cell, s, device)
    generator = torch.Generator().manual_seed(s)
    loaders = {k: DataLoader(v, batch_size=32, shuffle=k == 'train', num_workers=0,
        pin_memory=device.type == 'cuda', generator=generator if k == 'train' else None)
        for k, v in sets.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    start = time.time()
    manifest = {'status': 'RUNNING', 'cell': cell, 'task': task, 'seed': s,
        'lock_sha256': expected, 'base_initial_hash': initial, 'shared_encoder_history_hash': common,
        'full_initial_hash': thash(model.state_dict()), 'split_audit': audit,
        'corpus_sha256': corpus_sha, 'stats_sha256': metrics_prior.shash(stats),
        'training_contract': lock['training'], 'inner_assessment_count': 0,
        'started_at': start, 'source_code_sha256': lock['source_code_sha256']}
    jwrite(mp, manifest)
    qi = torch.as_tensor(prior.n6.QUERY_INDICES, dtype=torch.long, device=device)
    best = math.inf
    state = None
    bestep = stale = 0
    history, orders = [], []
    active, nonzero = set(), set()
    gradrows = []
    resume = ROOT / '.cache/n40_resume' / stage / cell / taskname(task) / f'seed{s}.pt'
    first, priorseconds = 1, 0
    if resume.exists():
        save = torch.load(resume, map_location='cpu', weights_only=False)
        assert save['lock_sha256'] == expected
        model.load_state_dict(save['model']); opt.load_state_dict(save['optimizer'])
        scaler.load_state_dict(save['scaler'])
        for v in opt.state.values():
            for k, t in v.items():
                if torch.is_tensor(t):
                    v[k] = t.to(device)
        state, best, bestep, stale = save['best_state'], save['best'], save['bestep'], save['stale']
        history, orders, gradrows = save['history'], save['orders'], save['gradrows']
        active, nonzero = set(save['active']), set(save['nonzero'])
        first, priorseconds = save['epoch'] + 1, save['wall_seconds']
        generator.set_state(save['loader_rng']); torch.set_rng_state(save['torch_rng'])
        np.random.set_state(save['numpy_rng']); random.setstate(save['python_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(save['cuda_rng'])
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for ep in range(first, 41):
            if stale >= 10:
                break
            model.train(); losses, order = [], []; et = time.time()
            for raw in loaders['train']:
                b = bdev(raw, device)
                order.extend(raw['source_index'].tolist()); opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                    pred, _ = model(b['curves'], b['physical'], b['cycle_mask'], b['anchor_soh'])
                tq, mq = prior.n1a.query_targets(b['target'], b['target_mask'], qi)
                w = mq.float()
                loss = ((pred.float() - tq.float()).square() * w).sum() / w.sum().clamp_min(1)
                if not torch.isfinite(loss):
                    raise RuntimeError('NONFINITE_LOSS')
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                if ep <= 3:
                    norms = {}
                    for name, p in model.named_parameters():
                        if p.grad is not None:
                            active.add(name)
                            if p.grad.abs().sum() > 0:
                                nonzero.add(name)
                            prefix = 'encoder' if name.startswith('base.cycle_encoder') else 'history' if name.startswith('base.history') else 'decoder' if name.startswith('base.direct_head') else 'position_or_unused'
                            norms.setdefault(prefix, []).append(float(p.grad.detach().float().square().sum()))
                    gradrows.extend({'epoch': ep, 'batch': len(losses), 'module': k,
                                     'gradient_l2': float(np.sqrt(sum(v)))} for k, v in norms.items())
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(opt); scaler.update(); losses.append(float(loss.detach()))
            orders.append({'epoch': ep, 'source_order_sha256': hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest(), 'sample_count': len(order)})
            _, vm = evaluate(model, loaders['val'], device)
            value = vm['dataset_macro_mape_percent']
            history.append({'epoch': ep, 'prediction_loss': float(np.mean(losses)),
                            'source_val_mape_percent': value, 'epoch_seconds': time.time() - et})
            cwrite(run / 'training_history.csv', history); cwrite(run / 'training_order_hashes.csv', orders)
            if value < best:
                best, bestep, stale = value, ep, 0
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            resume.parent.mkdir(parents=True, exist_ok=True)
            temp = resume.with_suffix('.tmp')
            torch.save({'lock_sha256': expected, 'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'optimizer': opt.state_dict(), 'scaler': scaler.state_dict(), 'best_state': state,
                'best': best, 'bestep': bestep, 'stale': stale, 'history': history, 'orders': orders,
                'active': sorted(active), 'nonzero': sorted(nonzero), 'gradrows': gradrows,
                'epoch': ep, 'wall_seconds': priorseconds + time.time() - start,
                'loader_rng': generator.get_state(), 'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                'numpy_rng': np.random.get_state(), 'python_rng': random.getstate()}, temp)
            temp.replace(resume)
            if ep == 1 or ep % 10 == 0:
                print(json.dumps({'stage': stage, 'cell': cell, 'task': taskname(task), 'seed': s,
                                  'epoch': ep, 'source_val': value, 'epoch_seconds': history[-1]['epoch_seconds']}), flush=True)
        if state is None:
            raise RuntimeError('NO_SELECTED_CHECKPOINT')
        model.load_state_dict(state)
        vr, vm = evaluate(model, loaders['val'], device, include_horizons=True)
        checkpoint = ROOT / '.cache/n40_states' / stage / cell / taskname(task) / f'seed{s}.pt'
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'state_dict': state, 'stats': stats, 'lock_sha256': expected,
                    'selected_state_hash': thash(state)}, checkpoint)
        manifest.update(inner_assessment_count=1, checkpoint_path=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=sha(checkpoint))
        jwrite(mp, manifest)
        ir, im = evaluate(model, loaders['inner'], device, include_horizons=True)
        jwrite(run / 'selected_decoder_diagnostics.json', decoder_diagnostics(model, loaders['val'], device))
        row = {'cell': cell, 'task': taskname(task), 'inner_domain': task['inner_holdout'], 'seed': s, 'status': 'COMPLETE',
            'inner_holdout_mape_percent': im['dataset_macro_mape_percent'],
            'source_val_mape_percent': vm['dataset_macro_mape_percent'],
            'best_epoch': bestep, 'epochs_ran': len(history),
            'total_params': sum(p.numel() for p in model.parameters()),
            'active_params': sum(p.numel() for k, p in model.named_parameters() if k in active),
            'nonzero_gradient_params': sum(p.numel() for k, p in model.named_parameters() if k in nonzero),
            'encoder_params': sum(p.numel() for p in model.base.cycle_encoder.parameters()),
            'decoder_params': sum(p.numel() for p in model.base.direct_head.parameters()),
            'wall_time_seconds': priorseconds + time.time() - start,
            'peak_vram_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
            'inner_battery_count': im['battery_count'], 'selected_state_hash': thash(state)}
        if cell in ('E0','E1','E2') and s == 2024 and stage == 'screen':
            ref_stage, ref_cell = {'E0':('screen','D0'),'E1':('revision','D1R'),'E2':('revision','D3R')}[cell]
            reference_path = ROOT / 'results/n39' / ref_stage / ref_cell / taskname(task) / 'seed2024/manifest.json'
            reference = json.loads(reference_path.read_text())['summary_row']
            difference = abs(row['inner_holdout_mape_percent'] - reference['inner_holdout_mape_percent'])
            assert difference < 1e-6, 'N39_REPRODUCTION_GATE_FAILED'
            assert row['selected_state_hash'] == reference['selected_state_hash'], 'N39_CHECKPOINT_REPRODUCTION_FAILED'
            manifest['baseline_reproduction'] = {'reference_path':str(reference_path.relative_to(ROOT)),
                'metric_absolute_difference_pp':difference,'selected_state_exact_match':True}
        cwrite(run / 'metrics_by_battery.csv', ir); cwrite(run / 'source_validation_metrics_by_battery.csv', vr)
        cwrite(run / 'module_gradient_norms.csv', gradrows)
        jwrite(run / 'inner_metrics.json', im); jwrite(run / 'source_validation_metrics.json', vm)
        manifest.update(status='COMPLETE', summary_row=row, finished_at=time.time(), selected_state_hash=thash(state),
            artifact_sha256={p.name: sha(p) for p in run.iterdir() if p.is_file() and p != mp})
        jwrite(mp, manifest)
        resume.unlink(missing_ok=True)
        print(json.dumps({'completed': row}), flush=True)
        return row
    except Exception as e:
        manifest.update(status='FAILED', error=repr(e), finished_at=time.time())
        jwrite(mp, manifest)
        raise
    finally:
        del model
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', default='screen')
    parser.add_argument('--cells', nargs='+', default=['E0','E1','E2','E3','E4','E5'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[2024])
    parser.add_argument('--task-indices', nargs='+', type=int, default=[0, 1, 2, 3])
    args = parser.parse_args()
    torch.set_num_threads(4)
    lock = json.loads(LOCK.read_text())
    for p, h in lock['source_code_sha256'].items():
        assert sha(ROOT / p) == h, ('SOURCE_CHANGED', p)
    assert torch.cuda.is_available(), 'CUDA_REQUIRED'
    rows = []
    for i in args.task_indices:
        task = (lock['tasks'] + lock['extra_source_internal_tasks'])[i]
        for s in args.seeds:
            for cell in args.cells:
                rows.append(fit(task, cell, s, torch.device('cuda'), args.stage, lock))
                cwrite(OUT / args.stage / 'ALL_METRICS.csv', rows)
                jwrite(OUT / 'STATUS.json', {'status': 'RUNNING', 'stage': args.stage, 'completed_fits': len(rows), 'planned_fits': len(args.task_indices)*len(args.seeds)*len(args.cells), 'latest_cell': cell, 'latest_task': taskname(task)})
    jwrite(OUT / 'STATUS.json', {'status': 'COMPLETE', 'stage': args.stage, 'completed_fits': len(rows)})
    jwrite(OUT / args.stage / 'DONE.json', {'status': 'COMPLETE', 'fits': len(rows), 'lock_sha256': sha(LOCK)})


if __name__ == '__main__':
    main()
