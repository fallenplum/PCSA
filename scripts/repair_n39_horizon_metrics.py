"""Repair only post-fit auxiliary metrics; original fits/artifacts stay intact."""
from n39_corrected_metrics import *
from run_n39_revision import build as revised_build
from collections import defaultdict
import csv, time, argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', type=Path, default=OUT)
    args = parser.parse_args()
    result_root = args.results_dir.resolve()
    torch.set_num_threads(4)
    device = torch.device('cuda')
    manifests = []
    for path in result_root.glob('*/*/outer_*__inner_*/seed*/manifest.json'):
        m = json.loads(path.read_text())
        assert m['status'] == 'COMPLETE'
        manifests.append((path, m))
    manifests.sort(key=lambda v: (taskname(v[1]['task']), v[1]['seed'], v[1]['cell'], str(v[0])))
    receipt = result_root / 'SUPPLEMENTAL_METRIC_REPAIR.json'
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old['completed_runs'] == len(manifests) and old['repair_code_sha256'] == sha(Path(__file__)):
            for p, h in old['corrected_artifact_sha256'].items():
                assert sha(ROOT / p) == h
            print(json.dumps({'status': 'REUSED_CORRECT_METRICS', 'completed_runs': len(manifests)}))
            return
    invalid = result_root / 'HORIZON_RESULTS_INVALID_SUPPLEMENTAL.csv'
    if (result_root / 'HORIZON_RESULTS.csv').exists() and not invalid.exists():
        invalid.write_bytes((result_root / 'HORIZON_RESULTS.csv').read_bytes())
    horizon_summary, checks, artifacts = [], [], {}
    started = time.time()
    for i, (path, m) in enumerate(manifests, 1):
        task, cell, seed = m['task'], m['cell'], m['seed']
        model, _, shared = (revised_build(cell, seed, device) if cell in ('D1R', 'D3R') else build(cell, seed, device))
        assert shared == m['shared_encoder_history_hash']
        checkpoint = ROOT / m['checkpoint_path']
        assert sha(checkpoint) == m['checkpoint_sha256']
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['state_dict'])
        assert thash(model.state_dict()) == m['selected_state_hash']
        sets, audit, corpus, stats = get_data(task)
        assert corpus == m['corpus_sha256'] and metrics_prior.shash(stats) == m['stats_sha256']
        stage = path.relative_to(result_root).parts[0]
        base_dir = result_root / 'corrected_horizons' / stage / cell / taskname(task) / f'seed{seed}'
        diffs = {}
        for split, metric_name, file_name in [('val', 'source_val_mape_percent', 'source_validation_metrics_by_battery.csv'),
                                              ('inner', 'inner_holdout_mape_percent', 'metrics_by_battery.csv')]:
            loader = DataLoader(sets[split], batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
            corrected, summary = evaluate_corrected(model, loader, device, include_horizons=True)
            difference = abs(summary['dataset_macro_mape_percent'] - m['summary_row'][metric_name])
            assert difference < 1e-10, ('FORMAL_METRIC_CHANGED', path, split, difference)
            diffs[split] = difference
            with (path.parent / file_name).open(encoding='utf-8-sig') as f:
                old_rows = {r['battery_id']: r for r in csv.DictReader(f)}
            for row in corrected:
                original = old_rows[row['battery_id']]
                assert abs(row['mape_percent'] - float(original['mape_percent'])) < 1e-10
                window = original.get('window_100_200_mape_percent')
                if window and row['h1_100_mape_percent'] is not None:
                    assert abs(float(window)-row['h1_100_mape_percent']) < 1e-9
            destination = base_dir / file_name
            cwrite(destination, corrected); artifacts[str(destination.relative_to(ROOT))] = sha(destination)
            if split == 'inner':
                for label, _, _ in HORIZONS:
                    values = [r[label + '_mape_percent'] for r in corrected if r[label + '_mape_percent'] is not None]
                    horizon_summary.append({'stage': stage, 'cell': cell, 'task': taskname(task), 'inner_domain': task['inner_holdout'], 'seed': seed,
                        'horizon': label, 'battery_macro_mape_percent': float(np.mean(values)) if values else None,
                        'eligible_batteries': len(values), 'valid_points': sum(r[label + '_points'] for r in corrected)})
        checks.append({'run': str(path.parent.relative_to(ROOT)), 'selected_state_unchanged': True, 'formal_mape_difference_pp': diffs})
        if i == 1 or i % 20 == 0:
            print(json.dumps({'metric_repair_runs': i, 'planned': len(manifests), 'new_training_fits': 0}), flush=True)
        del model
        gc.collect(); torch.cuda.empty_cache()
    cwrite(result_root / 'HORIZON_RESULTS.csv', horizon_summary)
    artifacts[str((result_root / 'HORIZON_RESULTS.csv').relative_to(ROOT))] = sha(result_root / 'HORIZON_RESULTS.csv')
    jwrite(receipt, {'status': 'PASS', 'completed_runs': len(manifests), 'new_forecasting_fits': 0,
        'additional_selected_checkpoint_inference_passes': 2*len(manifests),
        'reason': 'New supplemental horizon code omitted original real SOH>.01 validity and used 1e-8 denominator; formal MAPE already used the correct original guard.',
        'method': 'Call original n1.metric_rows on each horizon window; no changes to task, data, training, selection or full-future MAPE.',
        'invalid_original_supplemental_columns': [name+suffix for name,_,_ in HORIZONS for suffix in ['_points','_mape_percent']],
        'preserved_original_fit_artifacts': True, 'invalid_summary_preserved_at': str(invalid.relative_to(ROOT)),
        'repair_code_sha256': sha(Path(__file__)), 'metric_adapter_sha256': sha(ROOT / 'scripts/n39_corrected_metrics.py'),
        'corrected_artifact_sha256': artifacts, 'wall_time_seconds': time.time()-started, 'run_checks': checks})
    print(json.dumps({'status': 'SUPPLEMENTAL_METRIC_REPAIR_COMPLETE', 'runs': len(manifests), 'new_training_fits': 0}), flush=True)


if __name__ == '__main__':
    main()
