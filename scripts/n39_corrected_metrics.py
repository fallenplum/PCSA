"""Supplemental horizons use the original N1 MAPE validity, without new rules."""
from n39_common import *

HORIZONS = [('h1_100', 100, 200), ('h101_500', 200, 600),
            ('h501_plus', 600, 5000), ('h1001_plus', 1100, 5000)]


def evaluate_corrected(model, loader, device, include_horizons=False):
    if not include_horizons:
        return evaluate(model, loader, device, include_horizons=False)
    model.eval()
    rows = []
    with torch.no_grad():
        for raw in loader:
            b = bdev(raw, device)
            q, _ = model(b['curves'], b['physical'], b['cycle_mask'], b['anchor_soh'])
            assert torch.isfinite(q).all()
            full = prior.n1a.interpolate_queries(q.float(), model.query_positions.float(), 5000)
            mask = b['target_mask'].clone(); mask[:, :100] = False
            pred, target, valid = full.cpu().numpy(), b['target'].cpu().numpy(), mask.cpu().numpy()
            r, _ = metrics_prior.metrics(pred, target, valid, b['battery_id'], b['dataset'])
            for label, start, end in HORIZONS:
                window = np.zeros_like(valid, dtype=bool)
                window[:, start:end] = valid[:, start:end]
                # Original metric_rows decodes SOH, applies real_target>.01,
                # and uses exactly the original relative-error denominator.
                hrows = prior.n1.metric_rows(pred, target, window, b['battery_id'], b['dataset'])
                lookup = {x['battery_id']: x for x in hrows}
                for row in r:
                    hrow = lookup.get(row['battery_id'])
                    row[label + '_points'] = hrow['valid_points'] if hrow else 0
                    row[label + '_mape_percent'] = hrow['mape_percent'] if hrow else None
            rows.extend(r)
    return rows, prior.n32.metric_summary(rows)
