"""Pure numerical M3 diagnostics. This module has no model/training imports."""
import numpy as np

WINDOWS = {"startup": (100, 110), "short": (100, 150), "middle": (150, 500), "long": (500, 5000)}
GRID = np.unique(np.r_[np.arange(100, 200), np.arange(200, 5000, 50), 4999]).astype(np.int64)


def diagnostic_row(pred, base, target, mask, prefix):
    """SOH encoded -> fraction via .2*x+.8; biases/corrections in SOH pp."""
    pred, base, target = [np.asarray(x, dtype=np.float64) for x in (pred, base, target)]
    actual = target * .2 + .8
    valid = np.asarray(mask, dtype=bool) & (actual > .01)
    valid[:100] = False
    error, base_error, correction = (pred-target)*20., (base-target)*20., (pred-base)*20.
    ape = np.abs(error) / np.maximum(np.abs(actual), .01)
    base_ape = np.abs(base_error) / np.maximum(np.abs(actual), .01)
    row = {"valid_points": int(valid.sum()), "mape_percent": float(ape[valid].mean()),
           "head_zero_mape_percent": float(base_ape[valid].mean()),
           "origin_correction_soh_pp": float(correction[100]),
           "origin_prediction_jump_soh_pp": float((pred[100] - prefix[99])*20.),
           "origin_actual_jump_soh_pp": float((target[100] - prefix[99])*20.) if valid[100] else None}
    for name, (lo, hi) in WINDOWS.items():
        v = valid[lo:hi]
        row[name+"_points"] = int(v.sum())
        for key, values in (("mape_percent", ape), ("head_zero_mape_percent", base_ape),
                            ("signed_bias_soh_pp", error), ("head_zero_signed_bias_soh_pp", base_error),
                            ("correction_mean_soh_pp", correction), ("correction_abs_mean_soh_pp", np.abs(correction))):
            row[name+"_"+key] = float(values[lo:hi][v].mean()) if v.any() else None
    return row


def trend_numpy(prefix):
    prefix = np.asarray(prefix, dtype=np.float64)
    def slope(lo, hi):
        y = prefix[..., lo:hi]; x = np.arange(hi-lo, dtype=np.float64); x -= x.mean()
        return ((y-y.mean(axis=-1, keepdims=True))*x).sum(axis=-1)/(np.square(x).sum()+1e-8)
    recent, medium, previous = slope(80, 100), slope(50, 100), slope(60, 80)
    return np.stack((recent*1000, medium*1000, (recent-previous)*1000), axis=-1)


def trend_group(value, cuts):
    return ("fast_decreasing", "intermediate", "slow_or_increasing")[int(np.searchsorted(cuts, value, side="right"))]


def quadrant(short_gain, long_gain, tolerance=1e-9):
    if short_gain is None or long_gain is None: return "unavailable"
    if abs(short_gain) <= tolerance or abs(long_gain) <= tolerance: return "tie"
    return ("short_gain" if short_gain > 0 else "short_harm") + "_" + ("long_gain" if long_gain > 0 else "long_harm")


def macro(rows, key):
    values = []
    for domain in sorted({r["dataset"] for r in rows}):
        x = [float(r[key]) for r in rows if r["dataset"] == domain and r.get(key) is not None]
        if x: values.append(float(np.mean(x)))
    return float(np.mean(values)) if values else None


def unique_batteries(rows, keys):
    """Equal appearance means; never count the same physical battery twice."""
    result = []
    for battery in sorted({r["battery_id"] for r in rows}):
        rs = [r for r in rows if r["battery_id"] == battery]
        assert len({r["dataset"] for r in rs}) == 1
        row = {"battery_id": battery, "dataset": rs[0]["dataset"], "appearances": len(rs)}
        for key in keys:
            values = [float(r[key]) for r in rs if r.get(key) is not None]
            row[key] = float(np.mean(values)) if values else None
        result.append(row)
    return result
