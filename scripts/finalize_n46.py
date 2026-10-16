"""N46 preregistered screening summary. Reads completed artifacts; never trains.

CLI: python scripts/finalize_n46.py
Partial matrices are reported as PARTIAL and cannot produce a research decision.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DESIGN_PATH = Path("experiment_packages/n46_v0_1/N46_DESIGN_v0.1.json")
LOCK_PATH = Path("configs/N46_EXECUTION_LOCK.json")
E02_LOCK_PATH = Path('configs/N46_E02_EXECUTION_LOCK.json')
REPORT_PATH = Path("report/n46")
SEGMENTS = ("full", "101_200", "201_500", "501_1000", "1001_plus")
FE_VARIANTS = ("FE_R4_L0.001", "FE_R4_L0.1", "FE_R16_L0.001", "FE_R16_L0.1")
NUMBER_FIELDS = ("mape_percent", "mae", "rmse", "signed_bias_soh")
BOOTSTRAP_REPEATS = 20000
BOOTSTRAP_SEED = 46017


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def write_csv(path, rows, default_fields=("status",)):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or list(default_fields)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def taskname(task):
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def safe_path(root, value):
    root = Path(root).resolve()
    candidate = (root / value).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Artifact escapes its permitted directory: {value}")
    return candidate


def finite(value):
    if value is None or value == "":
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite metric: {value!r}")
    return number


def active_lock_path(root=ROOT):
    return root / (E02_LOCK_PATH if (root / E02_LOCK_PATH).is_file() else LOCK_PATH)


def git_snapshot_sha256(root, commit, paths):
    """Read immutable registered source bytes, without checkout or old-code execution."""
    if len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
        raise ValueError('Prior lock requires an exact 40-character registered commit')
    names = list(paths)
    if any('\n' in p or '\r' in p or ':' in p for p in names):
        raise ValueError('Invalid registered source path')
    requests = ''.join(f'{commit}:{p}\n' for p in names).encode()
    proc = subprocess.run(['git', 'cat-file', '--batch'], cwd=root, input=requests,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    data, offset, result = proc.stdout, 0, {}
    for path in names:
        end = data.index(b'\n', offset)
        header = data[offset:end].split()
        if len(header) != 3 or header[1] != b'blob':
            raise ValueError(f'Registered snapshot missing blob: {commit}:{path}')
        size = int(header[2]); offset = end + 1
        payload = data[offset:offset + size]
        if len(payload) != size or data[offset + size:offset + size + 1] != b'\n':
            raise ValueError('Truncated git cat-file response')
        result[path] = hashlib.sha256(payload).hexdigest()
        offset += size + 1
    return result


def prior_lock_registry(root, active):
    """Prior evidence remains bound to its own registered code, data and allowed arms."""
    registry = {}
    for digest, entry in active.get('accepted_prior_locks', {}).items():
        path = safe_path(root, entry['path'])
        if sha(path) != digest:
            raise ValueError(f'Prior execution lock changed: {path}')
        prior = read_json(path)
        for key in ('registered_design', 'design_sha256', 'source_contracts', 'query_rule', 'training', 'variants'):
            if prior.get(key) != active.get(key):
                raise ValueError(f'Prior/current scientific contract differs: {key}')
        allowed = entry.get('allowed_variants', [])
        if not allowed or not set(allowed).issubset(active['variants']):
            raise ValueError('Only explicitly registered unchanged core variants may reuse a prior lock')
        commit = entry['registered_commit']
        relative = path.relative_to(root).as_posix()
        sources = prior.get('source_sha256', {})
        historical = git_snapshot_sha256(root, commit, [relative] + list(sources))
        if historical[relative] != digest:
            raise ValueError('Prior lock differs from its registered Git snapshot')
        for source, expected in sources.items():
            if historical[source] != expected:
                raise ValueError(f'Prior registered source SHA mismatch: {commit}:{source}')
        receipt = read_json(root / REPORT_PATH / 'EXECUTION_REMOTE_RECEIPT.json')
        if (receipt.get('lock_sha256') != digest or receipt.get('remote_verified') is not True
                or receipt.get('registration_commit') != commit):
            raise ValueError('Prior execution lock lacks its exact original remote receipt')
        # Model math is not part of the interface repair: unchanged model files are mandatory.
        for source, expected in sources.items():
            if source.startswith('src/models/n46_prefix_response/') or source == 'src/models/n1_history_query/model.py':
                if active['source_sha256'].get(source) != expected:
                    raise ValueError(f'Core model changed across an interface-only repair: {source}')
        registry[digest] = {'path': path, 'lock': prior, 'allowed_variants': allowed,
                            'registered_commit': commit}
    if registry and active.get('parent_lock_sha256') not in registry:
        raise ValueError('Current parent_lock_sha256 is not an accepted prior identity')
    return registry


def effective_run_lock(root, active, recorded_sha, variant):
    current_path = active_lock_path(root)
    if recorded_sha == sha(current_path):
        return active, current_path, False
    entry = prior_lock_registry(root, active).get(recorded_sha)
    if not entry or variant not in entry['allowed_variants']:
        raise ValueError(f'Unregistered or disallowed prior run lock: {variant} / {recorded_sha}')
    return entry['lock'], entry['path'], True


def verify_lock(root=ROOT):
    lock_path = active_lock_path(root)
    lock = read_json(lock_path)
    sources = lock.get("source_sha256", lock.get("source_code_sha256", {}))
    if not sources:
        raise ValueError("Execution lock lacks code SHA-256 identities")
    for path, expected in sources.items():
        if sha(safe_path(root, path)) != expected:
            raise ValueError(f"Locked source changed: {path}")
    receipt_name = 'EXECUTION_E02_REMOTE_RECEIPT.json' if lock_path.name == E02_LOCK_PATH.name else 'EXECUTION_REMOTE_RECEIPT.json'
    receipt = read_json(root / REPORT_PATH / receipt_name)
    if receipt.get("lock_sha256") != sha(lock_path) or receipt.get("remote_verified") is not True:
        raise ValueError("The exact execution lock has no verified remote receipt")
    prior_lock_registry(root, lock)
    return lock


def parse_batteries(path):
    records = read_csv(path)
    seen = set()
    parsed = []
    for raw in records:
        key = (raw["dataset"], raw["battery_id"], raw.get("segment", "full"))
        if key in seen:
            raise ValueError(f"Duplicate battery/segment: {path}: {key}")
        seen.add(key)
        row = dict(raw)
        row["segment"] = key[2]
        if row["segment"] not in SEGMENTS:
            raise ValueError(f"Unexpected segment {key[2]}: {path}")
        row["valid_points"] = int(raw["valid_points"])
        if row["valid_points"] < 0:
            raise ValueError(f"Negative support: {path}: {key}")
        for name in NUMBER_FIELDS:
            row[name] = finite(raw.get(name))
        if row["valid_points"] and any(row[k] is None for k in NUMBER_FIELDS):
            raise ValueError(f"Valid battery has missing metrics: {path}: {key}")
        if not row["valid_points"] and any(row[k] is not None for k in NUMBER_FIELDS):
            raise ValueError(f"Empty segment must be NA, not a zero metric: {path}: {key}")
        if row["valid_points"] and any(row[k] < 0 for k in ("mape_percent", "mae", "rmse")):
            raise ValueError(f"Negative error: {path}: {key}")
        parsed.append(row)
    return parsed


def metric_summary(rows, segment="full"):
    valid = [r for r in rows if r["segment"] == segment and r["valid_points"] > 0]
    domains = sorted({r["dataset"] for r in valid})
    result = {
        "dataset_macro_mape_percent": float(np.mean([
            np.mean([r["mape_percent"] for r in valid if r["dataset"] == d])
            for d in domains])) if domains else None,
        "battery_micro_mape_percent": float(np.mean([r["mape_percent"] for r in valid])) if valid else None,
        "battery_count": len(valid),
        "dataset_count": len(domains),
        "valid_points": sum(r["valid_points"] for r in valid),
    }
    for name in NUMBER_FIELDS[1:]:
        result[name] = float(np.mean([r[name] for r in valid])) if valid else None
    return result


def check_artifact_hashes(run, record):
    for relative, expected in record.get("artifact_sha256", {}).items():
        path = safe_path(run, relative)
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Artifact SHA mismatch: {path}")


def load_run(root, variant, task, seed, active_lock):
    run = root / "results/n46/S" / variant / taskname(task) / f"seed{seed}"
    manifest_path, done_path = run / "run_manifest.json", run / "DONE.json"
    if not manifest_path.exists() or not done_path.exists():
        return None
    manifest, done = read_json(manifest_path), read_json(done_path)
    if manifest.get("status") != "COMPLETE" or done.get("status") != "COMPLETE":
        return None
    required = {'run_manifest.json', 'training_history.csv', 'train_order_hashes.csv',
                'inner_per_battery.csv', 'inner_summary.json', 'source_validation_per_battery.csv',
                'source_validation_summary.json', 'PARAMETER_AUDIT.json'}
    if not required.issubset(done.get('artifact_sha256', {})):
        raise ValueError(f'Completed run lacks required artifact hash bindings: {run}')
    check_artifact_hashes(run, done)
    check_artifact_hashes(run, manifest)
    summary = manifest.get("summary_row", {})
    if not summary:
        raise ValueError(f"Completed run missing summary_row: {run}")
    recorded_lock = manifest.get("lock_sha256", summary.get("lock_sha256"))
    if done.get('lock_sha256') != recorded_lock or summary.get('lock_sha256') != recorded_lock:
        raise ValueError(f'Run/DONE/summary disagree on execution identity: {run}')
    effective_lock, effective_path, prior_reuse = effective_run_lock(root, active_lock, recorded_lock, variant)
    if manifest.get('source_code_sha256') != effective_lock['source_sha256']:
        raise ValueError(f'Run code hashes differ from its own registered lock: {run}')
    for key, expected in (("variant", variant), ("seed", seed)):
        actual = summary.get(key, manifest.get(key))
        if str(actual) != str(expected):
            raise ValueError(f"Run identity mismatch {key}: {run}: {actual!r}")
    recorded_task = summary.get("task", manifest.get("task"))
    if recorded_task not in (taskname(task), task):
        raise ValueError(f"Run task mismatch: {run}")
    inner = parse_batteries(run / "inner_per_battery.csv")
    val = parse_batteries(run / "source_validation_per_battery.csv")
    full = [r for r in inner if r["segment"] == "full"]
    if not full or any(r["dataset"] != task["inner_holdout"] for r in full):
        raise ValueError(f"Inner evaluation uses a wrong/missing domain: {run}")
    for role, rows in (("inner", inner), ("source_validation", val)):
        calculated = metric_summary(rows)
        saved = read_json(run / f"{role}_summary.json")
        field = "dataset_macro_mape_percent"
        if finite(saved.get(field)) is None or abs(calculated[field] - float(saved[field])) > 1e-6:
            raise ValueError(f"{role} per-battery/summary metric mismatch: {run}")
    for field, value in (
            ("inner_mape_percent", metric_summary(inner)["dataset_macro_mape_percent"]),
            ("source_val_mape_percent", metric_summary(val)["dataset_macro_mape_percent"])):
        if abs(float(summary[field]) - value) > 1e-6:
            raise ValueError(f"Manifest {field} does not match actual per-battery metrics: {run}")
    return {"variant": variant, "task": taskname(task), "task_config": task, "seed": seed,
            "path": run, "manifest": manifest, "done": done, "summary": summary,
            "inner": inner, "val": val, 'effective_lock': effective_lock,
            'effective_lock_sha256': recorded_lock, 'effective_lock_path': effective_path,
            'reused_prior_lock': prior_reuse}


def seed_averaged_batteries(runs, segment="full"):
    """Every physical battery is averaged over seeds before any domain statistic."""
    grouped = defaultdict(list)
    for run in runs:
        for row in run["inner"]:
            if row["segment"] == segment and row["valid_points"]:
                grouped[(run["task"], row["dataset"], row["battery_id"])].append(row)
    result = {}
    for key, rows in grouped.items():
        counts = {r["valid_points"] for r in rows}
        if len(counts) != 1:
            raise ValueError(f"Metric support changed across seeds: {key}")
        result[key] = {name: float(np.mean([r[name] for r in rows])) for name in NUMBER_FIELDS}
        result[key].update(valid_points=rows[0]["valid_points"], seed_count=len(rows))
    return result


def paired_bootstrap(gains_by_domain):
    """Paired hierarchical percentile CI; random domain draws have fresh battery draws."""
    arrays = [np.asarray(gains_by_domain[d], dtype=np.float64) for d in sorted(gains_by_domain)]
    if not arrays or any(len(a) == 0 for a in arrays):
        raise ValueError("Cannot bootstrap an empty paired domain")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    ndom = len(arrays)
    for start in range(0, BOOTSTRAP_REPEATS, 512):
        count = min(512, BOOTSTRAP_REPEATS - start)
        chosen = rng.integers(0, ndom, size=(count, ndom))
        means = np.empty((count, ndom), dtype=np.float64)
        for d, values in enumerate(arrays):
            positions = np.where(chosen == d)
            n = len(positions[0])
            if n:
                indices = rng.integers(0, len(values), size=(n, len(values)))
                means[positions] = values[indices].mean(axis=1)
        samples[start:start + count] = means.mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"paired_bootstrap_mean_gain_pp": float(np.mean([a.mean() for a in arrays])),
            "ci95_low_pp": float(low), "ci95_high_pp": float(high),
            "bootstrap_repeats": BOOTSTRAP_REPEATS, "bootstrap_seed": BOOTSTRAP_SEED,
            "domain_count": ndom, "paired_battery_count": sum(map(len, arrays)),
            "ci_scope": "conditional empirical domain/battery resampling after seed averaging; not full optimization uncertainty"}


def comparison(control_runs, candidate_runs, control, kind, thresholds, allow_decision):
    left, right = seed_averaged_batteries(control_runs), seed_averaged_batteries(candidate_runs)
    if left.keys() != right.keys():
        raise ValueError(f"Paired battery identities differ: {control}")
    gains, per_battery = defaultdict(list), []
    for key in sorted(left):
        if left[key]["valid_points"] != right[key]["valid_points"]:
            raise ValueError(f"Paired supports differ: {control}: {key}")
        gain = left[key]["mape_percent"] - right[key]["mape_percent"]
        gains[key[1]].append(gain)
        per_battery.append({"control": control, "candidate": "P_FULL", "task": key[0],
                            "dataset": key[1], "battery_id": key[2], "gain_pp": gain,
                            "control_mape_percent": left[key]["mape_percent"],
                            "candidate_mape_percent": right[key]["mape_percent"],
                            "valid_points": left[key]["valid_points"],
                            "seeds_averaged": left[key]["seed_count"]})
    domain_gains = {d: float(np.mean(v)) for d, v in gains.items()}
    mean_gain = float(np.mean(list(domain_gains.values())))
    positive = sum(v > 0 for v in domain_gains.values())
    harm = max(0.0, -min(domain_gains.values()))
    checks = {
        "mean_gain_pass": mean_gain >= thresholds["mean_gain_pp_min"],
        "positive_domain_count_pass": positive >= thresholds["positive_domain_count_min"],
        "worst_domain_harm_pass": harm <= thresholds["worst_domain_harm_pp_max"],
    }
    row = {"kind": kind, "control": control, "candidate": "P_FULL", "mean_gain_pp": mean_gain,
           "positive_domain_count": positive, "worst_domain_harm_pp": harm,
           **thresholds, **checks,
           "decision": ("PASS" if all(checks.values()) else "FAIL") if allow_decision else "PARTIAL",
           "domain_gains_pp": domain_gains}
    return row, paired_bootstrap(gains), per_battery


def load_historical_bmf(root, task, b0):
    """Descriptive only: native dense loss / optimizer differ from N46 query loss."""
    run = root / "results/n44_bmf_core/diagnostic/M0" / taskname(task) / "seed2024"
    path = run / "manifest.json"
    missing = {"variant": "BatteryMFormer_N44_M0", "task": taskname(task),
               "dataset": task["inner_holdout"], "seed": 2024,
               "comparison_role": "descriptive historical complete native model; NOT optimizer/loss matched",
               "status": "MISSING", "mape_percent": None}
    if not path.exists():
        return missing
    manifest = read_json(path)
    if manifest.get("status") != "COMPLETE":
        return missing | {"status": "NOT_COMPLETE"}
    metrics = run / "metrics_by_battery.csv"
    expected = manifest.get("artifact_sha256", {}).get(metrics.name)
    if not expected or sha(metrics) != expected:
        raise ValueError(f"Historical BMF metrics hash mismatch: {metrics}")
    # N44 has one full row per battery and records bias in encoded SOH units.
    rows = []
    for raw in read_csv(metrics):
        row = dict(raw, segment='full', valid_points=int(raw['valid_points']))
        for field in ('mape_percent', 'mae', 'rmse'):
            row[field] = finite(raw.get(field))
        row['signed_bias_soh'] = float(raw['bias_encoded']) * .2
        rows.append(row)
    summary = metric_summary(rows)
    saved = manifest["summary_row"]
    if abs(summary["dataset_macro_mape_percent"] - float(saved["inner_mape_percent"])) > 1e-6:
        raise ValueError("Historical BMF per-battery metric mismatch")
    identity = {}
    if b0:
        bm = b0["manifest"]
        actual_stats = bm.get('stats_sha256')
        if not actual_stats and bm.get('source_stats'):
            actual_stats = hashlib.sha256(b''.join(
                np.asarray(value, dtype=np.float32).tobytes()
                for _, value in sorted(bm['source_stats'].items()))).hexdigest()
        identity['corpus_sha256'] = bool(bm.get('corpus_sha256')) and bm['corpus_sha256'] == manifest.get('corpus_sha256')
        identity['stats_sha256'] = bool(actual_stats) and actual_stats == manifest.get('stats_sha256')
        for key in ("train_id_sha256", "val_id_sha256", "inner_id_sha256"):
            value = bm.get("split_audit", {}).get(key)
            identity[key] = bool(value) and value == manifest.get("split_audit", {}).get(key)
        n46_ids = {(r["dataset"], r["battery_id"], r["valid_points"])
                   for r in b0["inner"] if r["segment"] == "full" and r["valid_points"]}
        old_ids = {(r["dataset"], r["battery_id"], r["valid_points"]) for r in rows if r["valid_points"]}
        identity["inner_battery_ids_and_support"] = n46_ids == old_ids
    verified = bool(identity) and all(identity.values())
    contract = manifest.get("training_contract", {})
    return missing | {
        "status": "HISTORICAL_DESCRIPTIVE_IDENTITY_VERIFIED" if verified else "HISTORICAL_DESCRIPTIVE_IDENTITY_UNVERIFIED",
        "mape_percent": summary["dataset_macro_mape_percent"], "battery_count": summary["battery_count"],
        "total_parameters": saved.get("total_params"), "active_parameters": saved.get("active_params"),
        "training_seconds": saved.get("training_seconds"), "best_epoch": saved.get("best_epoch"),
        "epochs_completed": saved.get("epochs_ran"), "maximum_epochs": contract.get("max_epochs"),
        "patience": contract.get("patience"), "learning_rate": contract.get("lr"),
        "weight_decay": contract.get("weight_decay"), "loss": contract.get("prediction_loss"),
        "auxiliary_weights": json.dumps(contract.get("auxiliary_weights"), sort_keys=True),
        "source_manifest": str(path.relative_to(root)), "source_manifest_sha256": sha(path),
        "identity_checks": json.dumps(identity, sort_keys=True)}


def collect_runs(root, design, active_lock):
    task_list, seed = design["screen"]["tasks"], int(design["screen"]["seed"])
    variants = list(design["variants"]) + ["SOH_MLP"] + list(FE_VARIANTS)
    records, missing = {}, []
    for variant in variants:
        for task in task_list:
            run = load_run(root, variant, task, seed, active_lock)
            key = (variant, taskname(task))
            if run:
                records[key] = run
            else:
                missing.append({"variant": variant, "task": key[1], "seed": seed,
                                "kind": "core" if variant in design["variants"] else "reference"})
    return records, missing


def build_screen(root=ROOT, compute_bootstrap=True):
    design = read_json(root / DESIGN_PATH)
    lock = verify_lock(root)
    lock_sha = sha(active_lock_path(root))
    records, missing = collect_runs(root, design, lock)
    tasks, core = design["screen"]["tasks"], list(design["variants"])
    expected = len(tasks) * len(core)
    complete = sum((v, taskname(t)) in records for v in core for t in tasks)
    all_core = complete == expected
    if expected != int(design["screen"]["core_fit_count"]):
        raise ValueError("Preregistered core fit count is inconsistent")
    by_variant = {v: [records[(v, taskname(t))] for t in tasks if (v, taskname(t)) in records]
                  for v in core + ["SOH_MLP"] + list(FE_VARIANTS)}
    per_domain, segments, costs, aggregate, diagnostics, base_pairs = [], [], [], [], [], []
    inference, interventions, exchange_support = [], [], []
    for (variant, name), run in records.items():
        s = run["summary"]
        stat = metric_summary(run["inner"])
        b0 = records.get(("B0_SADT", name))
        gain = (metric_summary(b0["inner"])["dataset_macro_mape_percent"] -
                stat["dataset_macro_mape_percent"]) if b0 else None
        per_domain.append({"variant": variant, "task": name,
                           "outer_excluded_domain": run["task_config"]["outer_fold"],
                           "dataset": run["task_config"]["inner_holdout"], "seed": run["seed"],
                           **stat, "gain_vs_B0_pp": gain, "negative_transfer_vs_B0": gain < 0 if gain is not None else None,
                           'effective_lock_sha256': run['effective_lock_sha256'],
                           'reused_prior_lock': run['reused_prior_lock']})
        for segment in SEGMENTS:
            segments.append({"variant": variant, "task": name,
                             "dataset": run["task_config"]["inner_holdout"],
                             "seed": run["seed"], "segment": segment, **metric_summary(run["inner"], segment)})
        costs.append({"variant": variant, "task": name, "seed": run["seed"],
                      **{k: s.get(k) for k in (
                          "best_epoch", "epochs_completed", "training_seconds", "total_parameters",
                          "active_parameters", "received_gradient_parameters", "initial_state_sha",
                          "selected_state_sha", "actual_update_steps", "peak_vram_bytes")},
                      "reached_epoch_limit": int(s.get("epochs_completed", 0)) >= int(design["training"]["max_epochs"])})
        audit_path = run['path'] / 'PARAMETER_AUDIT.json'
        if audit_path.exists():
            costs[-1]['received_gradient_parameters'] = read_json(audit_path).get('received_gradient_parameters')
        costs[-1]['peak_vram_bytes'] = run['manifest'].get('peak_GPU_memory_bytes', costs[-1]['peak_vram_bytes'])
        history = read_csv(run['path'] / 'training_history.csv')
        if history:
            costs[-1]['actual_update_steps'] = history[-1].get('base_updates_total')
        costs[-1]['budget40_source_val_best'] = s.get('budget40_source_val_best')
        inference_path = run['path'] / 'inference_cost.csv'
        if inference_path.exists():
            inference.extend(dict(variant=variant, task=name, **r) for r in read_csv(inference_path))
        intervention_path = run['path'] / 'fixed_weight_interventions.csv'
        if intervention_path.exists():
            raw = read_csv(intervention_path)
            for intervention in sorted({r['intervention'] for r in raw}):
                selected_rows = []
                for r in raw:
                    if r['intervention'] == intervention:
                        row = dict(r, valid_points=int(r['valid_points']))
                        row.update({field: finite(r.get(field)) for field in NUMBER_FIELDS})
                        selected_rows.append(row)
                for segment in SEGMENTS:
                    interventions.append({'variant': variant, 'task': name, 'intervention': intervention,
                                          'segment': segment, **metric_summary(selected_rows, segment)})
        exchange_path = run['path'] / 'fixed_weight_interventions.json'
        if exchange_path.exists() and read_json(exchange_path):
            exchange_support.append(dict(variant=variant, task=name, **read_json(exchange_path)))
        for role in ('train', 'val', 'inner'):
            diagnostic_path = run['path'] / f'{role}_response_diagnostics.csv'
            raw_diagnostics = read_csv(diagnostic_path) if diagnostic_path.exists() else []
            for metric in ('response_rms', 'support_count', 'gamma', 'coeff_norm', 'effective_df',
                           'regularized_gram_condition', 'correction_rms_encoded',
                           'correction_abs_max_encoded', 'base_support_mse_encoded',
                           'numerical_rank_relative_1e6'):
                values = [finite(r.get(metric)) for r in raw_diagnostics if r.get(metric) not in (None, '')]
                if values:
                    diagnostics.append({'variant': variant, 'task': name, 'role': role, 'metric': metric,
                                        'battery_count': len(values), 'mean': float(np.mean(values)),
                                        'median': float(np.median(values)), 'minimum': float(np.min(values)),
                                        'maximum': float(np.max(values))})
        base_path = run['path'] / 'selected_base_per_battery.csv'
        if base_path.exists():
            original = {(r['dataset'], r['battery_id']): r for r in parse_batteries(base_path)
                        if r['segment'] == 'full' and r['valid_points']}
            for r in run['inner']:
                if r['segment'] == 'full' and r['valid_points']:
                    baseline = original.get((r['dataset'], r['battery_id']))
                    if baseline is None or baseline['valid_points'] != r['valid_points']:
                        raise ValueError(f'Selected-base/adapted battery support mismatch: {run["path"]}')
                    base_pairs.append({'variant': variant, 'task': name, 'dataset': r['dataset'],
                                       'battery_id': r['battery_id'], 'base_mape_percent': baseline['mape_percent'],
                                       'adapted_mape_percent': r['mape_percent'],
                                       'gain_from_same_selected_base_pp': baseline['mape_percent'] - r['mape_percent'],
                                       'valid_points': r['valid_points']})
    for variant, runs in by_variant.items():
        values = seed_averaged_batteries(runs)
        domains = sorted({k[1] for k in values})
        if not values:
            continue
        aggregate.append({"variant": variant, "completed_tasks": len(runs), "expected_tasks": len(tasks),
                          "scope": "ALL_FOUR" if len(runs) == len(tasks) else "PARTIAL_DO_NOT_RANK",
                          "domain_macro_mape_percent": float(np.mean([
                              np.mean([r["mape_percent"] for k, r in values.items() if k[1] == d])
                              for d in domains])),
                          "battery_micro_mape_percent": float(np.mean([r["mape_percent"] for r in values.values()])),
                          "battery_count": len(values), "domain_count": len(domains)})
    gates, ci_rows, paired, negatives = [], [], [], []
    for kind, control_key, threshold_key in (
            ("primary", "go_primary_controls", "primary_per_control_gate"),
            ("specificity", "mechanism_controls", "mechanism_per_control_gate")):
        for control in design["screen"][control_key]:
            if len(by_variant[control]) != len(tasks) or len(by_variant["P_FULL"]) != len(tasks):
                gates.append({"kind": kind, "control": control, "candidate": "P_FULL",
                              "decision": "PARTIAL", "reason": "Requires all four paired tasks"})
                continue
            gate, ci, batteries = comparison(by_variant[control], by_variant["P_FULL"],
                                             control, kind, design["screen"][threshold_key], all_core)
            domains = gate.pop("domain_gains_pp")
            gates.append(gate)
            if compute_bootstrap:
                ci_rows.append({"control": control, "candidate": "P_FULL", **ci})
            paired.extend(batteries)
            negatives.extend({"control": control, "candidate": "P_FULL", "dataset": d,
                              "mean_gain_pp": gain, "negative_transfer": gain < 0,
                              "harm_exceeds_0_20pp": gain < -.20} for d, gain in domains.items())
    if not all_core:
        status = "PARTIAL"
    elif any(g["decision"] != "PASS" for g in gates if g["kind"] == "primary"):
        status = "STOP_PRIMARY"
    elif any(g["decision"] != "PASS" for g in gates if g["kind"] == "specificity"):
        status = "STOP_MECHANISM_REVIEW"
    else:
        status = "GO_REVIEW_REQUIRED"
    references, fe_choices = [], []
    for task in tasks:
        name = taskname(task)
        fe_runs = [records.get((v, name)) for v in FE_VARIANTS]
        if all(fe_runs):
            # Tie-breaking is predeclared variant order. Inner metrics never select a config.
            chosen = min(fe_runs, key=lambda r: (float(r["summary"]["source_val_mape_percent"]),
                                                 FE_VARIANTS.index(r["variant"])))
            fe_choices.append({"task": name, "selected_variant": chosen["variant"],
                               "selection_metric": "source-validation equal-dataset MAPE only",
                               "source_val_mape_percent": float(chosen["summary"]["source_val_mape_percent"]),
                               "inner_mape_percent": metric_summary(chosen["inner"])["dataset_macro_mape_percent"],
                               "status": "COMPLETE_ALL_FOUR_CONFIGS"})
            references.append({"variant": "FE_ANCHOR_SELECTED", "task": name, "dataset": task["inner_holdout"],
                               "mape_percent": metric_summary(chosen["inner"])["dataset_macro_mape_percent"],
                               "selected_variant": chosen["variant"], "status": "COMPLETE",
                               "comparison_role": "disclosed task adaptation, not original FE benchmark reproduction"})
        else:
            fe_choices.append({"task": name, "status": "PARTIAL",
                               "completed_configs": sum(r is not None for r in fe_runs),
                               "required_configs": len(FE_VARIANTS)})
        mlp = records.get(("SOH_MLP", name))
        references.append({"variant": "SOH_MLP", "task": name, "dataset": task["inner_holdout"],
                           "status": "COMPLETE" if mlp else "MISSING",
                           "mape_percent": metric_summary(mlp["inner"])["dataset_macro_mape_percent"] if mlp else None,
                           "comparison_role": "same N46 budget and anchor, SOH-only input"})
        ridge_dir = root / "results/n46/S/RIDGE" / name / f"seed{design['screen']['seed']}"
        if (ridge_dir / "DONE.json").exists():
            done = read_json(ridge_dir / "DONE.json")
            if done.get("status") != "COMPLETE":
                raise ValueError(f"Non-complete Ridge DONE: {ridge_dir}")
            ridge_manifest = read_json(ridge_dir / 'run_manifest.json')
            if done.get('lock_sha256') != lock_sha or ridge_manifest.get('lock_sha256') != lock_sha:
                raise ValueError(f'Ridge was not registered under the active lock: {ridge_dir}')
            check_artifact_hashes(ridge_dir, done)
            rr = parse_batteries(ridge_dir / "inner_per_battery.csv")
            references.append({"variant": "RIDGE", "task": name, "dataset": task["inner_holdout"],
                               "status": "COMPLETE", "mape_percent": metric_summary(rr)["dataset_macro_mape_percent"],
                               "comparison_role": "deterministic source-validation-selected analytic reference; not a neural fit"})
        else:
            references.append({"variant": "RIDGE", "task": name, "dataset": task["inner_holdout"],
                               "status": "MISSING", "mape_percent": None,
                               "comparison_role": "deterministic analytic reference, not a neural fit"})
        references.append(load_historical_bmf(root, task, records.get(("B0_SADT", name))))
    summary = {
        "experiment": "N46 / PRFA v0.1", "phase": "S", "decision": status,
        "core_completed": complete, "core_expected": expected, "all_core_complete": all_core,
        "screen_seed": design["screen"]["seed"], "missing_runs": missing,
        "neural_reference_completed": sum(k[0] not in core for k in records),
        "neural_reference_expected": len(tasks) * (1 + len(FE_VARIANTS)),
        "ridge_completed_tasks": sum(r["variant"] == "RIDGE" and r["status"] == "COMPLETE" for r in references),
        "ridge_neural_fit_count": 0, "lock_sha256": lock_sha,
        'active_lock_path': active_lock_path(root).relative_to(root).as_posix(),
        'accepted_prior_lock_sha256': sorted(lock.get('accepted_prior_locks', {})),
        'prior_lock_core_fits_reused': sum(r['reused_prior_lock'] for r in records.values()),
        'new_active_lock_core_fits': sum(not r['reused_prior_lock'] and r['variant'] in core for r in records.values()),
        "design_sha256": sha(root / DESIGN_PATH), "bootstrap_repeats": BOOTSTRAP_REPEATS,
        "bootstrap_seed": BOOTSTRAP_SEED, "gate_comparisons": gates,
        "confirmation_automatically_authorized": False, "outer_evaluation_authorized": False,
        "cross_chemistry_evaluation_authorized": False,
        "strong_references_complete": (all(r["status"] != "PARTIAL" for r in fe_choices)
                                       and all(r["status"] == "COMPLETE" for r in references
                                               if r["variant"] in ("SOH_MLP", "RIDGE"))),
        "research_scope": "Historical source-internal development domains, not an untouched outer test",
        "claim_limit": "A screening gate is a resource decision, not significance, mechanism proof or publication acceptance."}
    outputs = {"SCREEN_PER_DOMAIN.csv": per_domain, "SCREEN_AGGREGATE.csv": aggregate,
               "SCREEN_GATE_COMPARISONS.csv": gates, "SCREEN_PAIRED_BOOTSTRAP.csv": ci_rows,
               "SCREEN_PAIRED_BATTERIES.csv": paired, "SCREEN_NEGATIVE_TRANSFER.csv": negatives,
               "SCREEN_HORIZON_SEGMENTS.csv": segments, "SCREEN_COSTS_PARAMETERS.csv": costs,
               "SCREEN_STRONG_REFERENCES.csv": references, "SCREEN_FE_CONFIG_SELECTION.csv": fe_choices,
               "SCREEN_RESPONSE_DIAGNOSTICS.csv": diagnostics, "SCREEN_SELECTED_BASE_EFFECT.csv": base_pairs,
               "SCREEN_INFERENCE_COST.csv": inference, "SCREEN_FIXED_WEIGHT_INTERVENTIONS.csv": interventions,
               "SCREEN_EXCHANGE_SUPPORT.csv": exchange_support}
    return summary, outputs, records, lock


def fmt(value, digits=6):
    if value is None or value == "":
        return "NA"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}" if isinstance(value, float) else str(value)
    return str(value).replace("|", "/")


def table(fields, rows):
    return "\n".join(["| " + " | ".join(fields) + " |",
                      "| " + " | ".join("---" for _ in fields) + " |"] +
                     ["| " + " | ".join(fmt(row.get(f)) for f in fields) + " |" for row in rows])


def render_report(summary, data):
    decision = summary["decision"]
    decision_text = {
        "PARTIAL": "核心矩阵尚未齐全，不能判定候选有效或失败，也不能自动进入确认阶段。",
        "STOP_PRIMARY": "实用性 gate 未通过：停止新架构扩张，保留全部负结果。",
        "STOP_MECHANISM_REVIEW": "实用性有信号，但特异性 gate 未通过：当前机制证据不足，停止自动扩展并待审阅。",
        "GO_REVIEW_REQUIRED": "首轮预注册 gate 通过；仅具备申请确认实验的条件，不能自动开启六域三种子或外层测试。",
    }[decision]
    return f"""# N46：Prefix-Response Function Adapter 首轮实验

## 完成状态与决定

**{decision}：核心完成 {summary['core_completed']}/{summary['core_expected']}。{decision_text}**

神经强参考完成 {summary['neural_reference_completed']}/{summary['neural_reference_expected']}；Ridge 完成 {summary['ridge_completed_tasks']}/4 task，属于解析拟合，不计神经 fit。缺失记录写为 NA；不会以 selected checkpoint 或半段日志替代完成结果。

## 工程版本与旧结果复用

当前执行锁为 {summary['active_lock_path']}；按该锁明确登记复用的旧核心 fit 为 {summary['prior_lock_core_fits_reused']} 个，当前锁下新完成核心 fit 为 {summary['new_active_lock_core_fits']} 个。旧 fit 不重复计为新训练。E02 仅将 SOH-only MLP 的 forward 接口由完整 batch 改为两个合法 prefix tensor；旧接口没有把 future label 送入模型计算，但不符合严格接口合同，且旧版 SOH_MLP 从未正式训练。科学设计、模型数学、数据、预算和评价规则均未变。旧核心工件保留原 lock/source SHA，使用其已登记 Git commit 核验，不能将它们改写为新版本工件。若尚无 E02 锁，则本节复用数为零，原锁仍是唯一执行身份。

## 文献缺口 → 假设 → 架构 → 验证

[Function Encoders（ICML 2025）](https://proceedings.mlr.press/v267/ingebrand25a.html) 已包含学习函数基、最小二乘个体坐标与共享均值加残差；[DynaInfer（NeurIPS 2025）](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f00649987484cba88e5a3699249df65c-Abstract-Conference.html) 用预测误差识别环境。N46 检验的限定假设是：同一电池前 100 圈内、严格按时间截断产生的预测响应，能否约束未来个体轨迹误差；共享锚点观测拓扑启发的工作 GLS 是否优于 IID、各向同性及错配响应。

主路径仍为 RAW+SOH → 单圈 Conv → 四层 Transformer → 128-query Direct Head → SOH100 加法。三次合法 prefix forward 得到 p100/p50/p75；12 个已观测响应组成 r，支持矩阵 A 为 B×12×4，未来基 Φ 为 B×128×4；解析估计 c 后输出 μ100 + tanh(g)Φc。新增函数 head 为 7,653 参数，实际 total/active 见下表，推理成本包含三次 forward。

完整来源、固定官方 commit、FE 论文与所审源码的 query-mean 梯度差异见 [文献复核](N46_LITERATURE_VERIFICATION.md)。ALPaCA 和 LANP 是必须承认的历史及电池领域先例；没有声称最小二乘、低秩或个体化预测是新发明。

## 逐域结果

增益统一为对照 MAPE − 候选 MAPE，单位 pp；MAPE 本身为百分数。所有数值由 per-battery CSV 重新计算。

{table(['variant','dataset','dataset_macro_mape_percent','gain_vs_B0_pp','battery_count'], data['SCREEN_PER_DOMAIN.csv'])}

## 等域汇总

仅 ALL_FOUR 行可以进入完整四域比较；PARTIAL_DO_NOT_RANK 行不作架构排名。

{table(['variant','completed_tasks','scope','domain_macro_mape_percent','battery_micro_mape_percent'], data['SCREEN_AGGREGATE.csv'])}

## 预注册 gate 与负迁移

四个主控制每个均需均值 ≥0.03pp、至少 3/4 域正向、最大单域损害 ≤0.20pp；三个特异性控制对应均值门为 ≥0.01pp，其余相同。只有 32 个核心 fit 全齐才输出 PASS/FAIL；门槛不是统计显著性。

{table(['kind','control','mean_gain_pp','positive_domain_count','worst_domain_harm_pp','decision'], data['SCREEN_GATE_COMPARISONS.csv'])}

{table(['control','dataset','mean_gain_pp','negative_transfer','harm_exceeds_0_20pp'], data['SCREEN_NEGATIVE_TRANSFER.csv'])}

## 配对不确定性

先对同一 physical battery 的 seed 取均值，再以 domain 为外层、电池为内层配对 bootstrap：20,000 次，seed=46017。当前首轮只有 seed2024；CI 不包含完整优化随机性，也不能消除共享训练数据或历史开发选择的依赖。

{table(['control','paired_bootstrap_mean_gain_pp','ci95_low_pp','ci95_high_pp','paired_battery_count'], data['SCREEN_PAIRED_BOOTSTRAP.csv'])}

## 强参考与公平性边界

FE 的四种配置必须全部完成，然后每个 task 只按 source-validation MAPE 选取；inner 分数不参与选择。SOH-only 与 FE 是本轮强参考。历史 N44 M0 保留完整 BatteryMFormer、原生 dense prediction loss 和辅助监督；虽然同为最大 300 epoch / patience30，其 AdamW 学习率、weight decay、dense loss 及辅助目标与本轮不同，**不是 optimizer/loss-matched 因果对照**。身份未完全核验的历史行明确标注，不纳入 gate。

{table(['variant','dataset','mape_percent','status','selected_variant'], data['SCREEN_STRONG_REFERENCES.csv'])}

## 训练成本、参数与收敛

{table(['variant','task','total_parameters','active_parameters','best_epoch','epochs_completed','reached_epoch_limit','training_seconds'], data['SCREEN_COSTS_PARAMETERS.csv'])}

触顶不等于收敛；40-epoch snapshot 仅是预算诊断，不按 inner 选择预算。训练时间以原始 run 回执为准，不把历史重放时间当新训练。

FP32 推理在同一 GPU 同步计时，B1/B32、warming=3、repeat=10；常驻显存包含已缓存输入，额外峰值另列。参考模型的调用数与主模型分别记录。

{table(['variant','task','batch_size','prefix_forward_calls','seconds_mean','batteries_per_second','additional_peak_GPU_bytes'], data['SCREEN_INFERENCE_COST.csv'])}

## 分段支持

{table(['variant','dataset','segment','dataset_macro_mape_percent','battery_count','valid_points'], data['SCREEN_HORIZON_SEGMENTS.csv'])}

不同分段的有效电池集合会变化，不能直接解释为同一总体的纯时距效果。空窗口为 NA。

## 响应与修正行为

训练、source-validation、inner 的响应幅度、支持数、γ、系数范数、有效自由度、Gram 条件数及修正幅度汇总在 SCREEN_RESPONSE_DIAGNOSTICS.csv；同一 selected checkpoint 的共享主路径与最终输出逐电池差值见 SCREEN_SELECTED_BASE_EFFECT.csv。两者是行为诊断，不能代替重新训练的消融。未记录的支持修正后拟合误差不补造数值。

固定权重下的 γ/响应归零、同 dataset 且 SOH100 的 0.01 real-SOH 分箱内系数交换、固定幅度响应扰动见 SCREEN_FIXED_WEIGHT_INTERVENTIONS.csv。交换仅在当前评价 batch 内实施；可移动率与单例支持见 SCREEN_EXCHANGE_SUPPORT.csv，不把不可移动单例算作成功干预。

## 数学结论与经验边界

λ>0 保证 ridge 解唯一；初始 g=0 保证新增路径严格零修正；白化响应到系数的奇异值增益受 1/(2√λ) 约束。它们均不保证未来 MAPE 降低。工作 R 不是已估计的真实协方差，c 不是电化学状态。12 个相关响应不是 12 块独立电池，支持插值秩上限 4 也不等于实际可辨识秩。

**优势：** 严格时间可用性、同主干控制、解析层与错配消融可以直接复核。**风险：** 短期响应可能不迁移到长期、训练内/域外残差分布不同、三次 prefix forward 增加成本，且函数空间适配有强先例。

## 当前科研判断与下一步

{decision_text} 主候选始终是预注册 P_FULL；不因结果改 β、cutoff、ridge 或另选有利组。即使内部 gate 通过，也必须先审阅强参考和成本，再决定是否按原确认协议扩展；本轮未授权 outer/Na/Zn。现有内部域有历史开发暴露，不能称全新独立外域。

置信度仅针对已完成工件和数值复核；当前不提供录用概率或普适未知域收益保证。具体缺失项与判定见 [SCREEN_SUMMARY.json](SCREEN_SUMMARY.json)，逐电池配对见 SCREEN_PAIRED_BATTERIES.csv。

## 拓展思考

应同时检验支持拟合与未来预测：前者改善而后者不改善，意味着短响应到长轨迹的迁移假设缺少支持。

## 你可能想知道

FE-ANCHOR 是明确披露任务适配的相关方法对照；它不是四个原 benchmark 的完整复现。历史六 Baseline 未被重训、改写或与不同协议结果混排。
"""


def write_delivery_manifest(root, records, summary):
    selected = set()
    for run in records.values():
        selected.update(p for p in run["path"].rglob("*") if p.is_file() and p.suffix in (".json", ".csv"))
    selected.update(p for p in (root / REPORT_PATH).glob("*") if p.is_file()
                    and p.name not in ("DELIVERY_MANIFEST.json", "DELIVERY_VERIFICATION.json")
                    and not p.name.endswith(".tmp"))
    selected.update([active_lock_path(root), root / LOCK_PATH, root / DESIGN_PATH, Path(__file__).resolve(),
                     root / "scripts/verify_n46_delivery.py"])
    lock = read_json(active_lock_path(root))
    selected.update(safe_path(root, p) for p in lock.get('source_sha256', {}))
    selected.update(p for p in (root / 'results/n46/S/RIDGE').glob('*/*/*')
                    if p.is_file() and p.suffix in ('.json', '.csv'))
    for task in read_json(root / DESIGN_PATH)['screen']['tasks']:
        old = root / 'results/n44_bmf_core/diagnostic/M0' / taskname(task) / 'seed2024'
        selected.update(p for p in (old / 'manifest.json', old / 'metrics_by_battery.csv') if p.is_file())
    files = {str(p.relative_to(root)).replace("\\", "/"): sha(p) for p in sorted(selected) if p.is_file()}
    write_json(root / REPORT_PATH / "DELIVERY_MANIFEST.json",
               {"experiment": "N46", "phase": "S", "decision": summary["decision"],
                "lock_sha256": summary["lock_sha256"], "artifact_sha256": files,
                "scope": "Lightweight evidence only; local selected-state identities checked separately by runner/DONE."})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    summary, outputs, records, _ = build_screen(root)
    report = root / REPORT_PATH
    report.mkdir(parents=True, exist_ok=True)
    write_json(report / "SCREEN_SUMMARY.json", summary)
    for name, rows in outputs.items():
        write_csv(report / name, rows)
    # Markdown is rendered from the saved machine-readable evidence, never separate manual numbers.
    saved = {name: read_csv(report / name) for name in outputs}
    (report / "N46_RESEARCH_REPORT.md").write_text(render_report(read_json(report / "SCREEN_SUMMARY.json"), saved),
                                                  encoding="utf-8")
    write_delivery_manifest(root, records, summary)
    print(json.dumps({"decision": summary["decision"], "core_completed": summary["core_completed"],
                      "core_expected": summary["core_expected"], "report": str(report / "N46_RESEARCH_REPORT.md")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()

