"""Pure paired aggregation/gates for the predeclared Z/C/F input probe.

No files, model calls, fitting, resampling, threshold selection or data access.
Pointwise target/mask identity must be verified by the separate finalizer.
"""
from __future__ import annotations

import math
from numbers import Integral, Real

from .reference_transfer_analysis import METRICS, TASKS, WINDOWS, relative_gain


GROUPS = ("H", "H_STRONG", "RIDGE", "Z", "C", "F")
CONTROLS = ("H_STRONG", "Z", "C")
GATE_SPEC = {
    "minimum_relative_full_mae_gain": .02,
    "minimum_favorable_domains_simultaneously": 7,
    "minimum_favorable_tasks_simultaneously": 3,
    "minimum_macro_paired_battery_improvement_fraction": .55,
    "maximum_relative_near_mae_harm": .02,
    "full_rmse_must_not_worsen": True,
    "controls": list(CONTROLS),
    "candidate": "F",
    "registered_domains": 10,
    "registered_tasks": 4,
    "required_windows": ["full", "near_100_150"],
    "ridge_near_is_reported_but_not_a_promotion_gate": True,
}


class AnalysisError(ValueError):
    pass


def _need(condition, reason):
    if not condition:
        raise AnalysisError(reason)


def _mean(values):
    values = [float(v) for v in values if v is not None]
    return math.fsum(values) / len(values) if values else None


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


class Audit:
    def __init__(self, records, folds, seeds):
        self.seeds = tuple(seeds)
        _need(self.seeds in ((42,), (3407,), (42, 3407)), "REGISTERED_SEED_SCOPE_REQUIRED")
        folds, records = tuple(folds), tuple(records)
        self.folds = {}
        _need(len(folds) == 32, "EXACT_32_FOLDS_REQUIRED")
        for fold in folds:
            fid, task, domain = (fold.get(k) for k in ("fold_id", "task", "held_domain"))
            _need(isinstance(fid, str) and bool(fid) and fid not in self.folds and task in TASKS
                  and isinstance(domain, str) and domain, "INVALID_OR_DUPLICATE_FOLD")
            self.folds[fid] = fold
        _need(all(sum(f["task"] == t for f in folds) == 8 and
                  len({f["held_domain"] for f in folds if f["task"] == t}) == 8
                  for t in TASKS), "EIGHT_DISTINCT_FOLDS_PER_TASK_REQUIRED")
        self.domains = sorted({f["held_domain"] for f in folds})
        _need(len(self.domains) == 10, "TEN_DISTINCT_DOMAINS_REQUIRED")
        expected = {(fid, group, seed) for fid in self.folds for group in GROUPS
                    for seed in ((None,) if group == "RIDGE" else self.seeds)}
        _need(len(records) == len(expected), "EXACT_REGISTERED_RECORD_SET_REQUIRED")
        self.records, self.support, self.fold_metrics = {}, {}, {}
        task_batteries, global_domains = {}, {}
        for record in records:
            fid, group, seed = (record.get(k) for k in ("fold_id", "group", "seed"))
            key = (fid, group, seed)
            _need(key in expected and key not in self.records and
                  (seed is None if group == "RIDGE" else
                   isinstance(seed, Integral) and not isinstance(seed, bool)),
                  "DUPLICATE_OR_UNREGISTERED_RECORD")
            fold = self.folds[fid]
            _need(record.get("task") == fold["task"] and
                  record.get("held_domain") == fold["held_domain"], "RECORD_FOLD_MISMATCH")
            rows = record.get("cells")
            _need(isinstance(rows, (list, tuple)) and rows, "NONEMPTY_CELL_ROWS_REQUIRED")
            parsed = {}
            for row in rows:
                uid, domain, window, count = (row.get(k) for k in
                                             ("battery_id", "domain", "horizon", "support"))
                _need(isinstance(uid, str) and uid and domain == fold["held_domain"] and
                      window in WINDOWS and (uid, window) not in parsed, "CELL_OR_WINDOW_MISMATCH")
                _need(isinstance(count, Integral) and not isinstance(count, bool) and
                      0 <= count <= WINDOWS[window][1] - WINDOWS[window][0], "INVALID_SUPPORT")
                if count:
                    _need(all(_finite(row.get(m)) for m in METRICS), "NONFINITE_SUPPORTED_METRIC")
                    _need(all(row[m] >= 0 for m in METRICS if m not in ("bias", "cross_term")) and
                          row["negative_prediction_fraction"] <= 1, "INVALID_RISK")
                parsed[uid, window] = row
            ids = {uid for uid, _ in parsed}
            _need(len(parsed) == len(ids) * len(WINDOWS), "MISSING_CELL_WINDOWS")
            if "roles" in fold:
                _need(ids == set(fold["roles"]["held"]), "LOCKED_HELD_COHORT_MISMATCH")
            if "role_counts" in fold:
                _need(len(ids) == fold["role_counts"]["held"], "HELD_COUNT_MISMATCH")
            for uid in ids:
                _need(all(parsed[uid, h]["support"] <= parsed[uid, "full"]["support"]
                          for h in WINDOWS), "WINDOW_SUPPORT_EXCEEDS_FULL")
                task_key = (fold["task"], uid)
                _need(task_key not in task_batteries or task_batteries[task_key] == fid,
                      "BATTERY_REPEATED_WITHIN_TASK")
                _need(uid not in global_domains or global_domains[uid] == fold["held_domain"],
                      "BATTERY_DOMAIN_CHANGED")
                task_batteries[task_key], global_domains[uid] = fid, fold["held_domain"]
            support = {(uid, h): row["support"] for (uid, h), row in parsed.items()}
            _need(fid not in self.support or self.support[fid] == support,
                  "PAIRED_COHORT_OR_SUPPORT_CHANGED")
            self.support[fid] = support
            self.records[key] = parsed
            for h in WINDOWS:
                present = [r for (uid, w), r in parsed.items() if w == h and r["support"]]
                self.fold_metrics[fid, group, seed, h] = {
                    metric: _mean(r[metric] for r in present) for metric in METRICS}
        _need(set(self.records) == expected, "MISSING_REGISTERED_RECORD")

    def aggregate(self, group, window, *, task=None, domain=None):
        _need(group in GROUPS and window in WINDOWS, "UNREGISTERED_SUMMARY")
        fids = [fid for fid, f in self.folds.items() if
                (task is None or f["task"] == task) and
                (domain is None or f["held_domain"] == domain)]
        _need(bool(fids), "EMPTY_SUMMARY_COHORT")
        tasks = sorted({self.folds[fid]["task"] for fid in fids})
        seeds = (None,) if group == "RIDGE" else self.seeds
        return {metric: _mean(
            _mean(_mean(self.fold_metrics[fid, group, seed, window][metric]
                        for fid in fids if self.folds[fid]["task"] == t) for t in tasks)
            for seed in seeds) for metric in METRICS}

    def battery_pair(self, control, window="full"):
        per_fold, improved, total = {}, 0, 0
        for fid in self.folds:
            uids = sorted({uid for uid, h in self.support[fid]
                           if h == window and self.support[fid][uid, h]})
            indicators = []
            for uid in uids:
                c_seeds = (None,) if control == "RIDGE" else self.seeds
                c = _mean(self.records[fid, control, s][uid, window]["mae"] for s in c_seeds)
                f = _mean(self.records[fid, "F", s][uid, window]["mae"] for s in self.seeds)
                favorable = f < c
                indicators.append(int(favorable))
                improved += favorable
                total += 1
            per_fold[fid] = _mean(indicators)
        macro = _mean(_mean(v for fid, v in per_fold.items() if self.folds[fid]["task"] == t)
                      for t in TASKS)
        return {"macro_fraction": macro, "improved_task_fold_appearances": improved,
                "supported_task_fold_appearances": total,
                "raw_appearance_fraction": improved / total if total else None,
                "seed_risks_averaged_before_indicator": True}

    def support_summary(self, window, *, task=None, domain=None):
        fids = [fid for fid, fold in self.folds.items() if
                (task is None or fold["task"] == task) and
                (domain is None or fold["held_domain"] == domain)]
        rows = [(fid, uid, count) for fid in fids for (uid, h), count in self.support[fid].items()
                if h == window and count]
        return {"supported_folds": len({fid for fid, _, _ in rows}),
                "unique_battery_count": len({uid for _, uid, _ in rows}),
                "task_fold_battery_appearances": len(rows),
                "point_occurrences_across_task_folds": sum(count for _, _, count in rows),
                "seeds_not_duplicated": True}

    def result(self):
        full = {g: self.aggregate(g, "full") for g in GROUPS}
        near = {g: self.aggregate(g, "near_100_150") for g in GROUPS}
        domain = {d: {g: self.aggregate(g, "full", domain=d) for g in GROUPS} for d in self.domains}
        task = {t: {g: self.aggregate(g, "full", task=t) for g in GROUPS} for t in TASKS}
        pairs = {c: self.battery_pair(c) for c in GROUPS if c != "F"}
        checks = {}
        for control in CONTROLS:
            gain = relative_gain(full[control]["mae"], full["F"]["mae"])
            near_gain = relative_gain(near[control]["mae"], near["F"]["mae"])
            checks[f"full_gain_vs_{control}"] = (gain is not None and
                gain >= GATE_SPEC["minimum_relative_full_mae_gain"])
            checks[f"near_nonharm_vs_{control}"] = (near_gain is not None and
                near_gain >= -GATE_SPEC["maximum_relative_near_mae_harm"])
            checks[f"full_rmse_vs_{control}"] = (full["F"]["rmse"] is not None and
                full[control]["rmse"] is not None and full["F"]["rmse"] <= full[control]["rmse"])
            checks[f"battery_fraction_vs_{control}"] = (
                pairs[control]["macro_fraction"] is not None and pairs[control]["macro_fraction"] >=
                GATE_SPEC["minimum_macro_paired_battery_improvement_fraction"])
        favorable_domains = [d for d in self.domains if all(
            domain[d]["F"]["mae"] is not None and domain[d][c]["mae"] is not None and
            domain[d]["F"]["mae"] < domain[d][c]["mae"] for c in CONTROLS)]
        favorable_tasks = [t for t in TASKS if all(
            task[t]["F"]["mae"] is not None and task[t][c]["mae"] is not None and
            task[t]["F"]["mae"] < task[t][c]["mae"] for c in CONTROLS)]
        checks["seven_simultaneous_domains"] = (len(favorable_domains) >=
            GATE_SPEC["minimum_favorable_domains_simultaneously"])
        checks["three_simultaneous_tasks"] = (len(favorable_tasks) >=
            GATE_SPEC["minimum_favorable_tasks_simultaneously"])
        checks["required_support_all_folds"] = all(
            self.fold_metrics[fid, "F", self.seeds[0], window]["mae"] is not None
            for fid in self.folds for window in GATE_SPEC["required_windows"])
        return {"seeds": list(self.seeds), "gate_spec": GATE_SPEC,
                "gate": {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
                         "simultaneously_favorable_domains": favorable_domains,
                         "simultaneously_favorable_tasks": favorable_tasks,
                         "scope": "metric_gate_only_execution_barriers_verified_separately"},
                "full": full, "near": near, "domains_full": domain, "tasks_full": task,
                "battery_pairs": pairs,
                "windows": {h: {g: self.aggregate(g, h) for g in GROUPS} for h in WINDOWS},
                "support": {h: self.support_summary(h) for h in WINDOWS},
                "domains_windows": {d: {h: {"metrics": {g: self.aggregate(g, h, domain=d)
                    for g in GROUPS}, "support": self.support_summary(h, domain=d)} for h in WINDOWS}
                    for d in self.domains},
                "tasks_windows": {t: {h: {"metrics": {g: self.aggregate(g, h, task=t)
                    for g in GROUPS}, "support": self.support_summary(h, task=t)} for h in WINDOWS}
                    for t in TASKS}}


def summarize(records, folds, *, seeds):
    records, folds, seeds = tuple(records), tuple(folds), tuple(seeds)
    result = Audit(records, folds, seeds).result()
    if len(seeds) == 2:
        per_seed = {str(s): Audit([r for r in records if r["seed"] in (None, s)], folds, (s,)).result()
                    for s in seeds}
        result["per_seed"] = per_seed
        result["gate"]["checks"]["each_registered_seed_passes"] = all(
            value["gate"]["status"] == "PASS" for value in per_seed.values())
        result["gate"]["status"] = ("PASS" if all(result["gate"]["checks"].values()) else "FAIL")
    return result
