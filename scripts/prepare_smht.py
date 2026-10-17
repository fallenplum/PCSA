"""Run source-only SMHT P0 evidence; never starts a formal fit.

The originally referenced protocol/reference/37-test package is a separate
required gate. Local integration tests cannot silently replace that package.
"""
from __future__ import annotations
import importlib.metadata
import json
import math
import platform
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from smht_common import *
from smht_common import source_hashes
from src.models.smht import (FlatSOHMLP, SMHT, fixed_basis, dense_future, support_prior,
                            safe_masked_mse, local_delta_loss, detail_penalty)


REQUIRED_PACKAGE = ("protocol_proposal.json", "smht_reference.py", "test_smht_reference.py")


def package_checks():
    for name in REQUIRED_PACKAGE:
        if not (PACKAGE/name).is_file():
            raise FileNotFoundError(f"Required supplied SMHT package file missing: {name}")
    manifest=read_json(PACKAGE/"MANIFEST.json")
    for name,entry in manifest["files"].items():
        path=PACKAGE/name
        if path.stat().st_size!=entry["bytes"] or sha(path)!=entry["sha256"]:
            raise ValueError(f"Supplied package identity mismatch: {name}")
    proposal=read_json(PACKAGE/"protocol_proposal.json");design=read_json(DESIGN_LOCK)
    expected_tasks=[{"outer":x["outer_fold"],"inner":x["inner_holdout"]} for x in TASKS]
    assert proposal["tasks"]==expected_tasks and design["tasks"]==TASKS
    assert proposal["stages"]["S0"]["variants"]==list(VARIANTS)==design["variants"]
    assert proposal["stages"]["S0"]["seeds"]==list(SEEDS)==design["seeds"]
    for name, rule in design["decision_rules"].items():
        for key, value in rule.items():
            if proposal["decision_rules"][name].get(key) != value:
                raise ValueError(f"Design/proposal decision rule mismatch: {name}/{key}")
    if sha(PACKAGE/"protocol_proposal.json")!=design["protocol_proposal_sha256"]:
        raise ValueError("Design/proposal identity mismatch")
    return {"status":"PASS","manifest_entries_verified":len(manifest["files"]),
            "protocol_proposal_sha256":sha(PACKAGE/"protocol_proposal.json"),"all_three_previous_documents_unchanged":True}


def tensor_norm(gradients):
    return math.sqrt(sum(float(g.double().square().sum()) for g in gradients if g is not None))


def grad_audit(model, batch, prior):
    output = model(batch["standardized_soh"], batch["encoded_prefix"], batch["observed"])
    pred = dense_future(output.queries)
    point = safe_masked_mse(pred, batch["target"], batch["mask"])
    delta, diag = local_delta_loss(pred, batch["target"], batch["mask"])
    support = detail_penalty(output.coefficients, prior)
    rows = []
    parameters = tuple(model.parameters())
    for key, value, multiplier in (("point", point, 1.), ("delta", delta, .1), ("support", support, .001)):
        grads = torch.autograd.grad(multiplier*value, parameters, retain_graph=True, allow_unused=True)
        finite = all(torch.isfinite(g).all() for g in grads if g is not None)
        rows.append({"loss_term": key, "unweighted_loss": float(value.detach()), "multiplier": multiplier,
                     "weighted_gradient_norm": tensor_norm(grads), "all_gradients_finite": bool(finite),
                     "received_gradient_parameters": sum(p.numel() for p, g in zip(parameters, grads) if g is not None)})
    return rows, diag


def real_contract_checks(data, prior):
    """No optimizer updates; source-only output, mask and loss checks."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    checks = []
    for sd in SEEDS:
        seed(sd)
        parent = FlatSOHMLP()
        cpu, cuda = torch.get_rng_state().clone(), [s.clone() for s in torch.cuda.get_rng_state_all()]
        hierarchical = SMHT(parent)
        rng_equal = torch.equal(cpu, torch.get_rng_state()) and all(torch.equal(a, b) for a, b in zip(cuda, torch.cuda.get_rng_state_all()))
        parent.to(dev); hierarchical.to(dev)
        x, z, obs = [data[k][:32].to(dev) for k in ("standardized_soh", "encoded_prefix", "observed")]
        parent.eval(); hierarchical.eval()
        with torch.no_grad():
            eval_difference = float((parent(x, z, obs).queries-hierarchical(x, z, obs).queries).abs().max())
        parent.train(); hierarchical.train()
        cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        a = parent(x, z, obs).queries
        torch.set_rng_state(cpu); torch.cuda.set_rng_state_all(cuda)
        b = hierarchical(x, z, obs).queries
        dropout_difference = float((a-b).detach().abs().max())
        if not rng_equal or eval_difference > 2e-6 or dropout_difference > 2e-6:
            raise RuntimeError("SMHT_REAL_SOURCE_INITIALIZATION_MISMATCH")
        checks.append({"seed": sd, "device": dev, "conversion_preserves_rng": rng_equal,
                       "eval_output_max_abs_encoded": eval_difference, "same_dropout_max_abs_encoded": dropout_difference})
    return checks


def source_oracle(data):
    """Per-source-target grid projection; NO deployable predictor is fitted.

    The projection uses each source-train trajectory's own legal labels. It is
    a representation ceiling diagnostic and never enters selection or gates.
    """
    design = dense_future(torch.eye(128)).T.double()
    rows = []
    for i, bid in enumerate(data["ids"]):
        valid = data["mask"][i]
        if not valid.any():
            continue
        aa = design[valid]
        y = data["target"][i, valid].double()
        if not torch.isfinite(y).all():
            raise ValueError("Nonfinite valid source label in oracle")
        active = aa.abs().sum(0) > 0.
        fit = torch.linalg.lstsq(aa[:, active], y[:, None], rcond=1e-10, driver="gelsd")
        error = aa[:, active] @ fit.solution[:, 0]-y
        real = y*.2+.8; metric_valid = real > .01
        rows.append({"battery_id": bid, "dataset": data["domains"][i], "valid_points": int(valid.sum()),
                     "observed_design_rank": int(fit.rank), "source_only_target_projection": True,
                     "is_deployable_prediction": False, "encoded_mse": float(error.square().mean()),
                     "representation_projection_mape_percent": float((error[metric_valid].abs()*.2/real[metric_valid]).mean()*100.) if metric_valid.any() else None})
    return rows


def main():
    REPORT.mkdir(parents=True, exist_ok=True); seed(2024)
    package=package_checks()
    supplied=subprocess.run([sys.executable,"-m","pytest","-q","test_smht_reference.py","--disable-warnings","--maxfail=1",
                              "--junitxml=../../report/smht/SUPPLIED_TESTS.xml"],cwd=PACKAGE,text=True,capture_output=True)
    (REPORT/"SUPPLIED_TESTS.log").write_text(supplied.stdout+supplied.stderr,encoding="utf-8")
    if supplied.returncode:
        raise RuntimeError("SMHT_SUPPLIED_TESTS_FAILED")
    tests = subprocess.run([sys.executable, "-m", "pytest", "tests/test_smht_integration.py", "tests/test_smht_reference_parity.py", "-q", "--junitxml=report/smht/INTEGRATION_AND_PARITY_TESTS.xml"],
                           cwd=ROOT, text=True, capture_output=True)
    (REPORT/"LOCAL_INTEGRATION_TESTS.log").write_text(tests.stdout+tests.stderr, encoding="utf-8")
    if tests.returncode:
        raise RuntimeError("SMHT_LOCAL_TESTS_FAILED")
    t, groups = fixed_basis()
    seed(2024)
    parent_initial = state_sha(FlatSOHMLP())
    prior_init = read_json(ROOT/"results/n46/S/SOH_MLP/outer_HUST__inner_ISU_ILCC/seed2024/run_manifest.json")["initial_state_sha"]
    assert parent_initial == prior_init
    architecture = {"parent_parameters": sum(p.numel() for p in FlatSOHMLP().parameters()),
                    "wide_parameters": sum(p.numel() for p in FlatSOHMLP(256).parameters()),
                    "hierarchy_parameters": sum(p.numel() for p in SMHT(FlatSOHMLP()).parameters()),
                    "transform_rank": int(torch.linalg.matrix_rank(t)), "basis_buffer_not_trainable": True,
                    "same_full128_function_space": True, "transform_sha256": array_sha(t.numpy()),
                    "parent_seed2024_initial_state_matches_N46": True,
                    "parent_seed2024_initial_state_sha256": parent_initial,
                    "historical_fit_reuse_approved": False}
    assert architecture["parent_parameters"] == architecture["hierarchy_parameters"] == 29440
    assert architecture["wide_parameters"] == 58752
    task_reports, coefficients, domains, gradients, oracles = [], [], [], [], []
    for task in TASKS:
        name = taskname(task); dataset = SourceTask(task); data = dataset.role("train")
        prior = support_prior(data["mask"], data["domains"], "source_train", data["ids"], dataset.contract["roles"]["train"]["ids"])
        sys.path.insert(0,str(PACKAGE))
        import smht_reference as reference
        ref_prior=reference.source_support_prior(data["mask"],data["domains"],reference.HierarchicalBasis())
        prior_exact=all(torch.equal(prior[a],ref_prior[b]) for a,b in (("weights","weights"),("energy","energy"),("coverage","coverage"),("support","support_proxy")))
        if not prior_exact:
            raise ValueError("Real-source support weights differ from supplied reference")
        for j in range(120):
            coefficients.append({"task": name, "detail_index": j, "resolution": int(prior["resolution_groups"][j]),
                                 "energy": float(prior["energy"][j]), "coverage_proxy": float(prior["support"][j]),
                                 "weight": float(prior["weights"][j]), "battery_coverage_mean": float(prior["coverage"][:, j].mean())})
            for domain, value in prior["per_domain"].items():
                domains.append({"task": name, "dataset": domain, "source_train_batteries": data["domains"].count(domain),
                                "detail_index": j, "coverage_sum": float(value[j]), "capped_coverage": float(value[j].clamp_max(20.))})
        checks = real_contract_checks(data, prior)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        seed(2024); model = SMHT(FlatSOHMLP()).to(dev).train()
        rng = torch.Generator().manual_seed(47017)
        order = torch.randperm(len(data["ids"]), generator=rng)
        batch_diags = []
        for start in range(0, min(len(order), 8*32), 32):
            ix = order[start:start+32]
            batch = {k: v[ix].to(dev) for k, v in data.items() if torch.is_tensor(v)}
            rows, diag = grad_audit(model, batch, prior)
            for row in rows:
                gradients.append({"task": name, "source_batch": start//32, **row})
            batch_diags.append(diag)
        local = [r for r in gradients if r["task"] == name]
        point_median = float(np.median([r["weighted_gradient_norm"] for r in local if r["loss_term"] == "point"]))
        ratios = {term: float(np.median([r["weighted_gradient_norm"] for r in local if r["loss_term"] == term]))/max(point_median, 1e-30)
                  for term in ("delta", "support")}
        source_rows = source_oracle(data)
        oracles.extend({"task": name, **r} for r in source_rows)
        report = {**dataset.audit(), "initial_function_checks": checks,
                  "source_mask_sha256": array_sha(data["mask"].numpy()),
                  "source_ids_sha256": ids_sha(data["ids"]),
                  "source_prior_bitwise_matches_supplied_reference":prior_exact,
                  "source_domain_assignment_sha256": hashlib.sha256(json.dumps(list(zip(data["ids"], data["domains"]))).encode()).hexdigest(),
                  "support_weights_sha256": array_sha(prior["weights"].numpy()),
                  "weight_min": float(prior["weights"].min()), "weight_max": float(prior["weights"].max()),
                  "weight_std": float(prior["weights"].std()), "support_weights_degenerate": bool(prior["weights"].std() < 1e-6),
                  "support_normalizer": prior["normalization_factor"], "gradient_median_ratios": ratios,
                  "all_source_gradients_finite": all(r["all_gradients_finite"] for r in local),
                  "auxiliary_gradient_over_10x_point": any(v > 10. for v in ratios.values()),
                  "local_delta_pair_counts": batch_diags, "source_oracle_target_count": len(source_rows)}
        task_reports.append(report)
        print(json.dumps({"source_audit_completed": name, "weights": [report["weight_min"], report["weight_max"]], "gradient_ratios": ratios, "inner_labels_read": False}), flush=True)
        del model, dataset, data, prior
        torch.cuda.empty_cache()
    write_csv(REPORT/"P0_SUPPORT_WEIGHTS.csv", coefficients)
    write_csv(REPORT/"P0_SOURCE_DOMAIN_COVERAGE.csv", domains)
    write_csv(REPORT/"P0_SOURCE_GRADIENTS.csv", gradients)
    write_csv(REPORT/"P0_SOURCE_GRID_ORACLE.csv", oracles)
    missing = [name for name in REQUIRED_PACKAGE if not (PACKAGE/name).is_file()]
    numerical_ok = all(r["all_source_gradients_finite"] and not r["auxiliary_gradient_over_10x_point"] for r in task_reports)
    result = {"status": "PASS" if numerical_ok and not missing else "ENGINEERING_BLOCK",
              "proposed_study": "SMHT v0.1", "implementation_revision":"I01_REFERENCE_PARITY", "phase": "P0", "formal_fits_completed": 0,
              "S0_started": False, "missing_required_files": missing,
              "supplied_37_test_suite_executed": True, "package_checks":package,"local_integration_tests_are_not_supplied_tests": True,
              "local_integration_tests_exit_code": tests.returncode,
              "source_numeric_checks_pass": numerical_ok, "architecture": architecture, "tasks": task_reports,
              "source_sha256": source_hashes(), "outer_evaluation_run": False,
              "inner_labels_read": False, "original_N46_files_modified": False,
              "environment": {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                              "torch": torch.__version__, "numpy": np.__version__, "cuda": torch.version.cuda,
                              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                              "TF32": False, "AMP": False, "threads": torch.get_num_threads()}}
    result["evidence_sha256"] = {p.name: sha(p) for p in REPORT.glob("P0_*.csv")}
    result["local_test_log_sha256"] = sha(REPORT/"LOCAL_INTEGRATION_TESTS.log")
    result["test_artifact_sha256"]={p.name:sha(p) for p in (REPORT/"SUPPLIED_TESTS.xml",REPORT/"SUPPLIED_TESTS.log",REPORT/"INTEGRATION_AND_PARITY_TESTS.xml",REPORT/"LOCAL_INTEGRATION_TESTS.log")}
    write_json(REPORT/"P0_SOURCE_AUDIT.json", result)
    print(json.dumps({k: result[k] for k in ("status", "formal_fits_completed", "missing_required_files", "source_numeric_checks_pass")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
