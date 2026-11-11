"""Finite synthetic regression checks; no research data or optimizer calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

import plots
from scoring import (
    DOMAIN_COUNTS,
    QUERY,
    average_seeds,
    example_selection,
    load_native,
    native_decode,
    score_unit,
    select_baselines,
    verify_samba_numerical_certificate,
)


def fixture(path):
    query = np.stack((np.linspace(0.1, -0.5, 128), np.linspace(0.2, -0.7, 128)))
    dense = np.stack([np.interp(np.arange(1, 5001), QUERY, row) for row in query])
    labels = np.tile(np.linspace(0.3, -0.8, 5000), (2, 1)).astype(np.float32)
    mask = np.ones((2, 5000), dtype=bool)
    mask[:, :100] = False
    mask[:, 300:310] = False
    mask[:, 1500:] = False
    np.savez_compressed(
        path,
        prediction=dense,
        queries=query,
        target_encoded=labels,
        score_mask=mask,
        ids=np.array(["fixture_A.pkl", "fixture_B.pkl"]),
        domains=np.array(["HUST", "HUST"]),
        query_records=QUERY,
        scaler_sha256=np.array("f" * 64),
        learned_anchor=np.array([0.12, 0.24]),
        anchor_label_encoded=np.array([0.3, 0.3], dtype=np.float32),
        anchor_capacity_state=np.array([1, 2], dtype=np.uint8),
    )


def run_checks():
    checks = {}
    with tempfile.TemporaryDirectory(
        prefix="pcsa_visualization_fixture_", dir=Path(__file__).resolve().parent
    ) as temporary:
        root = Path(temporary).resolve(strict=True)
        path = root / "target.npz"
        fixture(path)
        data = load_native(
            dict(archive_path=str(path), fold="HUST"),
            ["fixture_A.pkl", "fixture_B.pkl"],
        )
        rows, components = score_unit(data, "SR-111", "HUST", 31415, 1000)
        checks["masked_holes_retained"] = not data["mask"][:, 300:310].any()
        checks["source_range_partition_counts"] = all(
            sum(
                r["points"]
                for r in rows
                if r["id"] == identity
                and r["window"]
                in ("inside_source_query_range", "outside_source_query_range")
            )
            == next(
                r["points"]
                for r in rows
                if r["id"] == identity and r["window"] == "full"
            )
            for identity in data["ids"]
        )
        checks["invalid_anchor_excluded_only_from_decomposition"] = len(
            {r["id"] for r in rows}
        ) == 2 and {r["id"] for r in components} == {"fixture_A.pkl"}
        full = next(
            r for r in rows if r["id"] == "fixture_A.pkl" and r["window"] == "full"
        )
        support = data["mask"][0]
        error = data["prediction"][0, support] - data["target"][0, support]
        checks["native_mae_independent"] = (
            abs(full["MAE"] - float(np.abs(error).sum() / support.sum())) < 1e-15
        )
        checks["native_rmse_independent"] = (
            abs(full["RMSE"] - float(np.sqrt(np.square(error).sum() / support.sum())))
            < 1e-15
        )
        component = next(r for r in components if r["window"] == "full")
        checks["mse_anchor_delta_cross_identity"] = (
            abs(
                component["trajectory_mse"]
                - (
                    component["anchor_squared_error"]
                    + component["delta_mse"]
                    + component["anchor_delta_cross_term"]
                )
            )
            < 1e-12
        )
        checks["anchor_not_query101"] = not np.array_equal(
            data["anchor_prediction"], data["prediction"][:, 100]
        )
        wrong_cohort_rejected = False
        try:
            load_native(
                dict(archive_path=str(path), fold="HUST"),
                ["other.pkl", "fixture_B.pkl"],
            )
        except RuntimeError:
            wrong_cohort_rejected = True
        checks["wrong_cohort_rejected"] = wrong_cohort_rejected
        tripled = []
        for seed in (31415, 2024, 1234):
            tripled.extend(dict(row, seed=seed) for row in rows)
        averaged = average_seeds(tripled)
        checks["risk_seed_average_not_prediction_average"] = (
            len(averaged) == len(rows)
            and abs(averaged[0]["MAE"] - rows[0]["MAE"]) < 1e-15
        )
        fake_models = [
            dict(name=name, role="baseline")
            for name in ("B6", "B5", "B4", "B3", "B2", "B1")
        ]
        risks = [
            dict(model=m["name"], window="full", complete_ten_domains=True, MAPE=index)
            for index, m in enumerate(fake_models)
        ]
        selected, _ = select_baselines(risks, fake_models)
        checks["ranking_uses_scores_not_model_names"] = selected == [
            "B6",
            "B5",
            "B4",
            "B3",
            "B2",
        ]
        cohort = {
            d: [f"fixture_{d}_{i}.pkl" for i in range(n)]
            for d, n in DOMAIN_COUNTS.items()
        }
        chosen = example_selection(cohort)
        checks["fixed_29_examples_order_independent"] = len(
            chosen
        ) == 29 and chosen == example_selection(
            {d: list(reversed(v)) for d, v in cohort.items()}
        )
        models = ["SR-111", "B1", "B2", "B3", "B4", "B5"]
        cell = {
            m: dict(
                target=data["target"][0],
                mask=data["mask"][0],
                prediction_by_seed=np.stack([data["prediction"][0]] * 3),
            )
            for m in models
        }
        plots.style()
        fig, ax = plots.plt.subplots(figsize=(7.2, 3.8))
        plots.draw_trajectory(ax, cell, models, "HUST", 1)
        true_line = ax.lines[0].get_ydata()
        checks["truth_plot_breaks_mask_holes"] = np.isnan(true_line[300:310]).all()
        checks["prediction_curve_not_false_missing"] = np.isfinite(
            ax.lines[1].get_ydata()[300:310]
        ).all()
        fig.savefig(root / "synthetic_trajectory.png", dpi=80)
        plots.plt.close(fig)
        samba_units = [
            dict(receipt=dict(sha256=f"{index:064x}")) for index in range(30)
        ]
        certificate = dict(
            status="PASS",
            numerical_algorithm_sha256="f" * 64,
            target_evaluation_receipt_sha256={
                str(index): unit["receipt"]["sha256"]
                for index, unit in enumerate(samba_units)
            },
        )
        checks["samba_complete_30_common_algorithm_accepted"] = (
            verify_samba_numerical_certificate(certificate, samba_units) == "f" * 64
        )
        approval_rejected = incomplete_rejected = False
        try:
            verify_samba_numerical_certificate(
                dict(certificate, status="APPROVED"), samba_units
            )
        except RuntimeError:
            approval_rejected = True
        try:
            verify_samba_numerical_certificate(certificate, samba_units[:29])
        except RuntimeError:
            incomplete_rejected = True
        checks["samba_authorization_is_not_gpu_acceptance"] = approval_rejected
        checks["samba_29_not_eligible"] = incomplete_rejected
    checks = {key: bool(value) for key, value in checks.items()}
    return dict(
        status="PASS" if all(checks.values()) else "FAIL",
        checks=checks,
        real_battery_files_read=0,
        training_updates=0,
        plots_generated_from_real_data=0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_checks()
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
