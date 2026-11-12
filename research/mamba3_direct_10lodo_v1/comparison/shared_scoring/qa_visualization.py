"""Check complete public figures and the private 576-cell trajectory deliverables."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import pymupdf

from scoring import DOMAIN_COUNTS, DOMAINS, file_sha, read_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public-root", type=Path, required=True)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    public = args.public_root
    private = args.private_root
    summary = read_json(public / "PUBLIC_SUMMARY.json")
    replay = read_json(public / "ARRAY_REPLAY_AUTHENTICATION.json")
    curves = read_json(public / "DOMAIN_MEAN_TRAJECTORY_DATA.json")
    metadata = read_json(public / "DOMAIN_METADATA_RISK_OVERVIEW.json")
    examples = read_json(private / "EXAMPLE29_SELECTION_PRIVATE.json")["cells"]
    images = list((private / "trajectories/individual_png").glob("*.png"))
    counts = Counter(
        next(d for d in DOMAINS if p.name.startswith(d + "_")) for p in images
    )
    pdfs = {
        p.name: len(pymupdf.open(p)) for p in (private / "trajectories").glob("*.pdf")
    }
    figure_files = list((public / "figures").glob("*"))
    checks = {
        "complete_candidate_matrix_units": replay["units"]
        == (len(summary["ranking"]) + 1) * 30,
        "all_native_metric_replays_exact": max(
            r["maximum_native_metric_difference"] for r in replay["arrays"]
        )
        == 0,
        "selected_main_plus5": len(summary["figure_models"]) == 6
        and summary["figure_models"][0] == "SR-111",
        "private_576_pngs": len(images) == 576 and dict(counts) == DOMAIN_COUNTS,
        "private_29_examples": len(examples) == 29,
        "private_atlas_pages": pdfs
        == {"examples29_trajectory_atlas.pdf": 5, "all576_trajectory_atlas.pdf": 96},
        "public_17_figure_families_3formats": len(figure_files) == 51,
        "public_10_domain_trajectories": len(curves["domain_arrays"]) == 10,
        "public_180_selected_arrays_bound": len(curves["selected_arrays"]) == 180,
        "metadata_risk_10_domains": len(metadata["domains"]) == 10,
        "metadata_risk_source_summary_binding": metadata["risk_summary_sha256"]
        == file_sha(public / "PUBLIC_SUMMARY.json"),
        "public_all_svg_editable_text": all(
            "<text" in p.read_text(encoding="utf-8")
            for p in (public / "figures").glob("*.svg")
        ),
    }
    low_support_hidden = True
    bounds_consistent = True
    support_totals = True
    for domain in curves["domain_arrays"]:
        n = np.asarray(domain["n_cells"])
        observed = np.asarray(domain["observed_mean"], dtype=float)
        support_totals &= int(n.max()) <= DOMAIN_COUNTS[domain["domain"]]
        low_support_hidden &= bool(np.isnan(observed[n < 2]).all())
        for model in curves["models"]:
            row = domain["models"][model]
            mean = np.asarray(row["mean"], dtype=float)
            low = np.asarray(row["seed_min"], dtype=float)
            high = np.asarray(row["seed_max"], dtype=float)
            low_support_hidden &= bool(
                np.isnan(mean[n < 2]).all()
                and np.isnan(low[n < 2]).all()
                and np.isnan(high[n < 2]).all()
            )
            keep = n >= 2
            bounds_consistent &= bool(
                (low[keep] <= mean[keep] + 1e-14).all()
                and (mean[keep] <= high[keep] + 1e-14).all()
            )
    checks["n1_trajectory_values_private_all_n_retained"] = bool(low_support_hidden)
    checks["domain_seed_spread_bounds"] = bool(bounds_consistent)
    checks["domain_n_support_bound"] = bool(support_totals)
    public_files = [
        p
        for p in public.glob("*")
        if p.suffix.lower() in (".json", ".csv", ".md")
        and p.resolve() != args.output.resolve()
    ]
    checks["public_no_individual_file_names_or_absolute_windows_paths"] = all(
        not re.search(
            r"\b[A-Za-z]:[\\/]|(?:CALCE|HUST|MATR|Stanford|ISU-ILCC|Tongji|SNL|RWTH|MICH|UL-PUR)_[^\s\"/]*\.pkl",
            p.read_text(encoding="utf-8-sig"),
        )
        for p in public_files
    )
    image_valid = True
    for path in images:
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception:
            image_valid = False
    checks["all_576_private_pngs_decodable"] = image_valid
    result = dict(
        status="PASS" if all(checks.values()) else "FAIL",
        checks=checks,
        scientific_scope=summary["status"],
        public_figure_families=17,
        private_pngs=576,
        private_domain_counts=dict(counts),
        private_pdf_pages=pdfs,
        public_artifact_sha256={p.name: file_sha(p) for p in public_files},
        public_figure_sha256={p.name: file_sha(p) for p in figure_files},
        private_atlas_sha256={
            p.name: file_sha(p) for p in (private / "trajectories").glob("*.pdf")
        },
        individual_values_published=False,
        training_updates=0,
    )
    write_json(args.output, result)
    print(json.dumps(dict(status=result["status"], checks=checks)))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
