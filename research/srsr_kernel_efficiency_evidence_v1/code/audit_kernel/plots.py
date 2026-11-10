"""Python/matplotlib local-kernel figures from supported public atlas arrays.

Figure contract
--------------
The atlas shows the executed local SSD operator and its response to common I/Q
scaling. Each source domain uses one deterministic checkpoint context, seed 31415,
phase 0 and head 0. Domain CALCE uses outer HUST; the other domains use outer
CALCE. Branch coefficient panels keep the learned state basis of that checkpoint.
The displayed magnitude is abs(mean signed K), because public arrays contain
signed means. It is never labelled mean(abs(K)). At least two source-validation
batteries must support a context; missing and insufficient domains remain shown.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np


DOMAINS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
ARMS = ("Vanilla-Mamba2-Flow", "SR-111")
SEED = 31415
PHASE = 0
HEAD = 0
MINIMUM_CELLS = 2


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "axes.linewidth": 0.6,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _rows(atlas):
    if isinstance(atlas, dict):
        atlas = atlas["atlas"]
    if not isinstance(atlas, list):
        raise TypeError("ATLAS_REQUIRES_ROWS_LIST_OR_ATLAS_FIELD")
    return atlas


def _index(rows):
    result = {}
    for row in rows:
        key = (row["domain"], row["fold"], int(row["seed"]), int(row["phase"]), row["arm"], float(row["scale"]))
        if key in result:
            raise ValueError("DUPLICATE_ATLAS_CHECKPOINT_CONTEXT")
        result[key] = row
    return result


def _selected(index, domain, arm, scale, fold=None):
    fold = fold or ("HUST" if domain == "CALCE" else "CALCE")
    row = index.get((domain, fold, SEED, PHASE, arm, float(scale)))
    if row is None:
        return None, "unavailable"
    if int(row["cell_record_phase_count"]) < MINIMUM_CELLS:
        return None, f"n < {MINIMUM_CELLS} cells"
    return row, None


def _kernel(row):
    values = np.asarray(row["kernel"], dtype=np.float64)
    support = np.asarray(row["pair_support"], dtype=np.float64)
    if values.shape != (4, 15, 15) or support.shape != (1, 15, 15):
        raise ValueError("PUBLIC_KERNEL_ATLAS_GEOMETRY_CHANGED")
    return np.ma.array(values[HEAD], mask=(support[0] <= 0) | ~np.tri(15, dtype=bool))


def _branch(row, name):
    values = np.asarray(row[name], dtype=np.float64)
    support = np.asarray(row["token_support"], dtype=np.float64)
    if values.shape != (15, 4) or support.shape != (15, 1):
        raise ValueError("PUBLIC_BRANCH_ATLAS_GEOMETRY_CHANGED")
    return np.ma.array(values, mask=np.broadcast_to(support <= 0, values.shape))


def _maximum(values):
    items = [float(np.ma.max(np.ma.abs(value))) for value in values if value is not None and value.count()]
    return max(items) if items and max(items) > 0 else 1.0


def _matrix_axis(axis, values, cmap, norm, branch=False):
    axis.imshow(values, origin="upper", interpolation="none", cmap=cmap, norm=norm, aspect="auto" if branch else "equal")
    axis.set_yticks([0, 7, 14], ["1", "8", "15"])
    axis.set_xticks([0, 1, 2, 3] if branch else [0, 7, 14], ["1", "2", "3", "4"] if branch else ["1", "8", "15"])
    axis.tick_params(length=2, width=0.5, pad=1, labelsize=6)
    for spine in axis.spines.values():
        spine.set_visible(False)


def _empty(axis, message):
    axis.text(0.5, 0.5, message, ha="center", va="center", color="#777777", fontsize=7, transform=axis.transAxes)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def _save(figure, output, stem):
    files = []
    for extension in ("svg", "png"):
        path = output / f"{stem}.{extension}"
        figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.06)
        files.append(path.name)
    plt.close(figure)
    return files


def plot_kernel(atlas, output):
    """Export a 10-domain operator atlas and three branch/operator figures.

    Returns a JSON-serializable figure manifest with exact context selections,
    support and unavailable rows. Public rows must already satisfy the caller's
    privacy release policy. No individual battery arrays enter this function.
    """
    _style()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    index = _index(_rows(atlas))
    sequential = plt.colormaps["Blues"].copy()
    sequential.set_bad("#eeeeee")
    signed = plt.colormaps["RdBu_r"].copy()
    signed.set_bad("#eeeeee")
    panels = []
    selected_contexts = []
    for domain in DOMAINS:
        domain_panels = []
        for arm in ARMS:
            row, reason = _selected(index, domain, arm, 1.0)
            domain_panels.append(np.ma.abs(_kernel(row)) if row is not None else None)
            selected_contexts.append(dict(domain=domain, fold="HUST" if domain == "CALCE" else "CALCE",
                seed=SEED, phase=PHASE, head=HEAD, arm=arm,
                cells=int(row["cell_record_phase_count"]) if row is not None else None, status=reason or "PLOTTED"))
        for arm in ARMS:
            original, original_reason = _selected(index, domain, arm, 1.0)
            changed, changed_reason = _selected(index, domain, arm, 2.0)
            if original is not None and changed is not None:
                np.testing.assert_array_equal(original["pair_support"], changed["pair_support"])
                domain_panels.append(np.ma.abs(_kernel(changed) - _kernel(original)))
            else:
                domain_panels.append(None)
        panels.append(domain_panels)
    magnitude_max = _maximum([row[column] for row in panels for column in (0, 1)])
    difference_max = _maximum([row[column] for row in panels for column in (2, 3)])
    magnitude_norm = Normalize(0.0, magnitude_max)
    difference_norm = Normalize(0.0, difference_max)
    figure, axes = plt.subplots(10, 4, figsize=(7.2, 12.5))
    figure.subplots_adjust(left=0.14, right=0.89, top=0.94, bottom=0.075, hspace=0.27, wspace=0.3)
    titles = ("PM16\n|mean signed K|", "SR-111\n|mean signed K|", "PM16\n|mean K(2X) − mean K(X)|", "SR-111\n|mean K(2X) − mean K(X)|")
    for row_index, domain in enumerate(DOMAINS):
        for column in range(4):
            axis = axes[row_index, column]
            values = panels[row_index][column]
            if values is None:
                arm = ARMS[column % 2]
                _, reason = _selected(index, domain, arm, 1.0)
                _empty(axis, reason or "paired scale unavailable")
            else:
                _matrix_axis(axis, values, sequential, magnitude_norm if column < 2 else difference_norm)
                if row_index < 9:
                    axis.set_xticklabels([])
                if column > 0:
                    axis.set_yticklabels([])
            if row_index == 0:
                axis.set_title(titles[column], pad=8, fontsize=7.4)
        axes[row_index, 0].set_ylabel(domain.replace("_", " "), labelpad=25, rotation=0, va="center", ha="right", fontsize=7)
    axes[-1, 0].set_xlabel("Source patch j")
    axes[-1, 2].set_xlabel("Source patch j")
    figure.suptitle("Local selection kernels across source domains", fontsize=10, y=0.988)
    bar1 = figure.add_axes([0.925, 0.55, 0.014, 0.26])
    bar2 = figure.add_axes([0.925, 0.2, 0.014, 0.26])
    figure.colorbar(matplotlib.cm.ScalarMappable(norm=magnitude_norm, cmap=sequential), cax=bar1, label="Kernel magnitude")
    figure.colorbar(matplotlib.cm.ScalarMappable(norm=difference_norm, cmap=sequential), cax=bar2, label="Change magnitude")
    figure.text(0.14, 0.045,
        "One fixed checkpoint context per domain; seed 31415, phase 0, head 0. Rows are target patches t.\n"
        "Fixed outer fold CALCE, except CALCE observations use outer HUST.\n"
        "Mean signed coefficients precede absolute value. Unsupported positions are grey.", fontsize=6.5, va="top")
    files = _save(figure, output, "local_kernel_source_atlas")

    representative_contexts = []
    for domain in ("HUST", "MATR", "RWTH"):
        rows = []
        for arm in ARMS:
            row, reason = _selected(index, domain, arm, 1.0, fold="CALCE")
            representative_contexts.append(dict(domain=domain, fold="CALCE", seed=SEED, phase=PHASE,
                arm=arm, cells=int(row["cell_record_phase_count"]) if row is not None else None, status=reason or "PLOTTED"))
            rows.append((row, reason))
        figure, axes = plt.subplots(2, 4, figsize=(7.2, 4.5))
        figure.subplots_adjust(left=0.11, right=0.96, top=0.82, bottom=0.28, hspace=0.5, wspace=0.8)
        matrices = [[_branch(row, field) for field in ("delta", "B", "C")] + [_kernel(row)]
                    if row is not None else [None] * 4 for row, _ in rows]
        for column in range(4):
            maximum = _maximum([matrices[row][column] for row in range(2)])
            norm = Normalize(0.0, maximum) if column == 0 else TwoSlopeNorm(vmin=-maximum, vcenter=0.0, vmax=maximum)
            cmap = sequential if column == 0 else signed
            for row_index, (row, reason) in enumerate(rows):
                axis = axes[row_index, column]
                values = matrices[row_index][column]
                if values is None:
                    _empty(axis, reason)
                else:
                    _matrix_axis(axis, values, cmap, norm, branch=column < 3)
                if row_index == 0:
                    axis.set_title(("Δ by head", "B coefficients", "C coefficients", "Signed K, head 0")[column], fontsize=8)
                if column == 0:
                    axis.set_ylabel(("PM16", "SR-111")[row_index], rotation=0, ha="right", va="center", labelpad=15, fontsize=8)
                if row_index == 1:
                    axis.set_xlabel("Head" if column == 0 else "State coordinate" if column < 3 else "Source patch j", fontsize=6.5)
            colorbar = figure.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                ax=axes[:, column].tolist(), location="right", fraction=0.04, pad=0.06, shrink=0.85)
            colorbar.ax.tick_params(labelsize=5, length=2)
        figure.suptitle(f"{domain.replace('_', ' ')} source observations", fontsize=11, y=0.98)
        figure.text(0.11, 0.895, "Fixed outer fold CALCE · seed 31415 · phase 0 · eight registered record positions", fontsize=7)
        count_text = ", ".join(f"{('PM16', 'SR-111')[i]} n={row['cell_record_phase_count']}" if row is not None else f"{('PM16', 'SR-111')[i]} unsupported" for i, (row, _) in enumerate(rows))
        figure.text(0.11, 0.195,
            count_text + " source-validation batteries. Vertical position denotes patch t.\n"
            "B and C use each checkpoint's learned state coordinates. Signed K excludes the D skip,\n"
            "gated normalization, output projection and residual. Coefficients are supported signed means.",
            fontsize=6.5, va="top")
        files.extend(_save(figure, output, f"local_branches_{domain}"))

    manifest = dict(
        status="FIGURES_EXPORTED", backend="Python/matplotlib", files=files,
        atlas_quantity="abs(mean signed K), and abs(mean signed K_scaled minus mean signed K_original)",
        across_checkpoint_averaging=False, fixed_seed=SEED, fixed_phase=PHASE, fixed_head=HEAD,
        minimum_context_cells=MINIMUM_CELLS, selected_contexts=selected_contexts,
        representative_contexts=representative_contexts,
        records=[1, 5, 10, 20, 40, 60, 80, 100],
        source_contexts_independent_batteries=False,
        support_statement="Counts describe batteries within a model/source context; repeated source contexts are not independent batteries.",
    )
    (output / "kernel_figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
    plot_kernel(payload.get("atlas", payload), args.output)
