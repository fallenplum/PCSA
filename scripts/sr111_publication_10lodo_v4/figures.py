"""Generate manuscript figures from identity-bound inputs and saved predictions."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.sr111_physical_view_v1 import common as original, views
from . import common as c

COLORS = dict(F_phys="#11644d", F0="#b16b37", O="#3e526d",
              **{"Mamba3-Direct": "#8c4893", "TimeV2": "#547889"})
PUBLIC = c.REPORT / "paper" / "figures"
PRIVATE = c.PRIVATE / "figures"


def save(figure, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        figure.savefig(folder / f"{name}.{suffix}", dpi=220, bbox_inches="tight", pad_inches=.16)
    plt.close(figure)


def architecture():
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    ax.set(xlim=(0, 12), ylim=(0, 6))
    ax.axis("off")
    nodes = {
        "input": (6, 5.55, "Early VIQ + point mask"),
        "raw": (2, 4.4, "Raw view R\nShared patch embedding"),
        "ref": (6, 4.4, "Self-referenced view N\nShared patch embedding"),
        "physical": (10, 4.4, "Window charge + early drift\nphysical mask"),
        "adapter": (10, 3.05, "Masked 30 → 64 adapter"),
        "sum": (6, 3.05, "P = N token + residual"),
        "fuse": (6, 2.05, "U = R token + Linear([R token, P])"),
        "local": (6, 1.12, "Local Mamba → phase pooling → cross-record Mamba"),
        "out": (6, .24, "Mean + last → predicted anchor and r16 Flow → future SOH"),
    }
    edges = (
        ("input","raw"), ("input","ref"), ("input","physical"), ("ref","sum"),
        ("physical","adapter"), ("adapter","sum"), ("raw","fuse"), ("sum","fuse"),
        ("fuse","local"), ("local","out"),
    )
    boxes = {}
    for key, (x, y, label) in nodes.items():
        accent = key in ("physical", "adapter", "sum", "fuse")
        box = ax.text(x, y, label, ha="center", va="center", fontsize=10.5, linespacing=1.3,
                bbox=dict(boxstyle="round,pad=.55", facecolor="#e4f2ec" if accent else "#f3f5f8",
                          edgecolor="#11644d" if accent else "#64748b", linewidth=1.2))
        boxes[key] = box.get_bbox_patch()
    fig.canvas.draw()
    for start, end in edges:
        ax.annotate("", xy=nodes[end][:2], xytext=nodes[start][:2],
                    arrowprops=dict(arrowstyle="-|>", color="#7a8690", linewidth=1.3,
                        patchA=boxes[start], patchB=boxes[end], shrinkA=3, shrinkB=3))
    save(fig, PUBLIC, "fig1_architecture")


def physical_example():
    binding = original.read(c.path_setting("PCSA_V4_ORIGINAL") /
                           ".cache/sr111_physical_view_v1/DATA_DISCOVERY_PRIVATE.json")
    domain = "MATR"
    ids = sorted((name for name, entry in binding["cells"].items() if entry["domain"] == domain),
                 key=lambda name: sha256(f"20261111|{domain}|{name}".encode()).hexdigest())
    voltage = np.arange(51) * .1
    selected = None
    for rank, name in enumerate(ids, 1):
        values, mask = original.load_physical(name, binding)
        obs = views.construct_physical_view(values, mask)
        for phase in range(2):
            counts = obs["bin_valid"][:, phase].sum(1)
            early = np.flatnonzero(counts[:20])
            later = np.flatnonzero(counts[20:]) + 20
            if len(early) and len(later):
                selected = rank, phase, (int(early[0]), int(later[-1]))
                break
        if selected:
            break
    if not selected:
        raise ValueError("No fixed-order observable example has early and later support")
    rank, phase, records = selected
    fig, axes = plt.subplots(2, 3, figsize=(12.3, 6.7), layout="constrained")
    for index, record in enumerate(records):
        valid = mask[record, phase]
        supported = obs["physical_mask"][record, phase]
        raw = values[record, phase]
        keep = obs["bin_valid"][record, phase]
        for channel, name, unit in ((0,"Voltage","V"),(1,"Current","A"),(2,"Charge","Ah")):
            axes[0,channel].plot(np.where(valid, raw[:,channel], np.nan),
                                 label=f"Record {record+1}", alpha=.8)
            axes[0,channel].set(xlabel="Stored point", ylabel=f"{name} ({unit})")
        axes[1,0].plot(np.where(valid, raw[:,0], np.nan), np.where(valid, raw[:,2], np.nan))
        axes[1,0].scatter(raw[supported,0], raw[supported,2], s=8, label=f"Supported {record+1}")
        for j in (0, 1):
            axes[1,j+1].plot(voltage[:-1]+.05,
                 np.where(keep, obs["bin_features"][record,phase,:,j], np.nan),
                 marker="o", markersize=3, label=f"Record {record+1}")
    axes[1,0].set(xlabel="V (V)", ylabel="Q (Ah)")
    axes[1,1].set(xlabel="Voltage-bin midpoint (V)", ylabel="Window charge / reference charge")
    axes[1,2].set(xlabel="Voltage-bin midpoint (V)", ylabel="Window drift / reference charge")
    axes[0,0].legend()
    for ax in axes[1]:
        ax.legend()
    fig.suptitle(f"MATR · hash-order example {rank} · cached phase {phase} · 0.1 V bins")
    save(fig, PRIVATE, "fig2_physical_observable_example")


def trajectories():
    with np.load(c.PRIVATE / "trajectory_examples.npz", allow_pickle=False) as a:
        for fold in c.FOLDS:
            truth = a[f"{fold}/F_phys/{c.SEEDS[0]}/truth"]
            mask = a[f"{fold}/F_phys/{c.SEEDS[0]}/mask"].copy()
            mask[:, :100] = False
            mask &= truth > .01
            x = np.arange(1, 5001)
            fig, axes = plt.subplots(1, len(truth), figsize=(5*len(truth), 3.75), squeeze=False,
                                     sharey=True, layout="constrained")
            for i, ax in enumerate(axes[0]):
                first_key = f"{fold}/F_phys/{c.SEEDS[0]}"
                last = int(np.flatnonzero(mask[i])[-1])+1
                ax.plot(x[:last], np.where(mask[i,:last], truth[i,:last], np.nan),
                        linewidth=1.6, color="#172025", label="Measured")
                if a[f"{first_key}/anchor_state"][i] == 1:
                    ax.scatter(100, a[f"{first_key}/truth_anchor"][i], color="#172025", s=14, zorder=5)
                for model, color in COLORS.items():
                    keys = [f"{fold}/{model}/{seed}/prediction" for seed in c.SEEDS]
                    if not all(key in a.files for key in keys):
                        continue
                    y = np.stack([a[key][i,:last] for key in keys])
                    ax.plot(x[100:last], y[:,100:last].mean(0), linewidth=1.15, color=color, label=model)
                    ax.fill_between(x[100:last], y[:,100:last].min(0), y[:,100:last].max(0),
                                    color=color, alpha=.12, linewidth=0)
                    start = [a[f"{fold}/{model}/{seed}/anchor"][i] for seed in c.SEEDS]
                    ax.scatter(100, np.mean(start), color=color, s=12, zorder=4)
                ax.set(title=f"Hash-order sample {i+1}", xlabel="Provided-record slot")
            axes[0,0].set_ylabel("SOH")
            axes[0,-1].legend(fontsize=8, frameon=False, ncol=2)
            subplot = {"MICH": " · anchor counterexample", "ISU_ILCC": " · tail boundary"}.get(fold, "")
            fig.suptitle(f"{fold}{subplot} · dots = anchor · shade = min–max across fitted seeds")
            save(fig, PRIVATE, f"fig3_trajectory_{fold}")


def error_decomposition():
    with (c.PUBLIC / "ANCHOR_CHANGE.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if not r["seed"] and r["window"] == "full"]
    with (c.PUBLIC / "SAME_CELL_HORIZONS.csv").open(encoding="utf-8-sig", newline="") as stream:
        tail = [r for r in csv.DictReader(stream)
                if r["control"] == "F0" and r["window"] == "tail"
                and r["physical_support"] == "all" and int(r["cells"])]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7), layout="constrained")
    x = np.arange(len(c.FOLDS))
    for ax, metric, title in zip(axes.flat, ("anchor_MAE","change_MAE","MSE_cross_term"),
            ("Anchor MAE","Future change MAE","Anchor × change MSE term")):
        for i, model in enumerate(COLORS):
            lookup = {r["domain"]: float(r[metric]) for r in rows if r["model"] == model}
            ax.bar(x + (i-2)*.16, [lookup.get(fold, np.nan) for fold in c.FOLDS],
                   .16, color=COLORS[model], label=model)
        ax.set_title(title)
        ax.set_xticks(x, [d.replace("_ILCC","").replace("Stanford_2","Stanford") for d in c.FOLDS],
                      rotation=25, ha="right")
        ax.axhline(0, linewidth=.6, color="#777")
    axes[0,0].legend(fontsize=7, frameon=False)
    ax = axes[1,1]
    for row in tail:
        x_value, y_value = float(row["near_MAPE"]), float(row["far_MAPE"])
        ax.scatter(x_value, y_value, s=6*int(row["cells"]), alpha=.55,
                   color="#11644d")
        offset, alignment = ((-8, 6), "right") if x_value > 0 else ((8, 6), "left")
        ax.annotate(f"{row['domain']} ({row['cells']})", (x_value,y_value),
                    xytext=offset, ha=alignment, textcoords="offset points", fontsize=7)
    ax.margins(x=.08, y=.1)
    ax.axhline(0, linewidth=.6, color="#777")
    ax.axvline(0, linewidth=.6, color="#777")
    ax.set(title="F0 − F_phys, same batteries", xlabel="Near MAPE improvement (pp)",
           ylabel="Tail MAPE improvement (pp)")
    save(fig, PUBLIC, "fig4_error_components_and_tail")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    architecture()
    physical_example()
    if not args.inputs_only:
        trajectories()
        error_decomposition()
