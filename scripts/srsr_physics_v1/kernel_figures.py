"""Render fixed record-100 P2 kernels from saved operator archives only.

The array whitelist excludes identities, predictions, labels and checkpoints.
Each cell first averages its supported phases/heads, then cells are averaged
within source and available sources receive equal weight for each kernel entry.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np


ARMS = ("R0", "R1", "R2", "R3", "R4")
RECORDS = (1, 5, 10, 20, 40, 60, 80, 100)
INTERVENTIONS = ("ORIGINAL", "REF_FEATURE_TRAIN_MEAN", "N_VIEW_TRAIN_MEAN")
TITLES = ("Original", "REF-feature training mean", "N-view training mean")
WIDTH = 15
EXPECTED_SCHEMA = {
    "kernel": {"shape":["N",8,2,4,15,15],"dtype":"floating; aggregate in FP64"},
    "valid": {"shape":["N",8,2,15],"dtype":"bool"},
    "diagnosable": {"shape":["N"],"dtype":"bool"},
    "domains_or_domain": {"shape":["N"],"dtype":"Unicode or bytestring source names"},
    "record_positions": list(RECORDS),
    "selected_record":100,
    "selected_record_axis_index":7,
}


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def _array_sha(value):
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode())
    digest.update(str(value.shape).encode())
    digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _matrix(value):
    return [[float(item) if np.isfinite(item) else None for item in row] for row in value]


def aggregate(kernel, valid, diagnosable, domains):
    """Aggregate [cell,phase,head,t,j] with entry-specific legal support."""
    kernel = np.asarray(kernel, dtype=np.float64)
    valid, eligible, domains = np.asarray(valid),np.asarray(diagnosable),np.asarray(domains)
    cells = len(eligible)
    _require(kernel.shape == (cells,2,4,WIDTH,WIDTH), "KERNEL_RECORD_GEOMETRY_MISMATCH")
    _require(valid.shape == (cells,2,WIDTH) and valid.dtype == np.bool_, "KERNEL_VALID_MASK_GEOMETRY_MISMATCH")
    _require(eligible.shape == (cells,) and eligible.dtype == np.bool_, "KERNEL_DIAGNOSABLE_MASK_MISMATCH")
    _require(domains.shape == (cells,) and domains.dtype.kind in "US", "KERNEL_SOURCE_DOMAIN_GEOMETRY_MISMATCH")
    causal = np.tri(WIDTH,dtype=bool)
    pair_support = (eligible[:,None,None,None] & valid[:,:,:,None]
                    & valid[:,:,None,:] & causal[None,None])
    support = np.broadcast_to(pair_support[:,:,None], kernel.shape)
    _require(np.isfinite(kernel[support]).all(), "NONFINITE_KERNEL_ON_LEGAL_DIAGNOSTIC_SUPPORT")
    # Invalid NaNs are removed before any sum or absolute-value operation.
    clean = np.where(support,kernel,0.)
    phase_head_count = pair_support.sum(axis=1)*4
    cell_defined = phase_head_count > 0
    cell_signed = np.divide(clean.sum(axis=(1,2)),phase_head_count,
        out=np.full((cells,WIDTH,WIDTH),np.nan),where=cell_defined)
    cell_abs = np.divide(np.abs(clean).sum(axis=(1,2)),phase_head_count,
        out=np.full((cells,WIDTH,WIDTH),np.nan),where=cell_defined)

    source_count = np.zeros((WIDTH,WIDTH),dtype=np.int64)
    signed_sum, abs_sum = np.zeros((WIDTH,WIDTH)),np.zeros((WIDTH,WIDTH))
    supported_sources = 0
    for source in sorted(set(domains.astype(str).tolist())):
        selected = domains.astype(str) == source
        count = cell_defined[selected].sum(axis=0)
        source_defined = count > 0
        signed = np.divide(np.where(cell_defined[selected],cell_signed[selected],0.).sum(axis=0),count,
            out=np.zeros((WIDTH,WIDTH)),where=source_defined)
        absolute = np.divide(np.where(cell_defined[selected],cell_abs[selected],0.).sum(axis=0),count,
            out=np.zeros((WIDTH,WIDTH)),where=source_defined)
        signed_sum += signed
        abs_sum += absolute
        source_count += source_defined
        supported_sources += int(source_defined.any())
    defined = source_count > 0
    signed = np.divide(signed_sum,source_count,out=np.full((WIDTH,WIDTH),np.nan),where=defined)
    absolute = np.divide(abs_sum,source_count,out=np.full((WIDTH,WIDTH),np.nan),where=defined)
    return dict(mean_absolute_kernel=absolute,signed_mean_kernel=signed,source_count=source_count,
        cell_count=cell_defined.sum(axis=0),phase_head_count=phase_head_count.sum(axis=0),
        prespecified_cells=cells,eligible_cells=int(eligible.sum()),
        supported_cells=int(cell_defined.any(axis=(1,2)).sum()),supported_sources=supported_sources)


def _empty_panel(unit, intervention, status, *, digest=None, error=None):
    missing = np.full((WIDTH,WIDTH),np.nan)
    return dict(unit=unit,intervention=intervention,status=status,input_archive_sha256=digest,
        error_code=error,archive_schema=None,mean_absolute_kernel=_matrix(missing),signed_mean_kernel=_matrix(missing),
        source_count=np.zeros((WIDTH,WIDTH),dtype=int).tolist(),
        cell_count=np.zeros((WIDTH,WIDTH),dtype=int).tolist(),
        phase_head_count=np.zeros((WIDTH,WIDTH),dtype=int).tolist(),
        prespecified_cells=None,eligible_cells=0,supported_cells=0,supported_sources=0)


def _panel(binding, unit, intervention):
    if unit["arm"] == "R0" and intervention == "REF_FEATURE_TRAIN_MEAN":
        return _empty_panel(unit,intervention,"EXPECTED_STRUCTURAL_ABSENCE")
    path = Path(binding["private_root"])/"P2"/unit["name"]/(intervention+".npz")
    if not path.is_file():
        return _empty_panel(unit,intervention,"MISSING_SAVED_OPERATOR_ARCHIVE")
    digest = _sha(path)
    try:
        with np.load(path,allow_pickle=False) as archive:
            domain_key = "domains" if "domains" in archive.files else "domain"
            required = ("kernel","valid","diagnosable",domain_key)
            _require(all(key in archive.files for key in required), "P2_KERNEL_WHITELIST_MEMBER_MISSING")
            if "observed_record_positions" in archive.files:
                _require(np.array_equal(archive["observed_record_positions"],RECORDS), "P2_SAVED_RECORD_ORDER_CHANGED")
            kernel, valid = archive["kernel"],archive["valid"]
            _require(kernel.ndim == 6 and kernel.shape[1:] == (8,2,4,WIDTH,WIDTH), "P2_SAVED_KERNEL_GEOMETRY_MISMATCH")
            _require(kernel.dtype.kind == "f", "P2_SAVED_KERNEL_MUST_BE_FLOATING")
            _require(valid.shape == (kernel.shape[0],8,2,WIDTH), "P2_SAVED_VALID_GEOMETRY_MISMATCH")
            diagnosable, domains = archive["diagnosable"],archive[domain_key]
            summary = aggregate(kernel[:,-1],valid[:,-1],diagnosable,domains)
            schema = dict(member_keys=sorted(archive.files),
                loaded_member_keys=[*required,*( ["observed_record_positions"] if "observed_record_positions" in archive.files else [])],
                shapes={"kernel":list(kernel.shape),"valid":list(valid.shape),
                        "diagnosable":list(diagnosable.shape),domain_key:list(domains.shape)},
                dtypes={"kernel":str(kernel.dtype),"valid":str(valid.dtype),
                        "diagnosable":str(diagnosable.dtype),domain_key:str(domains.dtype)},
                fixed_record_positions=list(RECORDS),selected_record=100,selected_record_axis_index=7,
                valid_mask_sha256=_array_sha(valid),source_domain_order_sha256=_array_sha(domains),
                diagnosable_mask_sha256=_array_sha(diagnosable),
                valid_record100_patches_all_cells=int(valid[:,-1].sum()),
                valid_record100_patches_diagnosable_cells=int(valid[diagnosable,-1].sum()),
                labels_predictions_identities_decoded=False)
        result = dict(unit=unit,intervention=intervention,
            status="AVAILABLE" if summary["supported_cells"] else "NO_SUPPORTED_RECORD100_PAIRS",
            input_archive_sha256=digest,error_code=None,archive_schema=schema)
        for key,value in summary.items():
            result[key] = _matrix(value) if key in ("mean_absolute_kernel","signed_mean_kernel") else value.tolist() if isinstance(value,np.ndarray) else value
        return result
    except (ValueError,KeyError,TypeError,OSError,EOFError,BadZipFile) as error:
        code = str(error) if re.fullmatch(r"[A-Z0-9_]+",str(error)) else type(error).__name__
        return _empty_panel(unit,intervention,"INVALID_SAVED_OPERATOR_ARCHIVE",digest=digest,error=code)


def _unit_status(binding, unit, panels):
    required = [panel for panel in panels if panel["status"] != "EXPECTED_STRUCTURAL_ABSENCE"]
    validated = sum(panel["status"] in ("AVAILABLE","NO_SUPPORTED_RECORD100_PAIRS") for panel in required)
    present = [panel for panel in required if panel["archive_schema"] is not None]
    support_consistency = {}
    for name in ("valid_mask_sha256","source_domain_order_sha256"):
        values = {panel["archive_schema"][name] for panel in present}
        support_consistency[name+"_consistent"] = len(values) == 1 if len(present) >= 2 else None
    support_accepted = all(value is not False for value in support_consistency.values())
    ready = validated == len(required) and support_accepted
    marker = Path(binding["private_root"])/"P2"/unit["name"]/"COMPLETE.json"
    status = "MISMATCHED_SAVED_OPERATOR_SUPPORT" if not support_accepted else (
        "SAVED_KERNEL_READY" if ready else "PARTIAL_KERNEL_INPUTS" if validated else "MISSING_SAVED_KERNELS")
    return dict(unit=unit,status=status,support_identity_checks=support_consistency,
        kernel_ready=ready,expected_operator_archives=len(required),validated_operator_archives=validated,
        P2_completion_marker_present=marker.is_file(),P2_completion_marker_sha256=_sha(marker) if marker.is_file() else None,
        panels=[dict(intervention=panel["intervention"],status=panel["status"],input_archive_sha256=panel["input_archive_sha256"],
                     archive_schema=panel["archive_schema"],error_code=panel["error_code"]) for panel in panels])


def _draw(plt, context, panels, destination, *, ready_units=5):
    figure = plt.figure(figsize=(10.8,15.7))
    grid = figure.add_gridspec(5,4,width_ratios=(1.,1.,1.,.055),left=.08,right=.95,
                              bottom=.105,top=.895,wspace=.25,hspace=.46)
    lookup = {(row["unit"]["arm"],row["intervention"]):row for row in panels}
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#eeeeee")
    row_scales = {}
    for row_index,arm in enumerate(ARMS):
        row = [lookup[(arm,intervention)] for intervention in INTERVENTIONS]
        finite = [float(value) for panel in row for line in panel["mean_absolute_kernel"] for value in line if value is not None]
        actual_maximum = max(finite,default=None)
        display_maximum = actual_maximum if actual_maximum and actual_maximum > 0 else np.finfo(np.float64).eps
        row_scales[arm] = dict(actual_maximum=actual_maximum,display_vmin=0.,display_vmax=float(display_maximum))
        image = None
        for column_index,panel in enumerate(row):
            axis = figure.add_subplot(grid[row_index,column_index])
            if row_index == 0:
                axis.set_title(TITLES[column_index],fontsize=10,pad=10)
            if column_index == 0:
                axis.set_ylabel(f"{arm}\nOutput patch t",fontsize=10)
            if panel["status"] != "AVAILABLE":
                message = "Structural absence\nREF-feature path absent" if panel["status"] == "EXPECTED_STRUCTURAL_ABSENCE" else "NA\nSaved kernel\nsupport unavailable"
                axis.text(.5,.5,message,ha="center",va="center",transform=axis.transAxes,fontsize=9,color=".35")
                axis.set_xticks([])
                axis.set_yticks([])
                axis.set_facecolor("#fafafa")
                axis.set_aspect("equal",adjustable="box")
                continue
            matrix = np.asarray(panel["mean_absolute_kernel"],dtype=np.float64)
            image = axis.imshow(np.ma.masked_invalid(matrix),origin="upper",cmap=cmap,vmin=0.,vmax=display_maximum,interpolation="nearest")
            axis.set_xticks([0,4,9,14],[1,5,10,15],fontsize=8)
            axis.set_yticks([0,4,9,14],[1,5,10,15],fontsize=8)
            axis.tick_params(length=2)
            counts = np.asarray(panel["source_count"])
            positive = counts[counts > 0]
            range_text = f"{int(positive.min())}-{int(positive.max())}" if len(positive) else "0"
            support = (f"Cells {panel['supported_cells']}/{panel['prespecified_cells']}, eligible {panel['eligible_cells']}\n"
                       f"Sources {panel['supported_sources']}, entrywise source n {range_text}")
            axis.text(.5,-.16,support,ha="center",va="top",transform=axis.transAxes,fontsize=7.1)
        color_axis = figure.add_subplot(grid[row_index,3])
        if image is None:
            color_axis.set_axis_off()
        else:
            colorbar = figure.colorbar(image,cax=color_axis)
            colorbar.ax.tick_params(labelsize=7)
            colorbar.set_label("Equal-source mean |K|",fontsize=7.5)
            if actual_maximum == 0:
                colorbar.set_ticks([0.])
                colorbar.set_ticklabels(["0"])
    completion = "all 5 prescribed units available" if ready_units == 5 else f"DEVELOPMENT PREVIEW · kernel-ready units {ready_units}/5"
    figure.suptitle("Saved local SSM kernels · source_validation · record 100\n"
                     +context.replace("__"," / ")+" · all prespecified diagnostic cells\n"+completion,fontsize=11.5,y=.982)
    figure.text(.08,.058,"Rows index output patch t, columns index input patch j. Each cell averages supported phases/heads.\n"
        "Cell to source to equal-source means. Only jointly valid causal pairs contribute. Grey indicates unavailable support.\n"
        "Each row shares one color scale. Signed means and entrywise source/cell counts are retained in the aggregate JSON.\n"
        "K contains signed linear mixing coefficients. Probability and physical-state interpretations are unsupported.",fontsize=7.5,ha="left",va="top")
    destination.parent.mkdir(parents=True,exist_ok=True)
    figure.savefig(destination,bbox_inches="tight")
    plt.close(figure)
    return row_scales


def render(binding, spec, report_dir):
    """Render four fixed grids without running any network or reading labels."""
    from .reporting import _plotting
    contexts = [row["name"] for row in spec["source_inner_contexts"]]
    _require(len(contexts) == 4 and tuple(spec["P2"]["records"]) == RECORDS, "REGISTERED_P2_CONTEXT_OR_RECORD_SET_CHANGED")
    units = [unit for unit in spec["development_units"] if unit["arm"] in ARMS and unit["phase"] == "development"]
    _require(len(units) == 20 and {(unit["context"],unit["arm"]) for unit in units} == {(context,arm) for context in contexts for arm in ARMS},
             "KERNEL_FIGURES_REQUIRE_ALL_TWENTY_DEVELOPMENT_UNITS")
    report = Path(report_dir)
    public = Path(binding["public_root"])
    plt = _plotting()
    all_panels, figures, unit_status = [],[],[]
    for context in contexts:
        selected = [unit for unit in units if unit["context"] == context]
        panels = [_panel(binding,unit,intervention) for unit in selected for intervention in INTERVENTIONS]
        context_status = [_unit_status(binding,unit,[panel for panel in panels if panel["unit"]["name"] == unit["name"]]) for unit in selected]
        ready = sum(value["kernel_ready"] for value in context_status)
        filename = "P2_record100_local_kernel_"+re.sub(r"[^A-Za-z0-9_-]","_",context)+".png"
        path = report/"figures"/filename
        scales = _draw(plt,context,panels,path,ready_units=ready)
        figures.append(dict(context=context,file=path.relative_to(report).as_posix(),sha256=_sha(path),
                            plotted_quantity="mean_absolute_kernel",row_shared_color_scales=scales,
                            development_preview=ready < 5,kernel_ready_units=ready,expected_units=5))
        all_panels.extend(panels)
        unit_status.extend(context_status)
    unexpected = [panel for panel in all_panels if panel["status"] in ("MISSING_SAVED_OPERATOR_ARCHIVE","INVALID_SAVED_OPERATOR_ARCHIVE")]
    aggregate_path = public/"P2_LOCAL_KERNEL_AGGREGATES.json"
    _write(aggregate_path,dict(schema="P2_LOCAL_KERNEL_RECORD100_V1",record=100,split="source_validation",
        expected_archive_schema=EXPECTED_SCHEMA,
        aggregation="within_cell_supported_phase_head_mean_then_source_cell_mean_then_equal_available_source_mean",
        pair_support="diagnosable_and_both_patch_endpoints_valid_and_t_greater_equal_j",
        signed_kernel_probability_interpretation=False,physical_state_identification=False,panels=all_panels))
    ready_units = sum(row["kernel_ready"] for row in unit_status)
    manifest = dict(status="DONE_WITH_EVIDENCE" if ready_units == 20 and not unexpected else "PARTIAL_DEVELOPMENT_RENDER",
        expected_units=20,expected_panels=60,record=100,source_validation_only=True,all_prespecified_cells=True,
        saved_kernel_ready_units=ready_units,missing_or_partial_units=20-ready_units,
        P2_completion_marker_present_units=sum(row["P2_completion_marker_present"] for row in unit_status),
        unit_schema_status=unit_status,
        expected_archive_schema=EXPECTED_SCHEMA,
        available_panels=sum(panel["status"] == "AVAILABLE" for panel in all_panels),
        structural_absence_panels=sum(panel["status"] == "EXPECTED_STRUCTURAL_ABSENCE" for panel in all_panels),
        no_support_panels=sum(panel["status"] == "NO_SUPPORTED_RECORD100_PAIRS" for panel in all_panels),
        unexpected_missing_or_invalid_panels=len(unexpected),figures=figures,
        aggregate_file=aggregate_path.name,aggregate_sha256=_sha(aggregate_path),implementation_sha256=_sha(__file__),
        loaded_array_whitelist=["kernel","valid","diagnosable","domains_or_domain","observed_record_positions_if_present"],
        cell_identifiers_loaded=0,label_arrays_loaded=0,checkpoints_loaded=0,model_forwards=0,optimizer_updates=0,
        limitations=["Fixed saved-model visualization. No new intervention, sample selection, accuracy scoring or physical-state identification.",
                     "Cell IDs are not decoded. Input correspondence relies on sealed P2 identities and consistent saved mask/domain ordering.",
                     "Entrywise source counts differ when patch support differs. Unsupported entries remain null.",
                     "Each panel uses its saved diagnostic eligibility. Visual comparisons must account for differences in supported cells.",
                     "Shared color scale applies within each arm row. Different rows can use different scales."])
    _write(public/"P2_KERNEL_FIGURES_MANIFEST.json",manifest)
    return manifest
