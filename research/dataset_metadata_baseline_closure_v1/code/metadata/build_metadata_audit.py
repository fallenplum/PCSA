"""Read-only, exact-cohort metadata audit. No pickle/NPZ target loading."""

from __future__ import annotations
import argparse
import ast
import collections
import csv
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
BATTERYLIFE = PROJECT.parent / "BatteryLife"
SIGNAL_MANIFEST = (
    PROJECT
    / "_signal_only_4lodo_epo_worktree/.cache/signal_only_4lodo_epo_v1/DATA_MANIFEST.json"
)
EXPECTED_SIGNAL_SHA = "0df7371ca38551815bf75c479bf48253d251f196410501853696f7ff052d90ae"
EXPECTED_COUNTS = dict(
    CALCE=5,
    HUST=44,
    ISU_ILCC=142,
    MATR=103,
    MICH=30,
    RWTH=48,
    SNL=32,
    Stanford_2=101,
    Tongji=69,
    UL_PUR=2,
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path, rows):
    if not rows:
        raise ValueError("Empty audit table")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False, sort_keys=True)
                    if isinstance(v, (dict, list))
                    else v
                    for k, v in row.items()
                }
            )


def literal_assignment(path, name):
    for node in ast.parse(Path(path).read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign) and any(
            (isinstance(t, ast.Name) and t.id == name for t in node.targets)
        ):
            return ast.literal_eval(node.value)
    raise KeyError(name)


SOURCES = {
    "battery_life": dict(
        url="https://github.com/Ruifeng-Tan/BatteryLife",
        location="README, Data availability and June 2025 update",
        type="official_code",
    ),
    "calce": dict(
        url="https://web.calce.umd.edu/batteries/data/",
        location="CS2/CX2 Samples, Tests, Data",
        type="official_dataset",
    ),
    "matr_registry": dict(
        url="https://github.com/microsoft/BatteryML/blob/main/dataprepare.md",
        location="MATR, four dates, references [1]/[2]",
        type="official_preprocessing",
    ),
    "severson2019": dict(
        url="https://doi.org/10.1038/s41560-019-0356-8",
        mirror="https://petermattia.com/papers/Severson,%20Attia%20et%20al.%20-%202019%20-%20Data-driven%20prediction%20of%20battery%20cycle%20life%20before%20capacity%20degradation.pdf",
        location="Data generation, journal p384 / PDF p2; Methods",
        type="primary_paper",
    ),
    "attia2020": dict(
        url="https://doi.org/10.1038/s41586-020-1994-5",
        mirror="https://escholarship.org/uc/item/117547r6",
        location="Methods, Experimental; Fig2",
        type="primary_paper",
    ),
    "hust": dict(
        url="https://data.mendeley.com/datasets/nsc7hnsg4s/2",
        location="Description, version2, May24 2022",
        paper="https://doi.org/10.1039/D2EE01676A",
        type="official_dataset",
    ),
    "isu": dict(
        url="https://doi.org/10.25380/iastate.22582234",
        mirror="https://arxiv.org/html/2307.08382v2",
        location="Primary paper sections3.2/3.3 and supplementary test condition table",
        type="primary_paper_and_dataset",
    ),
    "rwth": dict(
        url="https://doi.org/10.18154/RWTH-2021-04545",
        mirror="https://publications.rwth-aachen.de/record/818642/files/Content_RWTH-2021-04545.pdf",
        location="Metadata PDF p1 cells/BOL; p2 cycling/RPT",
        paper="https://doi.org/10.1016/j.jpowsour.2021.230024",
        type="official_dataset_metadata",
    ),
    "mich": dict(
        url="https://doi.org/10.1016/j.joule.2021.09.015",
        mirror="https://wengandrew.github.io/files/weng2021_formation_lifetime_prediction_joule.pdf",
        dataset="https://deepblue.lib.umich.edu/data/concern/data_sets/b2773w109",
        location="Journal p2973 / author PDF p3, Fast formation experimental design",
        type="primary_paper",
    ),
    "archive": dict(
        url="https://www.batteryarchive.org/study_summaries.html",
        location="MICH second study, SNL, UL-PUR first study",
        type="official_data_host",
    ),
    "snl": dict(
        url="https://doi.org/10.1149/1945-7111/abae37",
        mirror="https://www.osti.gov/pages/servlets/purl/1650174",
        location="Experimental conditions, TablesI/II, cycle-aging protocol",
        type="primary_paper",
    ),
    "snl_author": dict(
        url="https://www.osti.gov/servlets/purl/2003268",
        location="Slide3, capacity/chemistry/manufacturer table",
        type="primary_author_presentation",
    ),
    "stanford": dict(
        url="https://data.matr.io/8/",
        paper="https://doi.org/10.1016/j.joule.2024.07.024",
        location="Official release dates2024-07-31/2025-03-03; paper Experimental procedures and cycling aging protocols",
        type="official_dataset_and_primary_paper",
    ),
    "tongji": dict(
        url="https://zenodo.org/records/6405084",
        paper="https://doi.org/10.1038/s41467-022-29837-w",
        location="Zenodo Description, filename grammar; paper Table1 and Methods",
        type="official_dataset_and_primary_paper",
    ),
    "ul": dict(
        url="https://doi.org/10.1149/1945-7111/abc8c0",
        mirror="https://collateral-library-production.s3.amazonaws.com/uploads/nfp/nfp_asset/attachment/2913/Degradation-safety-analytics-I-JES_2020.pdf",
        location="Experimental, conditioning and aging protocols; TableI",
        type="primary_paper",
    ),
}
DOMAIN = {
    "CALCE": dict(
        identity="CALCE CS2/CX2 lithium-cobalt-oxide prismatic cycling archive",
        source=["calce"],
        paper="He et al., Journal of Power Sources2011 and CALCE archive",
        dataset_scope="Multiple CS2/CX2 experiments; exact cohort has2 CS2 and3 CX2 cells",
        formation="missing",
        rpt="missing",
    ),
    "HUST": dict(
        identity="Ma et al., Real-time personalized health status prediction of lithium-ion batteries using deep transfer learning",
        source=["hust"],
        paper="Energy & Environmental Science2022",
        dataset_scope="77 LFP/graphite cells, shared charge and cell-specific multistage discharge",
        formation="missing",
        rpt="missing",
    ),
    "ISU_ILCC": dict(
        identity="ISU-ILCC NMC/Gr aging dataset, Figshare22582234",
        source=["isu", "archive"],
        paper="Li et al., Predicting Battery Lifetime Under Varying Usage Conditions from Early Aging Data",
        dataset_scope="Published versions report225/238/251 cells; frozen cohort uses142; keep release counts distinct",
        formation="missing",
        rpt="Initial RPT then weekly two slow cycles C/2 and C/5; additional half-week RPT fromG20 in paper; per-cell event map missing",
    ),
    "MATR": dict(
        identity="Severson2019 batches1/2/3 plus Attia2020 batch4",
        source=["matr_registry", "severson2019", "attia2020"],
        paper="Nature Energy2019 and Nature2020",
        dataset_scope="Frozen103 containsb1=28,b2=27,b3=17,b4=31; b4 mapped by2019-01-24 source filename",
        formation="missing",
        rpt="Per-cell RPT event map missing; retain original cycle/continuation processing disclosure",
    ),
    "MICH": dict(
        identity="Weng et al., Predicting the impact of formation protocols on battery lifetime immediately after manufacturing",
        source=["mich", "archive"],
        paper="Joule2021",
        dataset_scope="40-cell formation study; frozen30 containsBLForm20 andMCForm10. Distinct from31-cell expansion study",
        formation="Paper compares14h fast and56h baseline; exact BLForm/MCForm semantic mapping not independently recovered",
        rpt="C/20 curves and HPPC during life test; preprocessing filters cycles by initial current and renumbers; raw event mapping missing",
    ),
    "RWTH": dict(
        identity="48 UR18650E cyclic-aging cells, RWTH-2021-04545",
        source=["rwth"],
        paper="Li et al., One-shot battery degradation trajectory prediction with deep learning, JPS2021; dataset metadata",
        dataset_scope="48 same-lot C-grade cells, matched ambient cycling profile",
        formation="Manufacturer formation pre-delivery; count missing",
        rpt="BOL then periodic RPT; RPT capacity and pulse resistance at25C; RPT event IDs missing",
    ),
    "SNL": dict(
        identity="Preger et al., Degradation of Commercial Lithium-Ion Cells as a Function of Chemistry and Cycling Conditions",
        source=["snl", "snl_author", "archive"],
        paper="Journal of The Electrochemical Society2020,167:120532",
        dataset_scope="Commercial LFP/NCA/NMC18650 cycling stress study; frozen32 uses a subset of conditions",
        formation="missing",
        rpt="Each round begins/ends with3 full C/2 capacity-check cycles;125–1000 stress cycles per round; per-cell event map missing",
    ),
    "Stanford_2": dict(
        identity="Cui et al., Data-driven analysis of battery formation reveals the role of electrode utilization in extending cycle life",
        source=["stanford", "battery_life"],
        paper="Joule2024,8:3072–3087",
        dataset_scope="186 NMC532/artificial-graphite pouch cells over62 formation protocols; official2024/2025 releases, frozen101",
        formation="62 varied formation protocols in study; actual101-cell condition mapping missing",
        rpt="Every100 aging cycles HPPC/RPT; preprocessor drops and renumbers initial cycle; per-cell aging/diagnostic count map missing",
    ),
    "Tongji": dict(
        identity="Zhu et al., Data-driven capacity estimation of commercial lithium-ion batteries from voltage relaxation",
        source=["tongji"],
        paper="Nature Communications2022,13:2261",
        dataset_scope="Three18650 materials; frozenNCA28,NCM38,NCM+NCA3",
        formation="missing",
        rpt="Voltage relaxation recorded after charge; first original cycles filtered by preprocessing, explicit RPT event map missing",
    ),
    "UL_PUR": dict(
        identity="Juarez-Robles et al., Degradation-Safety Analytics in Lithium-Ion Cells: PartI, Aging under Charge/Discharge Cycling",
        source=["ul", "archive"],
        paper="Journal of The Electrochemical Society2020,167:160510",
        dataset_scope="21 commercial NCA18650 cells; frozen2 are normal-window no-abuse cells",
        formation="missing",
        rpt="Conditioning/aging protocols in paper; per-cell event IDs missing; preprocessing drops index<12 and shifts11",
    ),
}


def value(v, origin, source, confidence="high"):
    return dict(
        value=v, status="known", origin=origin, source_ids=source, confidence=confidence
    )


def missing(reason):
    return dict(value=None, status="missing", reason=reason, confidence="none")


def cell_metadata(name, domain, hust_rates, isu_rates, policies):
    fields = {
        k: missing("No exact-cell mapping established in this bounded audit")
        for k in (
            "temperature_setpoint_C",
            "chemistry",
            "nominal_capacity_Ah",
            "processed_nominal_capacity_Ah",
            "form_factor",
            "manufacturer",
            "model",
            "charge_protocol",
            "discharge_protocol",
            "soc_window",
            "formation_protocol",
            "rpt_event_mapping",
            "raw_cycle_to_processed_mapping",
        )
    }
    common = "primary study common specification plus exact frozen filename-to-source mapping"
    processor = (
        "local preprocessing static assignment, actual raw pickle not re-deserialized"
    )
    source = DOMAIN[domain]["source"]
    if domain == "CALCE":
        cs = "_CS2_" in name
        fields.update(
            chemistry=value("LCO/graphite", processor, ["calce"]),
            nominal_capacity_Ah=value(1.1 if cs else 1.35, common, ["calce"]),
            form_factor=value("prismatic", common, ["calce"]),
            charge_protocol=value(
                "CS2:0.5C CC to4.2V then CV to0.05A" if cs else "missing",
                "official sample-family description",
                ["calce"],
            ),
            discharge_protocol=value(
                "0.5C CC to2.7V", "official exact sample entry", ["calce"]
            ),
        )
        if not cs:
            fields["charge_protocol"] = missing(
                "Official CX2 exact charge schedule not specified in cited entry"
            )
    elif domain == "HUST":
        rates = hust_rates.get(name.removeprefix("HUST_").removesuffix(".pkl"))
        fields.update(
            temperature_setpoint_C=value(30, common, ["hust"]),
            chemistry=value("LFP/graphite", common, ["hust"]),
            nominal_capacity_Ah=value(1.1, common, ["hust"]),
            form_factor=value("cylindrical_18650", processor, ["hust"]),
            charge_protocol=value("5C0–80%SOC;1C to3.6V;CV", processor, ["hust"]),
            soc_window=value([0, 1], processor, ["hust"]),
        )
        if rates is not None:
            fields["discharge_protocol"] = value(
                dict(
                    rates_C=rates + [1],
                    stages_SOC=[[1, 0.6], [0.6, 0.4], [0.4, 0.2], [0.2, 0]],
                ),
                "exact-cell DISCHARGE_RATES table, preprocessing lines138 onward",
                ["hust"],
            )
    elif domain == "ISU_ILCC":
        key = re.sub("C\\d+\\.pkl$", "", name)
        rates = isu_rates.get(key)
        fields.update(
            temperature_setpoint_C=value(30, common, ["isu"]),
            chemistry=value("NMC/graphite", common, ["isu"]),
            nominal_capacity_Ah=value(0.25, common, ["isu"]),
            form_factor=value("502030 Li-polymer pouch", common, ["isu"]),
            manufacturer=value("Honghaosheng Electronics", common, ["isu"]),
        )
        if rates:
            fields["charge_protocol"] = value(
                dict(rate_C=rates[0], soc_bounds="missing"),
                "exact group CYCLING_RATES lookup; per-cell cutoff SOC not assigned from group mean",
                ["isu"],
            )
            fields["discharge_protocol"] = value(
                dict(rate_C=rates[1], soc_bounds="missing"),
                "exact group CYCLING_RATES lookup; per-cell cutoff SOC missing",
                ["isu"],
            )
    elif domain == "MATR":
        fields.update(
            temperature_setpoint_C=value(30, common, source),
            chemistry=value("LFP/graphite", common, source),
            nominal_capacity_Ah=value(1.1, common, source),
            form_factor=value("cylindrical_18650", common, source),
            manufacturer=value("A123 Systems", common, source),
            model=value("APR18650M1A", common, source),
            discharge_protocol=value("4C to2.0V", processor, source),
            soc_window=value([0, 1], processor, source),
        )
        if name in policies:
            fields["charge_protocol"] = value(
                policies[name],
                "previously recovered original HDF5 policy_readable keyed exact processed cell",
                ["matr_registry", "severson2019"],
            )
    elif domain == "MICH":
        tokens = name.split("_")
        temp = float(next((t[:-1] for t in tokens if re.fullmatch("\\d+C", t))))
        fields.update(
            temperature_setpoint_C=value(
                temp,
                "exact metadata filename, paper room/45C categories",
                source,
                "medium",
            ),
            chemistry=value("NMC111/graphite", processor, source),
            nominal_capacity_Ah=value(2.36, common, source),
            form_factor=value("pouch", common, source),
            manufacturer=value(
                "University of Michigan Battery Laboratory", common, source
            ),
            charge_protocol=value("1C to4.2V then CV to10mA", common, source),
            discharge_protocol=value("1C to3.0V", common, source),
            soc_window=value([0, 1], processor, source),
        )
    elif domain == "RWTH":
        fields.update(
            temperature_setpoint_C=value(25, common, source),
            chemistry=value("NMC/carbon", common, source),
            nominal_capacity_Ah=value(
                2.05,
                "official A-grade rating; experimental C-grade mean is approximately1.85Ah",
                source,
            ),
            processed_nominal_capacity_Ah=value(1.85, processor, source),
            form_factor=value("cylindrical_18650", common, source),
            manufacturer=value("Sanyo/Panasonic", common, source),
            model=value("UR18650E", common, source),
            charge_protocol=value("30min to3.9V, current limited4A", common, source),
            discharge_protocol=value("30min to3.5V, current limited4A", common, source),
            soc_window=value([0.2, 0.8], "approximate study operating window", source),
        )
    elif domain == "SNL":
        tokens = name.split("_")
        chem = tokens[2]
        temp = float(tokens[3][:-1])
        rates = list(map(float, tokens[5][:-1].split("-")))
        soc = list(map(lambda z: float(z) / 100, tokens[4].split("-")))
        capacity = dict(LFP=1.1, NCA=3.2, NMC=3.0)[chem]
        fields.update(
            temperature_setpoint_C=value(
                temp, "official metadata filename, matched paper test matrix", source
            ),
            chemistry=value(
                chem + "/graphite",
                "official metadata filename and preprocessing mapping",
                source,
            ),
            nominal_capacity_Ah=value(capacity, "primary paper TableI", source),
            processed_nominal_capacity_Ah=value(
                capacity * 0.9 if temp == 15 and chem in ("NCA", "NMC") else capacity,
                processor,
                source,
            ),
            form_factor=value("cylindrical_18650", common, source),
            manufacturer=value(
                dict(LFP="A123 Systems", NCA="Panasonic", NMC="LG Chem")[chem],
                "primary paper Tested batteries and author presentation",
                source,
            ),
            model=value(
                dict(LFP="APR18650M1A", NCA="NCR18650B", NMC="18650HG2")[chem],
                "primary paper Tested batteries",
                source,
            ),
            charge_protocol=value(
                dict(rate_C=rates[0]), "exact filename plus primary matrix", source
            ),
            discharge_protocol=value(
                dict(rate_C=rates[1]), "exact filename plus primary matrix", source
            ),
            soc_window=value(
                soc, "exact filename, fresh-cell window convention", source
            ),
        )
    elif domain == "Stanford_2":
        fields.update(
            temperature_setpoint_C=value(
                30,
                "aging chamber setpoint, separate from formation temperature",
                source,
            ),
            chemistry=value("SC-NMC532/artificial graphite", common, source),
            nominal_capacity_Ah=value(0.24, common, source),
            form_factor=value("pouch", common, source),
            manufacturer=value(
                "Li-FUN Technology, dry sealed cell supplier", common, source
            ),
            charge_protocol=value("1C CCCV3–4.4V,C/20 cutoff", common, source),
            discharge_protocol=value("0.75C CC to3V", common, source),
            soc_window=value([0, 1], processor, source),
        )
    elif domain == "Tongji":
        subset = int(name[6])
        match = re.search("CY(\\d+)-([0-9.]+)_([0-9.]+)", name)
        if not match:
            raise ValueError("Invalid official Tongji filename grammar")
        temp, chg, dis = match.groups()
        decode = lambda v: (
            float("0." + v[1:]) if v.startswith("0") and len(v) > 1 else float(v)
        )
        fields.update(
            temperature_setpoint_C=value(
                float(temp), "official Zenodo exact filename grammar", source
            ),
            chemistry=value(
                {1: "NCA/graphite-Si", 2: "NCM/graphite-Si", 3: "NCM+NCA/graphite"}[
                    subset
                ],
                "exact dataset prefix, official three-file groups and preprocessing",
                source,
            ),
            nominal_capacity_Ah=value(
                2.5 if subset == 3 else 3.5,
                "primary paper Table1 and exact dataset prefix",
                source,
            ),
            form_factor=value("cylindrical_18650", common, source),
            charge_protocol=value(
                dict(rate_C=decode(chg)),
                "official filename grammar and primary Table1",
                source,
            ),
            discharge_protocol=value(
                dict(rate_C=decode(dis)),
                "official filename grammar and primary Table1",
                source,
            ),
            soc_window=value([0, 1], processor, source),
        )
        fields["model"] = value(
            {1: "INR18650-35E", 2: "INR18650-MJ1", 3: "INR18650-25R"}[subset],
            "primary Methods reported model; manufacturer names appear transposed for first two and remain unresolved",
            source,
            "medium",
        )
    elif domain == "UL_PUR":
        fields.update(
            temperature_setpoint_C=value(
                23,
                "exact hosted metadata filename; paper describes room temperature",
                source,
                "medium",
            ),
            chemistry=value("NCA/graphite", common, source),
            nominal_capacity_Ah=value(3.4, common, source),
            form_factor=value("cylindrical_18650", common, source),
            model=value(
                "NCR18650B",
                "primary paper Experimental; manufacturer intentionally not assigned",
                source,
            ),
            charge_protocol=value(
                dict(rate_C=0.5),
                "official host and exact filename; conflicts with processed protocol2C",
                source,
            ),
            discharge_protocol=value(
                dict(rate_C=0.5),
                "official host and exact filename; conflicts with processed protocol1C",
                source,
            ),
            soc_window=value([0, 1], "normal operating window exact filename", source),
        )
    if fields["processed_nominal_capacity_Ah"]["status"] == "missing":
        fields["processed_nominal_capacity_Ah"] = value(
            fields["nominal_capacity_Ah"]["value"], processor, source
        )
    return fields


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-root", type=Path, required=True)
    args = parser.parse_args()
    args.private_root.mkdir(parents=True, exist_ok=True)
    if sha256(SIGNAL_MANIFEST) != EXPECTED_SIGNAL_SHA:
        raise RuntimeError("Frozen signal manifest SHA mismatch")
    manifest = json.loads(SIGNAL_MANIFEST.read_text(encoding="utf-8"))
    counts = collections.Counter((v["domain"] for v in manifest["cells"].values()))
    if counts != EXPECTED_COUNTS or len(manifest["cells"]) != 576:
        raise RuntimeError("Cohort changed")
    index_path = PROJECT / "experiments/dataset_index/cell_index_v0.csv"
    with index_path.open(encoding="utf-8-sig", newline="") as stream:
        index = {r["file_name"]: r for r in csv.DictReader(stream)}
    processors = {
        d: BATTERYLIFE
        / f"process_scripts/preprocess_{('Stanford' if d == 'Stanford_2' else d)}.py"
        for d in counts
    }
    hust_rates = literal_assignment(processors["HUST"], "DISCHARGE_RATES")
    isu_rates = literal_assignment(processors["ISU_ILCC"], "CYCLING_RATES")
    policy_root = BATTERYLIFE / "dataset/MATR_policy_metadata_20261029"
    policies = {}
    policy_files = []
    for p in sorted(policy_root.glob("batch*_original_policies.json")):
        policy_files.append(p)
        for row in json.loads(p.read_text())["policies"]:
            key = row["processed_cell_id"]
            if row.get("original_batch_cell_id") == row.get("physical_cell_id"):
                policies[key] = row["policy_original"]
    cells = []
    for name, original in manifest["cells"].items():
        idx = index.get(name)
        if idx is None:
            raise RuntimeError("Exact cohort filename absent from existing local index")
        raw_path = Path(idx["file_path"])
        if idx["family"] != original["domain"] or not raw_path.is_file():
            raise RuntimeError("Source identity mismatch or raw processed file absent")
        cells.append(
            dict(
                cell_file=name,
                domain=original["domain"],
                local_processed_path=str(raw_path.resolve()),
                manifest_declared_raw_sha256=original["raw_file_declared_sha256"],
                raw_pickle_deserialized=False,
                raw_pickle_sha256_recomputed=False,
                metadata=cell_metadata(
                    name, original["domain"], hust_rates, isu_rates, policies
                ),
            )
        )
    write_json(
        args.private_root / "CELL_METADATA_PRIVATE.json",
        dict(schema_version=1, cells=cells),
    )
    private_rows = []
    for cell in cells:
        row = dict(cell_file=cell["cell_file"], domain=cell["domain"])
        for field, entry in cell["metadata"].items():
            row[field] = entry["value"] if entry["status"] == "known" else "missing"
            row[field + "_status"] = entry["status"]
            row[field + "_origin"] = entry.get("origin", entry.get("reason"))
        private_rows.append(row)
    write_csv(args.private_root / "CELL_METADATA_PRIVATE.csv", private_rows)
    matrix = []
    summaries = []
    fields = list(cells[0]["metadata"])
    for domain in EXPECTED_COUNTS:
        group = [c for c in cells if c["domain"] == domain]
        row = dict(domain=domain, n_cells=len(group), **DOMAIN[domain])
        row["metadata"] = {}
        for field in fields:
            known = [
                c["metadata"][field]
                for c in group
                if c["metadata"][field]["status"] == "known"
            ]
            counter = collections.Counter(
                (
                    json.dumps(e["value"], sort_keys=True, ensure_ascii=False)
                    for e in known
                )
            )
            dist = [
                dict(value=json.loads(k), n_cells=n) for k, n in sorted(counter.items())
            ]
            if field == "charge_protocol" and domain == "MATR":
                dist = [
                    dict(
                        value="exact recovered policy private",
                        n_cells=len(known),
                        distinct_policies=len(counter),
                    )
                ]
            origins = sorted({e["origin"] for e in known})
            info = dict(
                known=len(known),
                missing=len(group) - len(known),
                distribution=dist,
                origins=origins,
            )
            row["metadata"][field] = info
            matrix.append(
                dict(
                    domain=domain,
                    field=field,
                    n_cells=len(group),
                    known=info["known"],
                    missing=info["missing"],
                    status="complete_mapping"
                    if len(known) == len(group)
                    else "partial_mapping"
                    if known
                    else "missing",
                    values=dist,
                    origin=origins,
                    source_ids=DOMAIN[domain]["source"],
                    per_cell_pickle_value_read=False,
                )
            )
        summaries.append(row)
    source_output = dict(access_date="2026-11-11", sources=SOURCES, local_evidence={})
    for d, p in processors.items():
        patterns = (
            "form_factor=",
            "anode_material=",
            "cathode_material=",
            "nominal_capacity_in_Ah=",
            "rate_in_C=",
            "cycle_number=",
            "temperature_in_C=",
            "def clean",
            "RPT",
            "cycle_index <",
            "cycle == 0",
            "cycle_number = set",
            "DISCHARGE_RATES =",
            "CYCLING_RATES =",
        )
        lines = p.read_text(encoding="utf-8-sig").splitlines()
        evidence_lines = [
            dict(line=n, text=line.strip())
            for n, line in enumerate(lines, 1)
            if any((token in line for token in patterns))
        ]
        source_output["local_evidence"][d] = dict(
            project_relative_path=f"../BatteryLife/process_scripts/{p.name}",
            sha256=sha256(p),
            evidence_lines=evidence_lines,
        )
    source_output["local_evidence"]["MATR_recovered_original_policies"] = {
        p.name: sha256(p) for p in policy_files + [policy_root / "RECOVERY_INDEX.json"]
    }
    input_auth = dict(
        frozen_cohort=576,
        domain_counts=EXPECTED_COUNTS,
        signal_manifest_sha256=sha256(SIGNAL_MANIFEST),
        cohort_identity_and_order_preserved=True,
        source_index_sha256=sha256(index_path),
        metadata_reconstruction="Exact manifest IDs joined to historical local index and static original preprocessing assignments; no full pickle scan",
        target_prediction_arrays_read=False,
        future_soh_label_arrays_read=False,
        training_updates=0,
        historical_index_contains_eol_column=True,
        historical_index_eol_column_used=False,
        pickle_files_deserialized=0,
        private_cells_written=576,
        metadata_is_not_a_new_deployment_input=True,
        private_outputs={
            p.name: sha256(p) for p in args.private_root.glob("CELL_METADATA_PRIVATE.*")
        },
    )
    write_json(ROOT / "COHORT_AUTHENTICATION.json", input_auth)
    write_json(ROOT / "SOURCE_EVIDENCE.json", source_output)
    write_json(
        ROOT / "DOMAIN_METADATA_SUMMARY.json",
        dict(schema_version=1, access_date="2026-11-11", domains=summaries),
    )
    write_csv(ROOT / "FIELD_SOURCE_MISSINGNESS.csv", matrix)
    flat = []
    for row in summaries:
        item = {
            k: row[k]
            for k in (
                "domain",
                "n_cells",
                "identity",
                "paper",
                "dataset_scope",
                "formation",
                "rpt",
            )
        }
        for field in fields:
            info = row["metadata"][field]
            item[field + "_known"] = info["known"]
            item[field + "_missing"] = info["missing"]
            item[field + "_values"] = info["distribution"]
        flat.append(item)
    write_csv(ROOT / "DOMAIN_METADATA_SUMMARY.csv", flat)
    print(
        json.dumps(
            dict(
                status="COMPLETE_BOUNDED_METADATA_AUDIT",
                cohort=576,
                fields=len(fields),
                domain_rows=10,
                field_rows=len(matrix),
                per_cell_private=576,
                known_totals={
                    f: sum((r["known"] for r in matrix if r["field"] == f))
                    for f in fields
                },
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
