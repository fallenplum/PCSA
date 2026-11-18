"""Materialize manuscript evidence tables from audited experiment CSVs."""
import csv
import json
from pathlib import Path

from . import common as c
from .reuse import write_csv
from .score import MODELS, PARAMETERS


def read_table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metadata_records(path):
    records = {}
    for row in read_table(path):
        fold = row["domain"]
        assert int(row["n_cells"]) == c.DOMAIN_COUNTS[fold]
        summary = {}
        for name in ("temperature_setpoint_C", "chemistry", "charge_protocol", "discharge_protocol"):
            summary[name + "_known"] = int(row[name + "_known"])
            summary[name + "_missing"] = int(row[name + "_missing"])
        for name in ("temperature_setpoint_C", "chemistry"):
            values = json.loads(row[name + "_values"])
            summary[name + "_observed"] = " / ".join(str(item["value"]) for item in values) or "缺失"
        records[fold] = dict(domain=fold, n_cells=int(row["n_cells"]),
                             source_description=row["dataset_scope"], **summary)
    assert set(records) == set(c.FOLDS)
    return records


def produce():
    folder = c.REPORT / "paper"
    with (folder / "SOURCE_METADATA_AGGREGATE.json").open(encoding="utf-8-sig") as stream:
        metadata = json.load(stream)
    p = c.PUBLIC
    support = {row["domain"]: row for row in read_table(p / "PHYSICAL_AVAILABILITY.csv")}
    rows = read_table(p / "DOMAIN_WINDOW.csv")
    index = {(row["model"], row["domain"], row["window"]): row for row in rows}
    table1 = []
    for fold in c.FOLDS:
        row = index[("F_phys", fold, "full")]
        tail = index[("F_phys", fold, "tail")]
        table1.append(dict(**metadata[fold],
            full_legal_points=int(row["points"]), tail_cells=int(tail["cells"]),
            tail_points=int(tail["points"]), **{key: value for key, value in support[fold].items()
                 if key not in ("domain", "batteries")}))
    table2 = []
    full = [row for row in read_table(p / "PRIMARY_AGGREGATES.csv") if row["window"] == "full"]
    for model in MODELS:
        a = next(row for row in full if row["model"] == model and row["scope"] == "ten_domains"
                                      and row["weighting"] == "domain_equal")
        b = next(row for row in full if row["model"] == model and row["scope"] == "ten_domains"
                                      and row["weighting"] == "cell_equal")
        table2.append(dict(model=model, parameters=PARAMETERS[model],
            **{f"{weight}_{metric}": row[metric] for weight, row in (("domain", a), ("cell", b))
               for metric in ("MAPE", "MAE", "RMSE", "MAPE_seed_SD", "MAE_seed_SD", "RMSE_seed_SD")}))
    table3 = []
    for fold in c.FOLDS:
        entry = dict(domain=fold, n_cells=c.DOMAIN_COUNTS[fold])
        f = index[("F_phys", fold, "full")]
        for model in MODELS:
            row = index.get((model, fold, "full"))
            for metric in ("MAPE", "MAE", "RMSE"):
                entry[f"{model}_{metric}"] = row[metric] if row else None
            if model != "F_phys":
                entry[f"{model}_minus_F_phys_MAPE_pp"] = float(row["MAPE"]) - float(f["MAPE"]) if row else None
        table3.append(entry)
    for name, values in (("TABLE1_DATA.csv", table1), ("TABLE2_MAIN.csv", table2),
                         ("TABLE3_DOMAINS.csv", table3)):
        write_csv(folder / name, values)


if __name__ == "__main__":
    produce()
