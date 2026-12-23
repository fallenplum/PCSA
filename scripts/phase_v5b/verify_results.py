"""Audit the downloaded aggregate tables without opening a training cache."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DIR = REPO / "reports" / "phase_v5b"
OUT = DIR / "summaries"
PAIRS = ("Local-A0", "G7-A0", "G7-Local")
ARMS = ("A0", "Local", "G7")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-7, rel_tol=1e-10), (a, b)


def main():
    complete = read(OUT / "complete.json")
    assert complete["passed"] and complete["units"] == 75 and complete["bootstrap"] == 10000
    assert digest(HERE / "analyze_oof.py") == complete["analyzer"]
    assert digest(REPO / "ElectroSSM_V5b_跨度归因.py") == complete["helper"]
    for file, expected in complete["files"].items():
        assert digest(OUT / file) == expected, file
    gate = read(DIR / "preflight.json")
    for file, expected in gate["code"].items():
        assert digest(HERE / file) == expected, file
    assert digest(DIR / "prepared.json") == gate["prepared"]
    manifest = read(DIR / "prepared.json")
    for file in ("assignment.csv", "folds.csv"):
        assert digest(DIR / file) == manifest["files"][file]
    units = read(OUT / "receipts.json")
    assert len(units) == 75
    assert {(u["fold"],u["seed"],u["arm"]) for u in units} == {
        (k,s,a) for k in range(5) for s in manifest["seeds"] for a in ARMS}
    assert len({(u["fold"],u["seed"],u["order"]) for u in units}) == 25
    assert all(u["steps"] == 3480 and u["epochs"] == 60 and
               u["lock"] == digest(DIR / "preflight.json") for u in units)
    domains = table("by_domain")
    scopes = {row["scope"]: row for row in table("overall")+domains}
    assert len(domains) == 10 and len(scopes) == 16
    assert sum(int(r["cells"]) for r in domains) == 578
    assert sum(int(r["groups"]) for r in domains) == 271
    for key in ARMS + PAIRS:
        check(scopes["10_domains"][key], mean(float(r[key]) for r in domains))
        check(scopes["Train_578"][key], sum(float(r[key])*int(r["cells"]) for r in domains)/578)
    bands, seeds, epochs = table("bands"), table("seeds"), table("epochs")
    individual = table("band_seeds")
    for name, row in scopes.items():
        per_seed = [r for r in seeds if r["scope"] == name]
        assert sorted(int(r["seed"]) for r in per_seed) == manifest["seeds"]
        for key in ARMS + PAIRS:
            check(row[key], mean(float(r[key]) for r in per_seed))
        for gap in PAIRS:
            left, right = gap.split("-")
            check(row[gap], float(row[left])-float(row[right]))
            parts = [r for r in bands if r["scope"] == name and r["comparison"] == gap]
            assert len(parts) == 4
            check(row[gap], sum(float(p["contribution"]) for p in parts))
            for p in parts:
                if int(p["cells"]) > 0:
                    check(p["conditional_gap"], float(p[left])-float(p[right]))
                else:
                    assert math.isnan(float(p["conditional_gap"]))
                    check(p["contribution"], 0)
            for r in per_seed:
                values = [p for p in individual if p["scope"] == name and
                          p["comparison"] == gap and r["seed"] == p["seed"]]
                assert len(values) == 4
                check(r[gap], sum(float(p["contribution"]) for p in values))
        for epoch in ["10", "30", "60"]:
            for role in ["train", "outer"]:
                rows = [r for r in epochs if r["scope"] == name and r["split"] == role
                        and r["epoch"] == epoch]
                assert len(rows) == 6
                avg, = [r for r in rows if r["seed"] == "mean"]
                for key in ARMS + PAIRS:
                    check(avg[key], mean(float(r[key]) for r in rows if r["seed"] != "mean"))
                    if epoch == "60" and role == "outer":
                        check(row[key], avg[key])
    print("Verified 75 receipts, 16 scopes, all epochs, seeds, domains and paired contributions.")


if __name__ == "__main__":
    main()
