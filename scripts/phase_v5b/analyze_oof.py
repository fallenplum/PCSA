"""Release paired V5b summaries only after validating every completion receipt."""
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HELPER = next(p/"ElectroSSM_V5b_跨度归因.py" for p in (HERE, HERE.parents[1])
              if (p/"ElectroSSM_V5b_跨度归因.py").is_file())
spec = importlib.util.spec_from_file_location("attribution", HELPER)
attr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(attr)
CORE = {"CALCE", "HUST", "ISU_ILCC", "MATR", "SNL", "Stanford_2", "Tongji"}
PAIRS = [(0, 1), (0, 2), (1, 2)]
GAPS = ["Local-A0", "G7-A0", "G7-Local"]
BANDS = ["1-200", "201-500", "501-1000", "1001+"]
DRAWS = 10000


def reduce_valid(x, axis):
    assert not np.isinf(x).any()
    n = np.isfinite(x).sum(axis=axis)
    return np.divide(np.nansum(x, axis=axis), n, where=n > 0,
                     out=np.full(n.shape, np.nan))


def paired(x, groups, domains, equal):
    """x is [cell,seed,metric]. Draw whole clusters and independent seed counts."""
    assert np.isfinite(x).all()
    rng = np.random.default_rng(2026)
    ns = x.shape[1]
    seed_weights = rng.multinomial(ns, np.full(ns, 1/ns), size=DRAWS)/ns
    draws = np.zeros((DRAWS, x.shape[-1]))
    seed_means = []
    strata = np.unique(domains) if equal else [None]
    if equal:
        assert sum(len(set(groups[domains == d])) for d in strata) == len(set(groups))
    for d in strata:
        keep = domains == d if equal else np.ones(len(groups), bool)
        block = x[keep]
        seed_means.append(block.mean(0))
        _, inverse, counts = np.unique(groups[keep], return_inverse=True, return_counts=True)
        g = len(counts)
        totals = np.zeros((g, ns, x.shape[-1]))
        np.add.at(totals, inverse, block)
        for i in range(0, DRAWS, 250):
            w = rng.multinomial(g, np.full(g, 1/g), size=250)
            num = (w @ totals.reshape(g, -1)).reshape(250, ns, -1)
            draws[i:i+250] += np.einsum("bs,bsm->bm", seed_weights[i:i+250], num)/(w@counts)[:, None]
    means = np.mean(seed_means, axis=0)
    return means, np.quantile(draws/len(strata), [.025, .975], axis=0)


def attribute(y, valid, stop, s, delta, scores):
    """Compare split_gap against the repository's original per-prefix evaluation."""
    parts = np.full((3, 4), np.nan)
    conditional = np.full((3, 4), np.nan)
    idx = np.flatnonzero(valid[s:int(stop)])
    if valid[s-1] and len(idx):
        errors = (delta[:, idx].astype(float) - (y[s+idx]-y[s-1]))**2 * 1e6
        for b, (lo, hi) in enumerate(attr.BANDS):
            hit = idx >= lo-1
            if hi is not None:
                hit &= idx < hi
            if hit.any():
                conditional[:, b] = errors[:, hit].mean(1)
    for p, (a, b) in enumerate(PAIRS):
        out = attr.split_gap(y, valid, stop, s, delta[a], delta[b])
        if out is None:
            assert np.isnan(scores).all()
            continue
        np.testing.assert_allclose([out["ref"], out["alt"]], scores[[a, b]], rtol=1e-10, atol=1e-7)
        np.testing.assert_allclose(out["band_gap"], conditional[b]-conditional[a], atol=1e-7, rtol=1e-10)
        parts[p] = out["contrib"]
    return parts, conditional


def verify(root, units, checks, digest):
    jobs = {(k, seed, arm): root/f"f{k}_s{seed}_{arm}" for k, seed, arm in units}
    pending = [p.name for p in jobs.values() if not (p/"done.json").is_file()]
    if pending:
        raise SystemExit(f"{len(pending)} units pending. Evaluation remains closed.")
    assert len(jobs) == 75
    gate = json.loads((root/"preflight.json").read_text())
    assert gate["prepared"] == digest(root/"prepared.json")
    for f, h in gate["code"].items():
        assert digest(HERE/f) == h
    receipt = json.loads((root/"prepared.json").read_text())
    for f, h in receipt["files"].items():
        assert digest(root/f) == h
    lock = digest(root/"preflight.json")
    orders, receipts = {}, []
    for (k, seed, arm), path in jobs.items():
        done = json.loads((path/"done.json").read_text())
        assert (done["fold"], done["seed"], done["arm"]) == (k, seed, arm)
        assert done["lock"] == lock and done["steps"] == 3480 and done["epochs"] == 60
        assert orders.setdefault((k, seed), done["order"]) == done["order"]
        assert set(done["files"]) == {"resume.pt", *(f"e{e}.pt" for e in checks)}
        for f, h in done["files"].items():
            assert digest(path/f) == h
        receipts.append(done)
    return jobs, receipts


def collect(data, jobs, load, seeds, arms, checks, prefixes):
    y = data["labels"]["soh_target"].numpy().astype(float)
    valid = data["labels"]["soh_label_valid"].numpy().astype(bool)
    stop = data["labels"]["eol_cycle_number"].numpy()
    n = len(y)
    assert n == 578
    shape = (n, len(seeds), len(prefixes), len(arms))
    outer = np.full((3, *shape), np.nan)
    train = np.full((3, 5, *shape), np.nan)
    parts = np.full((*shape, 4), np.nan)
    cond = np.full_like(parts, np.nan)
    for k in range(5):
        held = np.flatnonzero(data["fold"] == k)
        fit = np.flatnonzero(data["fold"] != k)
        for z, seed in enumerate(seeds):
            pred = []
            for a, arm in enumerate(arms):
                for e, epoch in enumerate(checks):
                    batch = load(jobs[k, seed, arm]/f"e{epoch}.pt")
                    train[e, k, fit, z, :, a] = batch["train"]
                    outer[e, held, z, :, a] = batch["outer"]
                    if epoch == 60:
                        pred.append(batch["delta"])
            for r, i in enumerate(held):
                for j, s in enumerate(prefixes):
                    delta = np.stack([d[r, j] for d in pred])
                    parts[i,z,j], cond[i,z,j] = attribute(y[i], valid[i], stop[i], s, delta,
                                                          outer[-1,i,z,j])
    expected = np.array([[v[s-1] and v[s:int(end)].any() for s in prefixes]
                         for v, end in zip(valid, stop)])
    assert expected.sum() == 2309 and expected.any(1).all()
    assert (np.isfinite(outer) == expected[None,:,None,:,None]).all()
    assert (np.isfinite(train).sum(1) == 4*expected[None,:,None,:,None]).all()
    assert (np.isfinite(parts) == expected[:,None,:,None,None]).all()
    return (reduce_valid(outer, 3), reduce_valid(reduce_valid(train, 1), 3),
            reduce_valid(parts, 2), reduce_valid(cond, 2))


def gaps(x):
    return np.stack([x[...,b]-x[...,a] for a,b in PAIRS], axis=-1)


def scopes(domains):
    all_cells = np.ones(len(domains), bool)
    yield "Train_578", False, all_cells
    yield "10_domains", True, all_cells
    for label, ds in (("core7", CORE), ("other6", CORE-{"Stanford_2"})):
        mask = np.isin(domains, list(ds))
        assert set(domains[mask]) == ds
        yield label+"_cell", False, mask
        yield label+"_domain", True, mask
    for d in sorted(set(domains)):
        yield d, False, domains == d

def aggregate(data, outer, train, parts, conditional, seeds, arms, checks):
    groups, domains = data["groups"], data["domains"]
    np.testing.assert_allclose(parts.sum(-1), gaps(outer[-1]), atol=1e-7, rtol=1e-10)
    tables = {name: [] for name in ["overall", "by_domain", "epochs", "seeds", "bands", "band_seeds"]}
    for label, equal, mask in scopes(domains):
        ds, g = domains[mask], groups[mask]
        def mean(x):
            if equal:
                return np.mean([x[ds == d].mean(0) for d in np.unique(ds)], axis=0)
            return x.mean(0)
        def coverage(selected):
            return dict(cells=int(selected.sum()), groups=len(set(g[selected])), domains=len(set(ds[selected])))
        base = dict(scope=label, weighting="domain" if equal else "cell")
        total = dict(**base, **coverage(np.ones(len(g), bool)))
        final = outer[-1, mask]
        x = np.concatenate([gaps(final), parts[mask].reshape(len(ds), len(seeds), 12)], axis=-1)
        per_seed, ci = paired(x, g, ds, equal)
        avg = per_seed.mean(0)
        np.testing.assert_allclose(avg[3:].reshape(3,4).sum(1), avg[:3], atol=1e-7)
        summary = {**total, **dict(zip(arms, mean(final).mean(0)))}
        for p, name in enumerate(GAPS):
            summary.update({name:avg[p], name+"_lo":ci[0,p], name+"_hi":ci[1,p]})
        tables["by_domain" if label in domains else "overall"].append(summary)
        for e, epoch in enumerate(checks):
            for role, values in (("train", train), ("outer", outer)):
                scores = mean(values[e,mask])
                for z, seed in enumerate([*seeds, "mean"]):
                    row = scores.mean(0) if seed == "mean" else scores[z]
                    tables["epochs"].append(dict(**base, epoch=epoch, split=role, seed=seed,
                                                  **dict(zip(arms, row)), **dict(zip(GAPS, gaps(row)))))
                    if role == "outer" and epoch == 60 and seed != "mean":
                        tables["seeds"].append(tables["epochs"][-1])
        for b, band in enumerate(BANDS):
            cond = conditional[mask,:,:,b]
            covered = np.isfinite(cond[:,0,0])
            assert (np.isfinite(cond) == covered[:,None,None]).all()
            # Conditional means include only domains and prefixes with coverage.
            cm = np.full((len(seeds),3), np.nan)
            if covered.any():
                cm = (np.mean([cond[covered & (ds == d)].mean(0) for d in set(ds[covered])], axis=0)
                      if equal else cond[covered].mean(0))
            for p, name in enumerate(GAPS):
                col = 3+p*4+b
                detail = dict(**base, comparison=name, band=band, **coverage(covered))
                tables["bands"].append(dict(**detail, contribution=avg[col], lo=ci[0,col], hi=ci[1,col],
                                             **dict(zip(arms, cm.mean(0))), conditional_gap=gaps(cm.mean(0))[p]))
                for z, seed in enumerate(seeds):
                    tables["band_seeds"].append(dict(**detail, seed=seed, contribution=per_seed[z,col],
                                                      **dict(zip(arms, cm[z])), conditional_gap=gaps(cm[z])[p]))
    return tables


def report(tables):
    out = ["# ElectroSSM V5b 工况分组折外对照", "",
           "第 60 轮 Cell Change MSE × 10⁶，越小越好。差值为左侧减右侧，正值有利于右侧。"
           "每颗电池先平均有效前缀，再对电池和种子等权。domain 行先求各域均值。",
           "五折均按工况分组。既有明细可核对 568 颗，其余 10 颗按原规则重建。"
           "共 578 颗、271 簇、2,309 个有效电池与前缀组合。", ""]
    def interval(r, key):
        return f"{r[key]:.3f} [{r[key+'_lo']:.3f}, {r[key+'_hi']:.3f}]"
    for title, key in [("全体及预设子集","overall"), ("各域","by_domain")]:
        out += ["## "+title, "", "|范围|电池/工况|A0|Local|G7|Local−A0|G7−A0|G7−Local|",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in tables[key]:
            line = [row["scope"], f"{row['cells']}/{row['groups']}"]
            line += [f"{row[a]:.3f}" for a in ["A0","Local","G7"]]
            out.append("|"+"|".join(line+[interval(row, g) for g in GAPS])+"|")
        out.append("")
    r = tables["overall"][0]
    def direction(r, key):
        return 1 if r[key+"_lo"] > 0 else (-1 if r[key+"_hi"] < 0 else 0)
    rec, net = [direction(r, key) for key in GAPS[:2]]
    effect = {-1:"完整递推误差高于 Local", 0:"Local−A0 区间包含零，递推增益未获确认",
              1:"完整递推相对 Local 降低了误差"}[rec]
    relative = {-1:"整体编码方案仍落后于 G7", 0:"相对 G7 的优势尚不确定",
                1:"A0 优于 G7"}[net]
    if rec <= 0 and net > 0:
        relative += "，该优势只能支持局部上下文或其他编码器差异的解释"
    support = [d["scope"] for d in tables["by_domain"] if direction(d, GAPS[0]) > 0]
    qualifier = "，仅 "+support[0]+" 的分域区间完全为正" if len(support)==1 else ""
    out += ["## 结论", "", f"在这次固定分折的电池等权比较中，{effect}，{relative}{qualifier}。", "",
            "## 跨度贡献", ""]
    for key in GAPS:
        items = [d for d in tables["bands"] if d["scope"]=="Train_578" and d["comparison"]==key]
        out += ["- "+key+" 的贡献依次为 "+"、".join(f"{d['band']} 圈 {d['contribution']:+.4f}"
                 for d in items)+"。"]
    out += ["", "## 解释范围", "",
            "按工况簇和种子配对重抽 10,000 次，报告百分位 95% 区间。域等权时在域内抽簇，"
            "各域共用种子抽样。仅描述固定分折，RWTH 和 UL_PUR 各仅一簇，区间只反映种子变化。",
            "core7 含 CALCE、HUST、ISU_ILCC、MATR、SNL、Stanford_2 和 Tongji。other6 去掉 Stanford_2。",
            "bands.csv 提供贡献区间、条件误差及覆盖数。空跨度贡献为零，未覆盖的条件误差记为 NaN。"
            "seeds.csv 和 band_seeds.csv 列出各种子，epochs.csv 按电池平均四次折内训练预测的误差，"
            "与唯一折外预测误差并列。所有跨度和中途轮次仅作描述。",
            "本实验只比较跨步递推的增量。顺序敏感性与选择性衰减贡献需独立验证。"
            "RC 输入和区域读出仍可利用其他位置，结果不能确证长程记忆、物理状态或新化学体系泛化。"]
    return "\n".join(out)+"\n"


def main():
    from prepare_oof import OUT, SEEDS, ARMS, CHECKS, PREFIX, digest, write_rows
    from train_oof import UNITS, load
    jobs, receipts = verify(OUT, UNITS, CHECKS, digest)
    assert digest(HELPER) == "fc9efc8c471af5fc12f668c81a1a172b4b6a6ea873ad256ba7f8eb0906f1cbdd"
    attr.self_test()
    data = load(OUT/"train.pt")
    arrays = collect(data, jobs, load, SEEDS, ARMS, CHECKS, PREFIX)
    tables = aggregate(data, *arrays, SEEDS, ARMS, CHECKS)
    dst = OUT/"summaries"
    dst.mkdir(exist_ok=True)
    for name, rows in tables.items():
        write_rows(dst/(name+".csv"), rows)
    (dst/"report.md").write_text(report(tables), encoding="utf-8")
    (dst/"receipts.json").write_text(json.dumps(receipts, indent=2))
    record = dict(analyzer=digest(Path(__file__)), helper=digest(HELPER),
                  units=len(jobs), bootstrap=DRAWS, passed=True,
                  files={p.name:digest(p) for p in dst.iterdir() if p.name!="complete.json"})
    (dst/"complete.json").write_text(json.dumps(record, indent=2))
    print("All checks passed", dst)


if __name__ == "__main__":
    main()

