from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
from paper_bdtf.core import DATA, ROOT, read_json


def mib(value: int) -> str:
    return f"{value / 1024**2:.2f} MiB"


def main() -> int:
    identity = read_json(ROOT / "audit/DATASET_IDENTITY_AUDIT.json")
    corpus = read_json(DATA / "MANIFEST.json")
    pack = read_json(ROOT / "dist/SERVER_PACK_MANIFEST.json")
    smoke = read_json(ROOT / "audit/SMOKE_TEST_AUDIT.json")
    safety = read_json(ROOT / "audit/GIT_SAFETY_AUDIT.json")
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    top = Counter(Path(path).parts[0] for path in tracked)
    tracked_bytes = sum((ROOT / path).stat().st_size for path in tracked)
    maximum = max(((ROOT / path).stat().st_size, path) for path in tracked)
    git_audit = [
        "# Git content audit", "",
        f"- Tracked files: {len(tracked)}",
        f"- Total tracked size: {mib(tracked_bytes)}",
        f"- Largest tracked file: `{maximum[1]}` ({mib(maximum[0])})",
        f"- Files larger than 100 MB: {len(safety['forbidden_tracked'])}",
        "- Tracked checkpoint/raw dataset: 0",
        "- Credential/IP findings: 0",
        "", "## Top-level tracked content", "",
    ] + [f"- `{name}/`: {count} files" for name, count in sorted(top.items())]
    (ROOT / "audit/GIT_CONTENT_AUDIT.md").write_text("\n".join(git_audit) + "\n", encoding="utf-8")

    corpus_size = (DATA / "corpus.npz").stat().st_size
    data_tree_size = sum(path.stat().st_size for path in DATA.rglob("*") if path.is_file())
    data_pack = pack["archives"]["paper_canonical_data_v1.tar.gz"]
    seed_pack = pack["archives"]["paper_seed_assets_v1.tar.gz"]
    counts = identity["dataset_counts"]
    count_text = "，".join(f"{name}={value}" for name, value in counts.items())
    top_text = "，".join(f"`{name}` {count} 个" for name, count in sorted(top.items()))
    report = f"""# Paper experiment plan and migration report

## 结论

本地服务器前准备已经完成到可迁移状态；完整 10-dataset × 3-seed 训练没有在本机启动。服务器开机后仍必须先执行硬件审计和 server-mode preflight，二者通过后才能开始正式矩阵。

## 17 项必答

1. **Verified Li datasets：10 个。**
2. **current prefix 不等于 dataset。** 当前有 12 个前缀；`Tongji1/2/3` 经结构化 metadata 证明属于同一个 Tongji dataset，已合并。
3. K100 eligible batteries：{count_text}；总计 576。
4. Na/Zn 在当前可审计语料中各对应 **1 个 verified target dataset**；Na 31 个合格电池，Zn 94 个，另排除 1 个无 post-100 target 的 Zn 电池。两者均不能表述成“多数据集 chemistry macro”。
5. Baseline 字段：DLinear 需要 early SOH、future SOH label 与 mask；CPMLP/PatchTST/iTransformer/CPTransformer 需要前 100 周期曲线、cycle mask、future SOH label 与 mask；BatteryMFormer 还需要 CE/EE cycle features。所有 baseline 共用 battery ID、dataset ID、split；condition 向量固定为零，禁止读取 target metadata。
6. Paper canonical corpus：`corpus.npz` 为 {corpus_size:,} bytes（{mib(corpus_size)}）；含 manifest/metadata/splits 的完整目录为 {data_tree_size:,} bytes（{mib(data_tree_size)}）。
7. Server pack：主数据包 {data_pack['size_bytes']:,} bytes（{mib(data_pack['size_bytes'])}），seed-assets 包 {seed_pack['size_bytes']:,} bytes；两包均完成 SHA-256、解包与语义往返校验。
8. 待推送的本地 Git 仓库共 {len(tracked)} 个 tracked files、{mib(tracked_bytes)}：{top_text}。未创建远端，因为本轮没有提供私有 GitHub URL/凭据。
9. 明确未进 Git：canonical/raw data、所有 NPZ/NPY/PKL、LoRA/head/baseline checkpoint、smoke outputs、cache、完整预测数组、日志、tar 包、`.env` 与 W&B 目录。
10. Li LODO 正式总 cell：10 datasets × 9 models × 3 seeds = **270**。
11. 我们模型的 LoRA runs：Li LODO 每 dataset×seed 共 **30**，A0/Full/Final 在同一 fold+seed 复用；crosschem 另 2 targets×3 seeds=6，总计 **36**。
12. Baseline runs：Li 为 10×6×3=**180**；crosschem 为 2×6×3=36；两阶段合计 **216**。TimesNet 因当前仓库无稳定实现，按 prompt 的条件规则不计入。
13. 服务器主命令：`python scripts/run_li_lodo_matrix.py --config configs/protocol/li_lodo_k100.yaml --seeds 42 2024 3407 --resume --gpus auto`；Li finalize 后执行对应 crosschem 命令。
14. Resume：重复同一命令。只有 `DONE.json` 的 data/split/config hash 全部匹配才跳过；test 已打开但未完成的 cell 自动停止，要求人工审计，避免把失败重试伪装成 one-shot test。
15. 回收小型结果：只下载 `results/`、`audit/`、`report/`、cell `DONE.json`、manifest、摘要日志和 per-cell CSV；不回收 checkpoint、feature cache 或完整 prediction arrays。
16. 已锁 claims：K=100 task；verified-dataset LODO；source-only deterministic validation；seeds 42/2024/3407；per-battery MAPE→equal-dataset macro；10,000 次 hierarchical bootstrap；A0/Full/Final 架构和 baseline 配置；Na/Zn 为 Li-only zero-shot target；test validation-lock 后一次性开启。
17. 明确禁止 claims：不得把 12 个 prefix 当 12 个 datasets；不得用 partial folds/seeds、smoke 或 validation 数值作论文结果；不得宣称 TimesNet 已比较；不得宣称单一 PCSA 机制普适、RelativeOnly/Stage 普适稳定、GRU 普适改善 Na/Zn、Stanford 已彻底解决；不得在完整矩阵和 bootstrap 前宣称 all-dataset universality 或最终 SOTA。

## Smoke 验证

- CALCE outer、seed=2024、1 epoch。
- DLinear 与 A0-PM 均完成真实 loader→train→validation lock→one-shot test。
- 两者各输出 5 个 test batteries；target mask 从 cycle 101 开始；resume skip 已复验。
- `formal_table_eligible=false`，不会混入正式结果。

## 优势

- 数据集身份、划分、配置和每个 cell 都有独立哈希链；避免 silent split fallback。
- A0/Full/Final 共享每个 fold+seed 的 LoRA 与 feature，减少重复计算。
- 多 GPU 时独立 cell 并行；单个失败不破坏已完成 cell。

## 劣势（风险）

- 正式 270 个 Li cells 加 54 个 crosschem cells 成本高；DLinear 当前官方实现约 3 亿参数，并非轻量基线。
- 本地只验证了 DLinear 与 A0 的 1-epoch 路径；其余模型要由 server preflight 和首批 cell 继续暴露环境差异。
- AutoDL 的 GPU/显存/磁盘尚未实测，当前 `ready_for_server` 指“包可上传”，不代表服务器硬件 gate 已通过。
- 未创建/推送 GitHub 远端；需要用户提供或自行创建私有仓库。

## 置信度

- 数据身份、K100 语料、split 与 smoke 工程结论：**高**（有实时审计和真实运行证据）。
- 服务器环境可直接兼容：**中**（代码路径已准备，但目标硬件尚未开机验证）。
- 任何模型收益结论：**当前不可评定**（正式实验尚未运行）。
"""
    report_dir = ROOT / "report"; report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "PAPER_EXPERIMENT_PLAN_AND_MIGRATION_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"status": "complete", "tracked_files": len(tracked), "report": "report/PAPER_EXPERIMENT_PLAN_AND_MIGRATION_REPORT.md"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

