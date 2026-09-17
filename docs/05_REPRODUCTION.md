# 05｜复现实验

## 1. 环境

参考环境：Python 3.11、PyTorch 2.5、CUDA 12.1。

```bash
conda env create -f environment.yml
conda activate battery-paper
pytest -q
```

首次接手者应先运行：

```bash
python scripts/audit_dataset_identity.py
python scripts/audit_baseline_data_dependencies.py
python scripts/audit_git_safety.py
python scripts/preflight_paper_matrix.py --mode local-package
```

只有 preflight 返回 `READY-FOR-LI-LODO` 才应启动正式矩阵。

## 2. 不在 Git 中的资产

以下内容必须从项目所有者或数据原作者处获得：

- 原始 BatteryLife / Li / Na / Zn 数据；
- `data/paper_canonical_data_v1/` 规范化数据包；
- Moirai-MoE 预训练权重；
- 已训练 LoRA、feature archive 与 checkpoint（若选择复用）。

不要把这些资产提交到 Git。`.gitignore` 已覆盖常见格式，但推送前仍须运行安全审计。

## 3. 端到端数据与 Moirai-PCSA

```bash
python scripts/build_paper_canonical_corpus.py --source-root <SOURCE_ROOT>
python scripts/build_lodo_splits.py
python scripts/build_crosschem_splits.py
python scripts/preflight_paper_matrix.py --mode local-package

python scripts/run_li_lodo_matrix.py --group paper --resume --gpus auto
python scripts/finalize_li_lodo.py --group paper

python scripts/run_crosschem_matrix.py --group paper --resume --gpus auto --workers-per-gpu 2
python scripts/finalize_crosschem_paper_group.py
```

矩阵脚本内部按 fold/seed 调用 LoRA、feature extraction 与 head training；不要手工改 test fold 来复用不匹配的表示。

## 4. 机制消融

```bash
python scripts/run_mechanism_ablation_v1.py --resume --workers 2 --gpu 0
python scripts/finalize_mechanism_ablation_v1.py
python scripts/build_pcsa_failure_analysis.py
```

该实验固定 seed=2024，复用 clean LoRA/features，只重新训练 A0-FM 与 PCSA-NoPattern heads。结果是机制描述证据，不替代三种子主表。

## 5. 严格 baseline

当前本机选择的可比 baseline 为 BatteryMFormer、CPTransformer、iTransformer：

```bash
python scripts/run_selected_baselines_local.py --status
python scripts/run_selected_baselines_local.py --resume --gpus auto
```

调度器在显存允许时并行运行 BatteryMFormer 与 iTransformer；CPTransformer 串行，以降低 8 GB GPU 的 OOM 风险。完整范围为：

- Li: 10 datasets × 3 baselines × 3 seeds = 90 cells；
- Na/Zn: 2 targets × 3 baselines × 3 seeds = 18 cells；
- 合计 108 cells。

## 6. 结果复核

机器可读事实源：

- `results/LI_LODO_PAPER_K100.json`
- `results/CROSSCHEM_PAPER_K100.json`
- `results/MECHANISM_ABLATION_V1_K100.json`
- `results/PCSA_FAILURE_ANALYSIS.json`

CSV 保存逐电池/逐 seed 或聚合层数据。JSON 中的 `status`、样本数、指标定义、CI 和 claim boundary 必须与文档一致。

## 7. 常见错误

- 把 K=1..100 pooled MAPE 当成 K=100；
- 把 Tongji1/2/3 当作三个数据集；
- 在 test 上做 early stopping 或选模型；
- 复用来自不同 split 的 LoRA/features；
- 把 single-seed mechanism CI 当成 seed-robust CI；
- 把历史三折或 contaminated 结果与当前十数据集结果拼成同一主表。
