# Paper experiment plan and migration report

> **历史计划（已被当前执行状态替代）**：本文记录最初的 6-baseline/服务器迁移方案，用于审计来路，不代表当前 3-baseline 本机矩阵。当前状态与命令以根目录 README、`docs/05_REPRODUCTION.md` 和 `status/` 为准。

## 结论

本地服务器前准备已经完成到可迁移状态；完整 10-dataset × 3-seed 训练没有在本机启动。服务器开机后仍必须先执行硬件审计和 server-mode preflight，二者通过后才能开始正式矩阵。

## 17 项必答

1. **Verified Li datasets：10 个。**
2. **current prefix 不等于 dataset。** 当前有 12 个前缀；`Tongji1/2/3` 经结构化 metadata 证明属于同一个 Tongji dataset，已合并。
3. K100 eligible batteries：CALCE=5，HUST=44，ISU_ILCC=142，MATR=103，MICH=30，RWTH=48，SNL=32，Stanford_2=101，Tongji=69，UL_PUR=2；总计 576。
4. Na/Zn 在当前可审计语料中各对应 **1 个 verified target dataset**；Na 31 个合格电池，Zn 94 个，另排除 1 个无 post-100 target 的 Zn 电池。两者均不能表述成“多数据集 chemistry macro”。
5. Baseline 字段：DLinear 需要 early SOH、future SOH label 与 mask；CPMLP/PatchTST/iTransformer/CPTransformer 需要前 100 周期曲线、cycle mask、future SOH label 与 mask；BatteryMFormer 还需要 CE/EE cycle features。所有 baseline 共用 battery ID、dataset ID、split；condition 向量固定为零，禁止读取 target metadata。
6. Paper canonical corpus：`corpus.npz` 为 30,150,198 bytes（28.75 MiB）；含 manifest/metadata/splits 的完整目录为 30,441,496 bytes（29.03 MiB）。
7. Server pack：主数据包 29,606,362 bytes（28.23 MiB），seed-assets 包 4,289 bytes；两包均完成 SHA-256、解包与语义往返校验。
8. 待推送的本地 Git 仓库共 234 个 tracked files、1.50 MiB：`.gitignore` 1 个，`README.md` 1 个，`audit` 8 个，`baselines` 70 个，`compat` 1 个，`configs` 5 个，`docs` 3 个，`environment.yml` 1 个，`paper_models` 7 个，`report` 1 个，`requirements-lock.txt` 1 个，`research` 5 个，`results` 1 个，`scripts` 27 个，`src` 101 个，`tests` 1 个。未创建远端，因为本轮没有提供私有 GitHub URL/凭据。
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
