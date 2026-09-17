# 06｜交接状态与下一步规划

## 1. 当前可交接状态

已完成：

- leakage-safe 规范数据、split 和评估协议；
- Li 10-dataset A0-PM / Full / 历史 Final 三种子；
- Na-ion / Zn-ion A0-PM 与 Full 三种子；
- A0-FM 与 PCSA-NoPattern 单种子机制消融；
- failure analysis 与域级负结果归档；
- 可恢复的 baseline 调度、状态文件和审计脚本。

进行中：严格同协议 BatteryMFormer / CPTransformer / iTransformer 108-cell 矩阵。仓库中的 `status/` 是提交时快照，不是自动实时服务。

## 2. 接手者第一天清单

1. 阅读 README 与 `docs/01`—`docs/04`，确认不会混用历史协议。
2. 用 `git status` 确保工作树干净；创建自己的实验分支。
3. 获取规范数据包后校验 manifest/hash，不重新解释数据集身份。
4. 运行 `pytest -q` 和 preflight。
5. 用 `--status` 检查矩阵，始终使用 `--resume` 恢复。
6. 新结果先写机器可读 JSON/CSV，再更新 Markdown；不要反向手改数字。

## 3. 下一阶段优先级

### P0：完成并冻结 baseline 表

- 等待 108/108 cells；
- 检查每个 cell 的 success marker、配置 hash 与预测文件；
- 按与 PCSA 相同的 K=100、physical-battery-first 规则聚合；
- 更新主表前执行 paired/hierarchical uncertainty audit。

这是当前唯一会改变论文横向排名的未完成工作。

### P1：做论文级稳健性，而不是继续堆模块

- 对 Li 的正迁移域与 Stanford_2 负迁移域做 calibration/trajectory plots；
- 报告数据集等权和 battery micro 两种视角，但只把前者作为主结论；
- 将 Na 的强收益与 Zn 的不确定结果放在同一张跨体系表中，避免选择性呈现。

### P2：如果要继续改模型

优先研究“可验证的负迁移控制”，而不是增加一个更复杂 residual：

- 预注册 source-only gate；
- 在 validation 域上锁定阈值；
- 先要求 gate 不损害已知正迁移域，再一次性打开 outer domains；
- 失败则完整保留，不因结果重选 support metric。

## 4. 不推荐路线

- 重新启用 GRU 只为了追求 0.06 pp 的 Li 聚合增益；
- 在看过 outer test 后继续设计针对 Stanford 的 gate；
- 用单 seed 机制消融宣称因果机制；
- 用更多参数或更宽 head 充当算法创新证据；
- 删除负结果或只汇报 Na、不汇报 Zn。

## 5. 版本维护约定

- `main` 只接收通过测试、审计且带结果来源的变更；
- 每个新实验在 `configs/` 固定协议，在 `results/` 写状态和事实源，在 `docs/` 更新声明边界；
- commit message 应描述科学变更，例如 `Add 3-seed Zn baseline under locked K100 protocol`；
- 大文件使用外部对象存储/发布包并记录 SHA-256，不使用普通 Git；
- 发布 tag 建议采用 `protocol-v1`, `paper-table-v1` 等可解释名称。

## 6. 优势、风险与置信度

优势：当前链路能追溯到代码、配置、逐电池结果和历史反证；协议边界明确。

风险：baseline 尚未完成；原始数据和预训练权重不能由 GitHub 单独恢复；第三方 Moirai 预训练数据暴露未知；历史目录含不同协议，误用会产生错误结论。

交接完整性置信度：高；“仅克隆 GitHub 即可从零训练”的置信度：低，因为受数据授权和外部权重约束。
