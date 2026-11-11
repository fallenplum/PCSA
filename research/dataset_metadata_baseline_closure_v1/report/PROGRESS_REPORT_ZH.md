# 数据来源与强基线接续研究阶段交付

## 当前工件

已完成冻结576块电池的十来源元数据重建及130行字段支持矩阵，保留各字段来源与缺失值。源训练审计覆盖210份真实历史及10,797条epoch记录。

源域优化主矩阵为90个V1单元及30个TimeV2单元，共120次。TimeV2训练时按microbatch8共同计算官方FFT周期，评价按单电池执行，原参数与初始化不变。此前TimeV1的四次工程中止尝试单列成本。Samba采用独立登记的统一FP64推理规则复用30个原source-selected模型。

| 接收的公开元数据 | 已完成回执数 |
|---|---:|
| V1 source训练快照 | 90 |
| V1 source独立复算快照 | 90 |
| V1 target评价快照 | 0 |
| TimeV2 source训练 | 19 /30 |
| TimeV2 source独立复算 | 18 /30 |
| TimeV2 target评价 | 0 /30 |
| Samba FP64 source | 30 /30 |
| Samba FP64 target | 0 /30 |

计数来自本次明确提供的metadata快照。V1快照保留当时登记的单元身份，最终合并门明确筛选90个非TimeV1单元与30个TimeV2单元。GPU实时进度由执行记录另行核实。历史聚合草图保留其原有draft状态，统一训练结果将在完整评分后接入。

## 研究边界

输入沿用前100条provided-record的VIQ与point mask。元数据用于解释队列，部署信息预算保持既有定义。

已有来源和三种子存在历史研发曝光。Source监督覆盖与无支持query行的边界保留在源域审计。

## 文件入口

- 元数据矩阵与来源说明位于metadata。
- 训练、数值规则和作图代码位于code。
- 脱敏锁、fit及评分回执位于configs、report和results。
- 公共聚合图位于figures。

PUBLISH_MANIFEST记录原件SHA、公开文件SHA和脱敏来源。私有科学工件保存在授权存储。

## 既有数组复算

本次接入360个既有评价单元的数组认证，状态为PASS。包括后续恢复的Vanilla-Mamba2-Flow工件。图表仍标注既有候选，120次新训练和Samba统一数值复算结果将在全部评分后更新。
