# N46 数据与复用协议复核

日期：2026-10-17。范围：只读复核既有数据、角色、统计量、坐标和完整 BatteryMFormer 工件身份；不训练模型，不读取外层标签值用于选型。机器可读证据见同目录 `N46_DATA_PROTOCOL_REVIEW.json`。

## 1. 当前可用入口

当前研究工作区没有 `cache/fold_corpora`。既有完整折缓存位于：

`D:/develop/patchtst/battery_ai/_n40_prefix_adaptive_refinement_worktree/cache/fold_corpora/`

首轮只读使用 `HUST.npz`、`ISU_ILCC.npz`、`RWTH.npz`、`MATR.npz`，每份约 24.98 MB。不得调用 `n35_common.load_task` 的自动物化分支；本工作区不保存 canonical `corpus.npz`。N46 显式定位既有折文件，再使用未修改的 N14 角色提取规则。主 canonical corpus 位于主工作区 `battery-tsfm-bdtf-paper/data/paper_canonical_data_v1/corpus.npz`；原始文件入口为 `D:/develop/patchtst/BatteryLife/dataset`，本轮不重新处理原文件。

热文件缓存下，读取前缀相关数组、计算 source-train 统计量及身份元数据约 0.46–0.53 秒/任务；实际完整 Dataset 构造、GPU 传输和训练成本另行测量。压缩 NPZ 不能直接当作有效的 mmap 输入；可以只在 RAM/GPU 缓存当前任务张量，避免每 epoch 重解压。

## 2. 角色与数据身份

| Outer（全排除） | Inner（仅最终内部评价） | Source train | Source validation | Inner 电池数 |
|---|---|---:|---:|---:|
| HUST | ISU_ILCC | 352 | 38 | 142 |
| ISU_ILCC | MATR | 299 | 32 | 103 |
| RWTH | Stanford_2 | 386 | 41 | 101 |
| MATR | Tongji | 365 | 39 | 69 |

N14 先保留原 split 的 train/val，排除全部 outer test；inner 包括该内部域原有的 train 和 val；真正 source train/validation 都排除 inner 整域。三角色 battery ID 不重叠。全部前缀第100圈有效。

四份折文件 SHA256、角色 ID 集合/哈希、source-train 统计量均与已有 N44 完整锁精确一致。JSON 保留每份文件的完整哈希、每角色 ID、域组成、统计量以及原生 N36 兼容的统计哈希。没有借助 outer 结果重新选择任务。

## 3. 精确输入合同

| 原数组 | 形状 | 原存储精度 | N46 用法 |
|---|---|---|---|
| cycle_curve_data | 576×100×4×300 | float16 | 转 FP32，按 source-train 四通道统计量标准化；不声称恢复存储前精度 |
| soh_input | 576×100 | float32 | encoded SOH；锚点/响应使用未做 source z-score 的数值 |
| cycle_features | 576×100×2 | float32 | 沿用旧统计函数，但 V4 输入将两个辅助 physical 槽置零 |
| cycle_attn_mask | 576×100 | bool | 已观测有效循环掩码 |
| soh_trajectory | 576×5000 | float32 | 仅合法角色的训练/评价标签，不进入 forward |
| trajectory_mask | 576×5000 | bool | 仅损失/评价，不进入 forward |

`physical` 必须为 `[source-standardized encoded SOH, 0, 0]`。`encoded_soh_prefix` 必须来自标准化前 `soh_input`；两者不能互换。第四曲线通道为既有合成采样坐标，不是实测 SOC。电流已是 canonical 表示，不重复除额定容量。

NPZ 加载可能先解压整列再切行，因此这里只确认统计、Dataset 和计算图的角色边界，不声称 OS 从未读取任何 outer/future 字节。

## 4. 保留训练与推断的原坐标差异

- 训练 target gather：`np.rint(np.linspace(100,4999,128)).astype(np.int64)`，float64 linspace 后 nearest-even。
- 原 core 推断网格：`torch.linspace(100.,4999.,128)`，默认 FP32，**不取整**。
- 插值沿用原 `torch.searchsorted` 与相邻两点线性插值；训练整数索引和推断浮点网格最多相差约 0.4961 个 index，这是既有实现身份，不在 N46 静默修正。
- K=100 的第一 future index=100，即 physical cycle101；index99才是 SOH100。
- 支持回合分别使用 K=50/75 独立截断输入与各自 float query 网格，支持 physical cycle 转 zero-based index 后取值。
- 主评价：`index>=100 & trajectory_mask & (0.8+0.2*target>0.01)`，先逐物理电池平均，再等域平均。该实数阈值不额外加入训练 query mask。
- 分段 101–200/201–500/501–1000/1001+ 对应切片 `[100:200]`、`[200:500]`、`[500:1000]`、`[1000:5000]`。无标签窗口为 NA，并报告支持数。

## 5. 完整 BatteryMFormer 可复用范围

已核验四任务 seed2024 的 `diagnostic/M0`（完整 anchor）及 `native_absolute/N0`（完整 ABS），共八条历史结果。全部 manifest 为 COMPLETE；锁哈希、保存的轻量产物、所有登记源码、数据、角色及 scaler 哈希均通过当前核验。模型保留完整 SOC/Temporal views、ACDecoder、MDPM、recovery 与 alignment。

**可复用为明确标注的信息匹配、原生训练策略强参考；不能作为 N46 的同损失/同优化器消融。**

| 条目 | N44 完整 BMF | N46 核心 |
|---|---|---|
| 最大/最小 epoch、patience | 300/40/30 | 300/40/30 |
| 预测损失 | 完整5000输出、future合法点 masked MSE | 原128 query masked MSE |
| AdamW LR / WD | 1.5e-4 / 0 | 3e-4 / 1e-4 |
| 原生辅助 | recovery×100、alignment×10、life×0 | 固定 prefix辅助×0.1（B0除外） |
| aging condition | 常量零1024维 | 不引入新工况 |
| 输出原点 | M0 SOH100 anchor；N0 ABS | SOH100 anchor |
| 状态保存 | 选中状态当时仅RAM，有状态hash及完整轻量结果 | 本轮保留本地 selected/预算40状态及文件hash |

历史 BMF 权重未保留，不能把轻量产物校验说成已完成 selected-state 重放。N44 的 S0/S1 使用 dense loss，S1 还采用 100→64→64→128 网络且零初始化输出层，**不能复用为 N46 B0 或规定的 100→128→128 SOH-only MLP**。原六 baseline 外层 LODO 与早期40epoch TH1结果也不能混入本轮 source-internal 同预算表。

## 6. 执行锁需要覆盖的依赖

新鲜进程导入 `n35_common` 实测递归加载22个本地 Python 文件，JSON已保存该集合及哈希；N46 最终执行锁须与所有新训练/评价/统计/核验脚本和四个模型文件取并集。必须另加 import 时读取的 N1、N13、N14、N32 配置；N35配置也保守登记。不能只登记 runner/model 两个文件。

旧 `run_t1_target_coordinate_matched` 的 import 会将 `paper_bdtf.core.DATA` 指向主工作区 canonical 数据目录；显式折路径读取不依赖该副作用，但执行锁应记录实际 canonical 路径和 SHA。

## 7. 判断边界

**优势：** 数据、角色与归一化可精确复用；无需复制缓存；原坐标差异被显式记录；存在完整原生 BMF 的300/30强参考。

**风险：** 历史数据域已有开发暴露；三次前缀 forward 有真实成本；旧 BMF 与新模型训练目标不同；存储精度已有限；早期响应跨长时距外推仍是待检验假设。身份复核通过不等于预测机制有效。

置信度：数据/角色/哈希结论为高（当前文件实测）；新模型的性能与机制增益尚无结果，不作成功概率判断。
