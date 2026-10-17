# A：数据、可观测信息与标签来源审计

批次：`research_review_20261017`；实际审计日期：2026-10-18（Asia/Shanghai）。代码基线：`6e78844d3cf22fcde40e55189c13c29fe533e533`。本次仅阅读源码与已有 manifest；对四份折缓存做不解码的文件 SHA256 核验。**没有打开 NPZ 数组、真实 RAW/processed SOH 的 PKL 值，没有读取或评价 outer 标签，没有训练或建立新 split。**

## 1. 核心判断

**N46/SMHT 的 forward 信息边界与 source-only 统计边界有明确代码证据；现有 SOH 前缀在真实部署时是否仅依赖前100圈，尚未获得端到端证明。状态为 `CAUSALITY_NOT_ESTABLISHED`。**

原因不是已发现所有电池都发生了实证泄漏，而是上游现存 SOH 处理器确实包含后向恢复检测、双侧插值和少量尾部外推，历史交付缺少将每个缓存前缀绑定到原始 PKL、processed PKL、当时运行脚本版本以及逐点来源的完整合同。末端文件哈希一致只能证明用了同一缓存，不能补足上游因果性。

可直接确认：

- 四份 N46/SMHT 折文件的当前 SHA256 与 `N46_E02_EXECUTION_LOCK.json` 登记值逐项相同（4/4）；本次仅流式哈希，没有解压数组。
- 现存 SOH 生成器使用**额定容量 × SOC 深度**归一化；不是首圈容量归一化。RWTH 还有 `1.85 Ah` 特例。
- 当前模型所谓 `true SOH anchor` 指同一电池缓存中的第100个 SOH 值；不是未来轨迹真值、官方寿命标量或标准化后的 SOH 特征。
- `eol_index`、SOH 阈值首次越界、processed 序列终点、实际观测终点、官方 `Life labels` 是不同对象；不能互换。
- `trajectory_mask=1` 只表示当前监督合同接受该位置；没有逐点“实测／修复／插值／外推”类型字段，不能据此证明标签全为实测。

置信度：对当前源码、摘要 manifest 绑定和4份文件身份为高；对历史实际受影响电池数量、未来依赖幅度与合成尾部比例为**未知，未测量**。

## 2. 从当前缓存向上追溯

| 层级 | 已查到的文件或记录 | 已建立的关系 | 未建立的关系 |
|---|---|---|---|
| N46/SMHT 的四任务折文件 | `_n40_prefix_adaptive_refinement_worktree/cache/fold_corpora/{HUST,ISU_ILCC,RWTH,MATR}.npz`；N46/SMHT 执行锁 | 本次4/4不解码文件哈希一致；固定角色和统计量由执行锁登记 | 本次未重新读取数组、重建上游或重新核对真实 SOH 值 |
| paper canonical | 主工作区 `battery-tsfm-bdtf-paper/data/paper_canonical_data_v1/MANIFEST.json`，记录 corpus SHA `431eedc5b6a93f1d43a3fe7671a2873a3469faa12cfcefa5cd34d282939c997d` | canonical 构建器直接复制 SOH/目标/掩码，加坐标通道并改写派生 EOL；折物化器只添加 split | canonical manifest 没有每个 SOH 点的原始测量来源 |
| portable canonical | `CANONICAL_CORPUS_MANIFEST.json` 记录 Li-ion fold0 SHA `4b41af27465bb562c931a4709a689796b93902c683c1e3952ed56ff4319b49b0` | 由既有 family-exclusive folds 复制数据；记录单电池及输出折哈希 | 复制既有处理数据不会恢复原始预处理因果性 |
| family-exclusive folds | `experiments/hdhformer_v3_family_exclusive/folds/manifest.json` | 源是 foundation seed2024 unique corpus，SHA `7836f9be3af05aed53c044501a8410f0dfc0f3a43ef589eb961e38d3eaac8448` | 该层不是 SOH 重新生成步骤 |
| seed2024 repartition | `foundation_confirmation_seed2024_v1/seed2024_unique_batteries.manifest.json` | 记录仅重新划分 split；源 seed2021 unique SHA `6b5fe39b29c85fd07d72fd650b473e8bce72476212c09458efe00f1d3eefabd8` | 重划 split 不修复既有处理依赖，不消除开发暴露 |
| seed2021 unique corpus | `moirai_battery_pretrain_v1/seed2021_unique_batteries.manifest.json` | 记录3个历史临时样本缓存 PKL 的 SHA、路径及最大已观测前缀选择规则 | 本次没有反序列化历史缓存，也没有将其逐样本回放到原始 PKL |
| 历史 loader 执行 | `formal_official_baselines_local/CPMLP/seed2021/run_manifest.json` | 命令指向 `local_official_preprocess_v1/processed_SOH` 与相同 cache root、seed tag；其 `processed_soh_manifest_sha256` 等于当前摘要 manifest SHA `d131abf379c4a0b548857bdf9a76505a19d635c52cc62e8d149e712d8098d14e` | 当时 `git_dirty_at_start=True`；没有生成脚本或逐个 raw/processed PKL 的内容哈希 |
| SOH 生成记录 | `local_official_preprocess_v1/manifest.json`，2026-07-25完成 | 记录 generate、各域处理、Tongji rename 命令全部成功；原始路径为 `D:/develop/patchtst/BatteryLife/dataset` | 摘要计数与命令不等于逐点血缘；也不是官方 v11 快照的精确复现 |

代码证据：`scripts/build_paper_canonical_corpus.py:65`、`src/paper_bdtf/core.py:66`、`scripts/smht_common.py:125`。完整绝对路径、精确行号、源码片段与43份文件的 SHA 在 `A_SOURCE_EVIDENCE.json`；以 JSON 的绝对路径和哈希为身份依据。

注意：本节对旧 corpus 的 SHA 为**历史 manifest 中的登记值**；只有最末端四份折文件做了本次实际文件哈希。未将登记身份冒充逐级数组内容回放。

## 3. SOH 如何生成，何时使用未来信息

### 3.1 当前存在的原始定义

`third_party/BatteryMFormer/process_scripts/generate_soh.py:68–98`：

\[
s_t=\frac{\max Q^{\mathrm{discharge}}_t}{C_{\mathrm{nominal}}(SOC_{\max}-SOC_{\min})}.
\]

其中 RWTH 的 `C_nominal` 被覆盖为 `1.85 Ah`。这是额定容量定义；不是 `Q_t/Q_1`、前5圈中位数归一化或全生命周期最大容量归一化。另一些历史特征脚本存在前5圈中位容量定义，属于其他数据协议，不能混成当前 canonical 定义。

初始异常下降修复器 `generate_soh.py:15–32,104–110` 只用相邻当前／过去值；但**整个处理管线并非因此成为前缀因果**。

### 3.2 当前现存的清洗、筛选、外推路径

| 域／步骤 | 代码证据 | 时间信息依赖与风险 |
|---|---|---|
| 通用：CALCE、HUST、MATR、Stanford_2、UL_PUR 等 | `preprocess.py:21–32,78–107,149–176,201–233` | 零值用前后各至多5个锚点 PCHIP；异常区间向后寻找恢复点，随后线性连接区间前后锚点。若区间跨过 cutoff，修复后的前缀可依赖 cutoff 后的值。实际阈值常量是10%，不能引用过时注释中的5%。 |
| ISU_ILCC | `preprocess_ISU_ILCC.py:124–189` | 从 RPT 以后最多200圈寻找恢复点，取恢复后的5个点作后锚点；PCHIP 再填充 RPT 区域。不是仅用 RPT 以前的因果滤波。 |
| RWTH | `preprocess_RWTH.py:231–270,320–329` | 异常区间采用双侧锚点 PCHIP，检测也可向后寻找稳定／恢复。 |
| Tongji | `preprocess_Tongji.py:63–94` | 对大于1%的上跳向后找恢复，再用区间后的 SOH 作为线性插值后端。 |
| MICH／SNL | `preprocess_MICH.py:214–251,306–312`；`preprocess_SNL.py:171–207,294–326` | 双侧插值；SNL 还可截去尾部 RPT 上跳，因此长度也不必等于原始观测长度。 |
| HNEI | `preprocess_HNEI.py:203–245` | 同样存在双侧 PCHIP，但 HNEI 不在当前576个 Li-ion canonical 电池的10域集合中，不将该实现直接归入本轮结果。 |
| 全局样本筛选 | `generate_soh.py:56–59,113–115` | 非 CALB 样本末 SOH 大于0.825则排除。该纳入条件依赖生命周期末尾，不是部署时已知条件。 |
| 阈值截断 | `generate_soh.py:117–126` | 末值不高于0.8时，找首次不高于阈值的 `cycle_number`，再当作列表切片上界。若原始循环号不是从1连续排列，编号与长度可能不一致。 |
| 尚未到阈值的尾部 | `generate_soh.py:130–184` | 用末20圈拟合下降线，满足斜率要求时最多外推50圈；不保证50圈内达到阈值。生成列表没有为外推点单列点类型。 |

这些是**当前源码能够执行的规则**，不是对锁定缓存全部电池的实际触发率统计。精确历史运行版本和逐点触发记录仍未绑定，因此不能宣布“全部输入泄漏”或“已有标签均为外推”。

### 3.3 独立合成反例：后续点可以改变第100个处理值

仅调用当前 Tongji 异常修复函数，不读取真实数据：构造120个 SOH 值，初始全为0.99，在 index95至104设为1.01。A/B 的前100个原始值完全相同；只将 B 的 index105 从0.99改为0.985。

函数输出中 index95至99发生变化；第100个处理值（index99）由 `0.9900000000` 变成 `0.9877272727`，前缀最大绝对差为 `0.0022727273`。这直接证明当前函数存在可达的后续值依赖，且锚点本身可能受影响。

**该反例只证明函数性质；没有证明历史缓存中出现了这种模式，也没有估计真实泄漏比例。** 输入、输出、源码哈希及复现表达式保存在 JSON 的 `synthetic_counterexample`。

## 4. 从 processed SOH 到输入、标签与推理接口

`data_loader_soh_optimized.py:819–887` 先读 `processed_SOH/<domain>/<file>['SOH']`，再进行

\[
z_t=(s_t-0.8)/0.2
\]

（CALB 是0.9阈值，但 CALB 不在当前 Li-ion canonical 的10域中）。其后同一序列的前100个值作为 `soh_input`，完整序列作为 `soh_trajectory`。**前缀输入与未来标签来自同一离线处理序列；它们并非独立生成。**

当前 N46/SMHT 的边界：

- `physical` 的 SOH 槽使用 source-train z-score；V4 的 CE/EE 两槽清零。SMHT 只接收 `[B,100]` 的 SOH，不接收 RAW、CE/EE、EOL或域 ID。
- anchor 使用未做 source z-score 的 `encoded_prefix[:,99]`，只加一次。将标准化 physical 槽直接当 anchor 会改变数值坐标。
- future target、future mask、EOL 不进入 forward。SMHT 明确不加载 `eol_index` 列；source-train/val 与 inner 的 future读取由角色接口控制。
- SMHT 的支持先验只从登记 source-train mask 估计并在训练期冻结；这不构成推理期未来 mask 输入，但其统计量仍继承上游标签支持的来源与删失方式。
- 当前四任务角色固定为352/38/142、299/32/103、386/41/101、365/39/69（train/val/inner）。不同任务可以包含同一物理电池；不能把全部任务行当独立电池样本。

精确代码：`smht_common.py:125–190`、`n46_prefix_response/model.py:267–304`、`smht/model.py:63–101`。本次不重复执行数据加载或统计拟合。

### 4.1 RAW 维度、phase 与“物理对齐”的边界

当前 canonical 曲线为 **`[B,100,4,300]`**；前三通道分别是 V、额定容量归一化的 C-rate、Ah 容量。第四通道是 canonical 构建时补入的 `[0,1]` 合成采样坐标，**不是实测 SOC**。上游 portable 构建器先只保留原前三通道（`build_pcsa_clean_canonical_corpus.py:59–73`），paper 构建器再加合成第四通道（`build_paper_canonical_corpus.py:23–32`）。

现存 loader 将每个 phase 重采样成150点，再按 **charge `[0:150]`、discharge `[150:300]`** 拼接（`data_loader_soh_optimized.py:561–562,624–638`）。RWTH 等原始实验可放电在前，但输出仍以充电段在前；不要把拼接点称为相邻物理时刻。缺少合法正负电流段时可输出整圈零值（`475–491`），phase定义与可用性也应保留检查。

这里不是同电压网格。SOC构造使用本圈容量范围与静态协议区间（`547–556`）；SOC分支又在每条曲线自身 `soc_min/max` 之间采样（`699–703`）；capacity分支用本圈最大容量归一化后采样（`739–763`）。这些索引可能有可解释的循环内顺序，**不保证跨电池同一 index 对应相同物理 SOC、相同电压或相同运行工况**。

既有 N20R 只读溯源另提供具体反证：`results/n20r_resampling_provenance/AUDIT.json` 的6个 source-train样本，用 CAPACITY 分支在 float16精度后全部 `exact_fraction=1.0`，SOC分支未全部通过；两分支历史 cache key 完全相同。当前 loader SHA 与该审计登记值一致（`51c59ba1f9d7324950c0030b2456b2d637d65590e9794d109bc12d1d67c1bf8a`），其 HUST corpus SHA 也与当前锁定折相同。**这是6个选定样本的既有证据，不是全库唯一生成路径证明；本轮未重跑重构。**

因此候选层可明确称“按phase分组的曲线／容量坐标特征”，不能仅凭相同 tensor index 或第四通道宣称物理 SOC对齐、同电压对齐或已识别电化学机理。

## 5. 预测坐标和版本差异

| 项目 | 当前语义 | 比较限制 |
|---|---|---|
| K=100 | 缓存数组 index0至99是已给前缀；index100是第101个序列位置 | 将其称“physical cycle101”还要求原始 `cycle_numbers=1,2,…`；缓存没保留该字段，本次未逐电池证明 |
| 原 Query 训练目标 | `np.rint(np.linspace(100,4999,128)).astype(int64)`，numpy float64、nearest-even | 不是 float32 推理网格直接取样 |
| 推理节点 | `torch.linspace(100.,4999.,128)`，FP32，不取整 | 与训练整数位置最多相差约0.4961 index；保留历史身份，不静默改坐标 |
| Dense 评价 | 对整数 index100至4999线性插值；共4900位置，再用有效标签筛选 | 不是所有电池都有4900个有效未来标签，也不是按真寿命归一化 |
| N1/N3 历史 absolute decoder | 直接输出 encoded SOH，无硬 SOH100 skip | 与 anchored 版本不能跨协议归因给 backbone |
| T1 `A1_true_anchor` | `raw queries + 同一电池 soh_input[:,99]`；A2是诊断性 donor置换 | `true` 只表示同一电池给定值；若上游离线修复非因果，anchor仍继承风险 |
| N46/SMHT 当前 anchor | 接口检验第100位存在，输出加一次 encoded SOH100 | 保证模型接口使用给定前缀；不独立证明上游生成仅用前缀 |
| N5/N6 寿命相关坐标 | 历史版本研究过寿命归一化、形状与直接／残差分解 | 真 EOL参与监督坐标与预测／可观测寿命参与推理应另列，不能称当前固定全局坐标 |

坐标代码：`n1_history_query/model.py:1–41,169–176`、`smht/model.py:21–34`、`smht/losses.py:44–58`、`run_t1_target_coordinate_matched.py:136–160`。此处不使用历史性能数值作跨协议排序。

## 6. EOL、掩码、删失的四种不同含义

1. **容量阈值寿命**：指定 SOH 定义下首次到0.8等阈值的循环号；容量定义、异常修复和首次／持续越界规则都会改变它。
2. **processed 序列长度**：旧 loader 用 `len(soh_trajectory)` 当 `eol_cycle`。序列可能已清洗、提前截断或补点；外推50圈仍未到阈值时，长度也会被叫 EOL。
3. **canonical 派生终点**：`build_paper_canonical_corpus.py:71,94–95` 和 `corpus_dataset.py:68–84` 用最后一个有效 mask 位置+1重算，不再信任可能已标准化的旧 `eol_index`。这恢复位置终点，**不恢复真实失效定义或观测来源**。
4. **BatteryLife 官方 `Life labels` 标量**：独立索引器按文件名精确匹配；Tongji 另记录 `-# -> --` 归一化。该标量不是本轮 SMHT 的输入或轨迹终点计算来源。此轮没有查阅各原始数据论文和逐域官方标注规范，因此不声称它等于任何一个前述定义。

旧 loader 令从 cutoff 到 processed 长度的位置 mask=1；如果上游添加了合成段且未携带类型，loader 不会自行恢复实测／合成区别。修复过的测量点和外推的未来点也不应被混成同一种标签质量。当前可确认的是**合同没有这个区分字段**；真实各类点数为未知。

样本要求前100圈足够且有未来标签，加上可能的末 SOH筛选，会形成未来条件化的队列选择；删失与寿命相关，不能把当前分数直接外推到所有尚未失效、短观测或不同工况的在役电池。

## 7. 对下一阶段的最低数据合同

本次没有修改数据或启动实验。候选方案立项前应将以下合同具体化并逐项核验：

- 从登记 source-only 原始前缀重新生成 K=100输入，记录 raw内容、生成代码、参数与输出哈希；改动或删除第100圈后的任何值，输入必须完全不变。该检查尚未执行。
- 把实际循环号与数组位置分别保留；显式检查是否从1连续、RPT/缺圈/重编号如何处理。未经确认不能把任意位置号称为物理循环号。
- 将 `measured / cleaned_using_prefix / interpolated_using_future / extrapolated / censored / missing` 逐点分开，训练监督和评价支持分别登记，不能只用一个长度 mask代替。
- 同时保留额定容量、SOC深度、原始容量定义及前缀估计版本；任何改用首圈归一化都属于新数据协议，不覆盖旧结果。
- 共享预测器可以使用合法 source未来监督；部署模型只能使用自身前缀与登记的 source参考信息。RAW的条件增量必须与同一 SOH定义、相同输入预算、相同训练选择协议比较。
- 保留既有缓存和全部负结果。若修复输入或标签合同，形成新版本并明确标注；新 split 不会抹掉历史开发暴露，也不能把准备工作写成实验完成。

**优势：** 当前角色、数值坐标和末端缓存身份明确，可继续对既有协议进行可核对的解释；本次识别出直接影响“可观测前缀”主张的具体缺口。

**劣势／风险：** 完整原始到缓存的内容血缘未封闭；不能从源码推算真实影响比例；回溯因果前缀可能改变 SOH趋势、锚点和标签支持，旧分数与新协议不能直接合并。

## 8. 交付及核验范围

- `A_INFORMATION_LABEL_MATRIX.csv`：16项可观测信息、标签、坐标与筛选条件，逐项列出推理可见性、训练角色、证据和未知边界。
- `A_SOURCE_EVIDENCE.json`：43份源码／元数据文件的当前哈希和指定行片段、4份不解码折文件哈希核验、历史预处理摘要绑定、合成未来依赖反例、RAW phase／对齐边界与未封闭链路。
- 本文：区分已证明的模型信息边界、代码可达的未来依赖、尚未回放的历史实际发生率。没有新训练结果或泛化性能声明。
