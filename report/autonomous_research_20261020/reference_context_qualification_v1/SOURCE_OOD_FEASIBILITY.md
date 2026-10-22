# 静态参考 R 的 source 内域留出可执行性

日期：2026-10-23。范围：只读既有报告、源码、角色/来源元数据及一份已登记 source-train 前缀缓存的 NPY 表头；不建立新缓存、不训练、不运行模型、不读取 inner/outer 数组。本报告不修改 C RAW 32 次训练已完成后的 STOP。

**结论：工程上具备条件，但尚无本问题的匹配域外结果。** C-v1 保留了任务标准化之前的 phase RAW、逐点支持与容量历史，可仅在原 source-train 内重新拟合域留出补集的统计。现有任务 train/val NPZ 和派生 scaler 均已使用整个原 source-train，不能直接称为新域留出的 fold-local 输入。该工程判断置信度高；静态 R 在给定 H/M 后能否迁移到未参与该次拟合的 source 域，目前未验证。

本文使用逻辑别名：`HCLD_WORKTREE` 指既有 HCLD 工作树，`HCLD_C_V1` 指其 `dataset/hcld_causal_v1`。以下仅列相对路径、域名、聚合计数和不透明 SHA，不公开电池 ID 或私人定位信息。

## 现有证据的边界

| 既有记录 | 已经支持的比较 | 不能替代的本问题 |
|---|---|---|
| HCLD 原轮 56 次 source 训练及已暴露 inner 评分 | 确实包含 B_S、B_R、B_CAT、B_BMF 等；同任务 inner 域从该任务 source 训练中留出，不能声称历史上从未比较 RAW 的跨域表现 | B_R 不含完整 H；B_CAT/B_BMF 与 B_S 的结构、参数及优化合同不同。该轮不是固定 H/M 后仅增添静态 R 的匹配比较，亦非新强 H/Ridge、相同 MAE 选模和预算的比较 |
| C 强 SOH-only 基线及 44 份已暴露 inner 预测 | 提供强 H/直接函数的跨域风险描述 | 部署输入仅 S100/z100，没有 RAW 条件增量臂 |
| 当前 C RAW H/HM/HMR/HMRD、32 次 source 训练 | 同任务 source-validation 上的信息分解；已完成且 STOP 保留 | 每任务 val 的 6 个域均在其 train 的 8 个域中出现，不是域外测试 |
| 旧 L 的 N36 差分/参考结果 | 旧加工合同内的回顾性机制线索 | 标签、RAW 坐标和上游风险不同，不能移作 C-v1 的匹配域外证据 |

直接依据：`HCLD_WORKTREE/report/hcld_v1/RESEARCH_REPORT.md:7–11,91–110` 记载 56 次训练、完整 H/RAW 信息区别、参数与局限；B_S 为 29,440 参数，B_CAT 为 203,776，B_BMF 为 2,712,434 总参数。原轮 300 epoch 上限与选模规则不同；其报告自身保留历史开发暴露。`report/autonomous_research_20261020/BASELINE_INNER_PROTOCOL.md:35,70` 及 `BASELINE_INNER_SCIENTIFIC_REVIEW.md:101` 明确 SOH-only 和条件增量边界；`c_raw_information_v1/PROTOCOL.md:7–17,35–47` 明确本轮 source 范围及归一化。**本次指定档案中未发现完全对应“静态 R | H/M、匹配函数/预算、原 source 内整域留出”的既有结果；这是范围内的证据缺口，不是对全部历史档案的穷尽证明。**

## 原 source 角色与可用数量

以下来自四份已锁定 `manifest.json` 的 `files.train/val.domains`，未打开这些 NPZ。

| 原任务标识 | train / val 电池数 | train / val 域数 | val 域均属于 train | 登记 train 前缀 / 独立目标缓存存在数 |
|---|---:|---:|---|---:|
| outer_HUST__inner_ISU_ILCC | 352 / 38 | 8 / 6 | 是 | 352 / 352 |
| outer_ISU_ILCC__inner_MATR | 299 / 32 | 8 / 6 | 是 | 299 / 299 |
| outer_RWTH__inner_Stanford_2 | 386 / 41 | 8 / 6 | 是 | 386 / 386 |
| outer_MATR__inner_Tongji | 365 / 39 | 8 / 6 | 是 | 365 / 365 |

这些数量是各任务的登记出现次数，任务间电池/域重叠，不能相加称独立样本。每任务均含 CALCE 5 条及 UL_PUR 2 条的小域；其域留出估计支持很弱，不能根据结果删除或换域。整域留出后的最小训练补集分别仍有 259、208、258、237 条，但这仅说明文件与身份层面非空，不证明每个新指标/预测距离都有足够标签支持。

`HCLD_WORKTREE/scripts/prepare_hcld.py:234–253` 显示：原 scaler 用整个任务 train 拟合；manifest 同时登记 train/val 域名、cohort 与文件 SHA。因此域角色可在不读标签的情况下预先固定。域名是数据收集来源，不等于已认证的化学体系或操作策略，域留出成功也不能直接表述成跨化学体系或物理因果不变性。

## 可复用的标准化前缓存与身份链

`HCLD_WORKTREE/scripts/prepare_hcld.py:84–119` 先执行 `prefix_features(raw)`，把结果保存到 `HCLD_C_V1/private_cells/<opaque-key>/prefix.npz`；直到 `stack_role:135–139` 才调用任务 scaler。未来目标单独存为 `source_target.npz`，其生成和读取以任务/source 角色登记，不能把共享缓存存在当作任意角色访问许可。

`HCLD_WORKTREE/scripts/hcld_data.py:365–383` 的标准化前 schema 与一份按元数据选定的 source-train 缓存 NPY 表头一致：

| 字段 | 每电池形状 / dtype | 用途 |
|---|---|---|
| RAW | 100×2×3×150 / float32 | charge/discharge 分开，V/A/Ah；尚未应用任务统计 |
| point_valid | 100×2×150 / bool | 明确逐点支持，不从零值推断缺失 |
| coverage | 100×2×15 / float32 | 固定存储区间覆盖率 |
| left、right、weight、grid_time | 各 100×2×150；int32/int32/float32/float64 | 已有逐点重采样来源索引、权重和 record-local 时间网格 |
| soh_real、soh_encoded、soh_capacity_index | 各 100；float32/float32/int32 | 容量代理、既有编码和容量取值来源位置 |

本次该例仅返回 10 个 NPY 表头、共 1,280 字节；未将数组数据转换为数值，未打开目标成员。ZIP 解压实现可能在内部预读，1,280 是实际交给表头解析器的字节数，不声称整个解压器只处理这些字节。该例缓存不透明 SHA 与登记值一致：`3d14453206b7dbef9c03a5d9925f693eab129d3eeddb942b88538701e6529b70`。其余缓存此次仅核角色引用及文件存在，**未逐个重算内容 SHA 或验证数组内容**。

来源总表 `HCLD_C_V1/PROVENANCE_MANIFEST.json` 的 SHA 为 `8a8fee8c493c135d3bf195cf9140e8bd5f6ae9bc5c41cd07b4b882434c4b2e1b`，与 `configs/AUTONOMOUS_CAPACITY_BASELINES_LOCK.json` 的 `source_contract_binding_sha256.point_provenance` 一致。其 entries 提供 prefix/receipt/source_target 的相对指针、各 SHA、原文件 SHA、prefix digest 和 `source_target_roles`。`prepare_hcld.py:199–217` 给出该绑定的实际生成逻辑。私有原 ID、路径和 per-cell 对应关系不在本文公开。

### 最小读取/变换接口

未标准化容量历史不是缺失项：`prefix.npz['soh_real']` 就是 C100；`soh_encoded` 是 `(soh_real−float32(.8))/float32(.2)` 的 float32 编码。`fit_source_scaler(rows, train_ids)` 接受每电池标准化前字典与精确 ID 列表；`apply_source_scaler(row, scaler)` 返回 `S=(soh_real−soh_mean)/soh_std`、`z100=soh_encoded[-1]` 和 masked 标准化 RAW。anchor 不进入 source z-score，目标既有编码也不改。

最小新封装可提供 `load_source_prefix(task, uid, expected_provenance_sha)`：先核总表 SHA，以 `entries[*].battery_id` 构造唯一索引，核 `source_target_roles` 含精确 `{task, role: train}`；再核 prefix/receipt 的不透明 SHA，仅读允许的 prefix 字段。`prepare_hcld.private_key:38` 为完整 `sha256(uid.encode()).hexdigest()`，缓存固定构造在 `DATA/private_cells/<该哈希>/prefix.npz`；`seal_private_provenance` 以 `relative_to(HCLD_ROOT)` 写入来源路径。新封装仍应 resolve 后要求路径留在 `HCLD_C_V1/private_cells` 内，并与这个精确期望路径相等，拒绝重复 ID、绝对/越界路径、角色或 SHA 冲突，不能把路径来自旧 JSON 等同于新读取入口已做好安全守卫。

统计计算的调用次序可直接落为 `fold_scaler=fit_source_scaler(nonheld_prefix_rows, nonheld_ids)`，然后对非留出及留出前缀分别执行 `apply_source_scaler(row, fold_scaler)`；非留出标签另通过 `source_target_trace_path` 的哈希与用途守卫读取，留出标签只进入评分。以上是可复用函数与封装合同，**本次没有实现或调用真实数组加载/统计计算**。

## fold-local 所需的最小兼容资格

1. **先固定角色，不碰新 outer/inner。** 仅从某原任务的 `source_target_roles={task,train}` 名单按已有域元数据指定域留出，并冻结 ID/域与缓存 SHA。留出域不可通过另一任务的训练、预训练权重、scaler 或选模分支进入该任务。新拆分不会抹去这些 source 电池及相关域的历史开发暴露。
2. **从标准化前前缀重建统计。** `hcld_data.fit_source_scaler:415–435` 已支持只给补集 prefix rows 和 train IDs；H 的容量均值/std、RAW 的 phase/channel masked 均值/std 均须只用非留出域。`apply_source_scaler:438–449` 再应用到补集与留出域。不得直接复用原 train NPZ 的 S/RAW，或逆变换旧标准化值后宣称恢复原精度。若使用源验证选模，选模数据也必须排除被留出的域。
3. **R/M 及派生统计不跨域拟合。** 继续先 fold-local 标准化，再用同电池最早五固定槽逐点参考；M 保持共同支持摘要。`c_raw_information_common.derived_scaler:63–84` 的均值/std、常数列 keep 判定也须只用非留出域，不能沿用原全 source-train 的 `derived_scaler.npz`。所有信息臂须共享同一 cohort、标签/mask、anchor 和 scoring 支持；HMR−HM 才是该固定表示/函数类中的静态参考增量。
4. **有限读取与不变性验收应另行冻结。** 真正创建 fold 产品前，逐个核所选源 prefix/receipt/目标缓存与来源总表 SHA；仅对 source 角色打开数值，并检查 schema、point mask/coverage、共同前缀及所选目标坐标的一致性。先验证 held-domain 前缀或标签变更不能改变拟合统计、列选择和非 held 特征，目标读取与输入构造分离。本报告没有执行这些新的数值验收、建产品或设训练矩阵。

该路径的优势是直接复用同 C、同电池的未标准化前缀与明确逐点支持，无需重读原 pickle 或嫁接旧 L。风险是 R 仍可能主要表达曲线绝对尺度、域/采样协议指纹；M 只是摘要，不能声称控制了所有缺失模式。此前整 pickle 字节反序列化事实与提供产品上游限制保留，不能把 downstream 前缀不变性升级为原始仪器血缘认证。

## 标签语义与当前停止边界

C 是各提供记录的有限非负放电容量最大值除以静态 nominal Ah×DoD 的 **operational capacity proxy**；它不等于统一低率 RPT SOH、不可逆健康、寿命或认证 EOL。新 source 内域留出也不改变该定义。record-local 重采样位置不是跨电池相同 SOC 或相同物理状态，不能据此直接把 R 解释为某个电化学机制。

可支持的下一步仅是独立冻结 source 内域留出产品的有限兼容资格；没有新模型效果、OOD 收益、创新或泛化结论。C RAW 32 次完整执行与 STOP、observer/HCLD 的旧停止决定、最终 outer 封存均保持。新增 inner/outer 数组及目标读取 0、原始 pickle 读取 0、数组值解码 0、模型/训练/缓存构建 0、Git 写操作 0。已阅读旧报告中公开的历史 inner 聚合，不把这一点说成从未接触 inner 信息。

## 本次固定文件身份

以下均为当前本地原字节 SHA256，不代替远端发布核验或新逐缓存数值验收。

| 文件（逻辑别名） | SHA256 |
|---|---|
| HCLD_SOURCE_DATA：scripts/hcld_data.py | da7a31d2bc9e0611e588023cc1215c3f05e8122c4754820533ae6f97d4ce4817 |
| HCLD_SOURCE_PREPARATION：scripts/prepare_hcld.py | 3431b031bde2b8af45ef8c8a4c9a7c4be0d6eb42051f0edcd141d2f6dae13253 |
| 当前 c_raw_information_common.py | 2bb7fd4895830dfa194393299a8fedc366ec845a089b1dacd498d1c8d91d73f8 |
| HCLD 原 RESEARCH_REPORT.md | 14da20e9c9d91987d319658800fec7663a9f6a363045af8b3165659a5f99e412 |
| HUST 任务 manifest.json | bea1b42b04fcf8a22074a478455869dc81584f21263ebcf9f636f954e50481bf |
| ISU_ILCC 任务 manifest.json | bcc680cb00c47c4c7d29beaf8f7c487aff191508352cc14ac6b4e448fca0b6cf |
| RWTH 任务 manifest.json | d8f72b33fdec7a5f51ef3a453d15582913f67da8aed7f17a6e6bf989a652fe41 |
| MATR 任务 manifest.json | 090e19aa86b067decc1cb1a212e1daab0dde428f61a0407053d6c36e31a8a0a6 |
