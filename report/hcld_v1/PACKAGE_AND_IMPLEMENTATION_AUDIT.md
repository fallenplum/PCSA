# HCLD 完整设计包与实现独立复核

日期：2026-10-18。复核范围为新完整包、现有 HCLD/BMF 实现和工程测试；本子任务不读取真实电池内容，不执行 GPU/source debug/formal fit，不打开任何 inner/outer 评分。本文是工程审计，不是效果结论。后续实际数据合同和训练结果以各自独立 receipt 为准。

## 结论与置信度

**完整 ZIP 已解除“01 数据合同缺失”的原阻塞。** 包含 10 个文件，MANIFEST 覆盖除自身外的 9 个文件。`CODEX_TASK.md` 中的 TEST_MATRIX 指工程要求集合；包内没有单独名为 TEST_MATRIX 的文件，具体要求已经写在 CODEX_TASK/03/04。不能继续用不存在的 `01_DATA_CONTRACT.md`、`05_TEST_MATRIX.md` 文件名阻塞本轮。置信度：高，依据实际目录、manifest 与新测试。

**独立新增 10 项合成/真实模型工程检查通过，未发现本轮架构数学的硬错误。** 这不是原包提供的模型测试，也不代替 C cohort 合法性、source-only 小批可学习性、正式 execution lock 或 56 个新 fit。置信度：高，依据 `FULL_PACKAGE_TESTS.xml`；性能与机制效应置信度：尚无本轮证据。

发现两项需要在数据接入/登记中明确的差异：

1. 01 的 `point_valid[B,100,2,150]` 对应模型内部 `observed[B,100,2,3,150]`。采用 `point_valid.unsqueeze(3).expand_as(viq)` 时，两种 patch coverage **严格相等**。主 C 数据必须固定该映射，并保证同一点三个通道共同有效；现模型支持更宽的通道级 mask 不能被静默称为 01 的点级合同。mask 来源必须由 C 数据生成过程登记，不能从数值零或 future mask 推断。
2. **全局 coverage 方差非零不代表两个 soft-quality 模块都可辨识。** coverage 仅为 0/1 时，region 的 0 已被硬 mask，有效 key 上 `log(coverage)=0`，region β 不影响输出且梯度严格为零；按 phase 平均后的 fusion β 仍可能有效。应分别记录 region 的有效 key 内 logcoverage 变化、fusion 有效 region 之间的 logcoverage 变化。all-one/单 key 的退化同理。不能制造缺失以使主数据中的 quality 看起来有效；有机制退化时按 01/03/04 登记删去相应主张或无质量预热候选。

## 规范到实现与证据的映射

| 合同/失败手册 | 当前代码与已有检查 | 本子任务结论或尚需真实数据的证据 |
|---|---|---|
| 原父提交、旧 N46/SMHT 结论保留 | proposal 固定父提交 `4693f620...`；新目录/分支实现 | 本子任务未修改旧研究文件，未复用旧分数 |
| 完整包身份、单配置 56、seeds42/2024 | 新 manifest 字节检查；proposal 范围测试 | PASS；校验包不等于模型复现 |
| D01/D02：先截 K100，再清洗；后缀不变 | `test_hcld_data.py` 有 poison-tail 和后缀扰动 primitives | 真实 C 构建仍需固定各 source 域最多两条样本重放、全 cohort hash/trace；有限样本不是全流程认证 |
| D03/D06：FP32、容量/DoD、标签点来源、legacy 不覆盖 | 数据 primitive 有单位/缺失/名义容量检查 | 待实际 C contract/cohort 差异；不能把旧 FP16 升精度当恢复 |
| D05：记录序号/原 cycle/time 分开 | 现数据 primitive 保留三种坐标 | 实际 manifest 必须保持同样语义，不自动称物理循环/EOL |
| 点 mask/patch coverage 与 phase 边界 | 新点 mask 等价测试；既有 patch/phase 和 BMF 边界测试 | PASS synthetic；需 C adapter 固定三通道共同 mask |
| D04：masked NaN 先清、空 phase、安全 softmax | `patch.py`/`safe_attention`/temporal 空序列跳过；既有 NaN/mask 测试 | PASS synthetic；四种双分支 HCLD 全 RAW 缺失 bitwise 退回各自 qS |
| B_R/B_BMF 的缺失语义 | B_R 不读取完整 SOH 历史；BMF 保留其 SOH/manual path | B_R 是 RAW+anchor；BMF 全 RAW 缺失仍走自身 S+memory 路径，不能写成额外 B_S bypass |
| 多 key、共享 query、V 路径梯度 | region queries `[2,8,64]`，15 个 phase 内 key，4 头，无 query residual | 既有行和/共享/零值/梯度测试通过；并不证明电化学区域身份对齐 |
| H_FIXED 活跃容量控制 | 固定三角权重 + 残差 MLP/scale | content reader 17,408 参数，对照 17,414，差 6；补偿参与前向且有梯度，不是闲置参数 |
| ΔZ、断缺不跨接、PE 顺序 | `evolution_difference` 在记录 PE 前计算，首点/无效差分为零 | 既有常数 ΔZ、断缺测试通过 |
| 局部时间骨干 | 一个共享的 2 层 pre-LN Transformer，64/4/128 | 与 02 一致；前缀内双向合法，无 future token |
| query/time/anchor 与物理单位 | 固定 FP32 float 节点，h=grid−99；128 点头只加一次 z100 | 既有测试和新增无总长缩放检查通过；标签 gather 继续 NumPy FP64 rint，区别明确 |
| O03：融合小初始化、两分支梯度 | correction 末层 N(0,1e−3)、bias0；无全局零 gamma | 既有梯度检查及真实 H_FULL update 检查通过；RAW 敏感性不等于增量收益 |
| H_FULL 30 epoch 分支预热 | effective_update 根据目标排除 fusion，分支 optimizer 状态不重置 | **新增真实 HCLD epoch30→31 检查通过**：fusion 首次 Adam step1，SOH 分支 step2；不是仅 toy model 检查 |
| D07：quality 是否可辨识 | region/fusion β=softplus，起点1；新部分 patch 和退化测试 | 两 β 在有效部分覆盖下均有梯度；all-one 两 β 为0，整 patch0/1时 region β 为0。真实可辨识性待 C 分布 |
| O01/O07：有限 loss、单次 effective update | 既有 single-step、全 batch vs microbatch、masked SSE、resume 测试 | PASS synthetic；实际同 8 条 source 电池、dropout0、≤300 updates、状态丢弃检查由主任务执行并另计数 |
| BMF 辅助 loss 的累积 | recovery 按整个 effective batch 的有效 query 数归一化，alignment 按非空电池数 | 合同允许原生合法辅助 loss；恢复/对齐 target 只在外部辅助函数使用，不进入推理 |
| source-only scaler、角色与未来隔离 | RoleRegistry 封 inner future/outer；模型签名只有 S/z100/RAW/observed | primitive/签名检查通过；实际 scaler 拟合角色、无 inner 选择、全部 source 选完后的 barrier 仍需数据与 runner receipt |
| E01：真实 batch1/32、micro8→effective32 | 既有 `SYNTHETIC_PROFILE.json`/`profile_hcld.py` | 旧报告是合成 shape 工程 profile；不冒充 source 学习/数据性能。本子任务未新增 GPU 操作 |
| MAC/参数/活跃性 | 参数与梯度分组可测；profiler 只覆盖支持的算子 | `exact_total_MAC_measured=false` 是诚实边界。FLOP/2 是支持算子乘加当量下界，不能写成全网络精确 MAC；requires_grad 数也不等于数据上每个参数可辨识 |
| G03/G05/G06：完整 cohort、时段支持、配对统计 | 尚无本轮正式预测 | 正式 finalizer 必须核对共同 cohort、失败不静默删、逐电池×seed、四 horizon 支持；本审计不提前宣称已完成 |
| P2/P3/第三 seed/outer | proposal 自动授权均为 false | 保持范围；本子任务未运行任何扩展 |

## BMF 来源与信息预算

本轮在线访问了[固定 commit 的官方模型](https://raw.githubusercontent.com/Ruifeng-Tan/BatteryMFormer/febe174032ad4861fa057b9af23f5bcee8a8fb77/models/BatteryMFormer.py)，确认其含固定 patch 的跨记录 MLP、temporal view、条件 decoder、稀疏 memory 与未来轨迹辅助头。这里保留这些模块，并把信息适配与原论文实验分开描述。未来轨迹仅参与 source 训练辅助损失；无合法 EOL 标签，因此 life head 冻结。常量零 condition 的 bias 可训练，weight 冻结；第四曲线通道是固定 phase 内位置而非实测 SOC。未加入材料、温度或 text aging 信息。

代码身份用 `BMF_SOURCE_IDENTITY.json` 的固定完整 commit、各文件 SHA256 和本地 wrapper hash；`05` 中的 blob 是文件身份，不是 commit。现 vendor 与官方文件字节不同，历史 `report/n44_bmf_core/CODE_EQUIVALENCE.json` 记录了仅忽略指定非作用分支后的 AST 等价，不能写成本轮重新执行了历史 AST 检验。现 BMF 测试验证完整观测情况下 wrapper 与 vendored native 预测 bitwise 相等；缺失支持和锚点属于明确的任务适配。

另外核对了 [Data Remixing 正式论文页](https://proceedings.mlr.press/v267/ma25c.html)与 [MCR 正式论文页](https://papers.nips.cc/paper_files/paper/2025/hash/f5784de266e45bd09333721b0a602b61-Abstract-Conference.html)的身份与研究主题。本轮 30 epoch warm、回归 aux=.1 并非这两文献已验证的电池最优配置；实现也不是其分类算法完整复现。未为本子任务下载模型或额外骨干依赖。

## 本轮新增测试实绩与失败保留

执行：`D:/Anaconda/envs/tslib/python.exe -m pytest tests/test_hcld_full_package.py -q --junitxml=report/hcld_v1/FULL_PACKAGE_TESTS.xml`。

结果：**10 passed，13.69 s，CPU synthetic only**。测试覆盖完整包身份/授权范围、01 点 mask 等价、真实 HCLD 预热到 joint 的 optimizer 状态、两级 quality 有效性与退化、HCLD/BMF 无额外 metadata/future 参数、固定时距坐标。

首次新增检查为 8 passed / 1 failed，保存在 `FULL_PACKAGE_TESTS_INITIAL.xml`。该失败来自测试错误地预期“只删除整块 patch”可以激活 region soft-quality；事实是有效 key 上 coverage 全为1，因此 β 梯度为0。随后把有效性 fixture 改为**真实部分 patch 覆盖**，并单独增加整 patch0/1退化测试。没有因该失败修改模型，也没有丢弃真实训练结果。

## 优势与局限

优势：完整新包提供了有限、可执行的 C 数据合同；现模型的 phase/mask/ΔZ/多 key/预热路径能够通过工程实证检查；较简单 H_FIXED/B_CAT/B_ENS 与完整 BMF 的预算和信息差异可明确登记。RAW 探针是否胜出不作为开训门槛。

局限与风险：本子任务的所有输入均为合成数组；数据预处理来源、真实 coverage 可辨识性、同 8 条 source 电池可学习性及 P1 共同 cohort 评分仍由实际执行证据决定。内容区域不等于物理 SOC 对齐，quality 不等于校准不确定度，联合梯度不等于 RAW 有条件增量，历史四 inner 域也不能恢复盲测身份。正式登记应在代码和实际 C 合同均固定后进行。
