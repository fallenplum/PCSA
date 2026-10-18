<!-- Anonymous publication projection; original SHA256: 8128845f383055f69dfe12c4b58caaf1c145636a27adf49a8f080af7893524f3; original retained locally, not modified. -->
# HCLD v1：工程实现完成，C 数据与 P1 未执行

日期：2026-10-18。分支：`codex/hcld-observation-dynamics-v1`；父提交：`4693f62003df1e5febeaa036e16e584580de3ae0`。

**本轮状态为 PARTIAL / BLOCKED_MISSING_C_DATA_CONTRACT。80 项本轮实现的工程测试通过，七组完成 GPU 合成形状 profile；C 数据物化、真实 source 八电池可学习性训练、正式 P1、inner/outer 评分均为 0。没有新的模型收益或机制必要性结论。**

## 授权范围与文档来源

用户要求依据四份 HCLD 文档继续实验。本轮保留四份原文件的逐字节快照和 SHA，见 `PACKAGE_RECEIPT.PUBLIC.json`。按其范围先实现 Transformer 载体、合法完整 B_BMF 和数值训练构件。新 HCLD 允许修复前缀路径、在硬数据条件满足后开展七组 × 四任务 × 两种子的 56 个 P1 单元；不把先前 review-only 范围当作永久禁止，不添加“RAW 探针必须先赢”的门槛。

`CODEX_TASK.md` 同时明确要求阅读 README、01–05、proposal 与 TEST_MATRIX，但当前仅有 CODEX_TASK、02、03、04。主工作区 README 是另一个旧任务，不能冒充 HCLD 包的 README。**缺失 01 最小 C 数据合同，无法唯一确定 SOH 修复、phase 分段/150 点重采样、逐点标签来源、监督 mask、统一 cohort 与 source scaler 规则。** 详见 `DATA_CONTRACT_GAPS.PUBLIC.md`。本轮不自拟这些科学选择以制造开训资格。

原 N46/SMHT 负结果、scope 锁与归档保持，旧分数没有移入新主表。四个固定内部域仍存在历史开发暴露；新数据版不会将它们变为未见测试。P2/P3、正式第三 seed、outer/Na/Zn 及其它 carrier 均未启动。

## 已完成的可执行工作

- SOH 直接头、phase-local VIQ patch、共享多 key region 内容读取、活跃容量 H_FIXED、表征差分 ΔZ、共享两层局部时间 Transformer、健康/固定时距 query、RAW 辅助头与严格 all-missing SOH 回退。
- 六个 HCLD 变体共同组件初始化逐张量一致；H_FIXED 以全部参与计算的 MLP/scale 补偿容量，比删除的 attention 多 6 参数。H_FULL 的 quality 系数仍需在真实 C coverage 分布上核验是否可检验。
- B_BMF 保留既有固定官方来源的双视图、四层 decoder、memory、gate 与合法 recovery/alignment 辅助监督。zero-condition、固定 phase 坐标、SOH 派生手工特征、128 节点和 missing 适配逐项明示，见 `BMF_INTEGRATION_AUDIT.md`。没有把它称为原论文 metadata-rich 成绩复现。
- `effective_update` 对整个 effective batch 的合法 query 数归约，仅调用一次 optimizer step；BMF recovery 和 alignment 各自使用全批有效 query/电池分母。预热不更新 fusion，epoch31 开始建立 fusion Adam 状态，分支状态继续保留。resume 恢复模型、Adam、RNG 与 loader generator，并验证身份/hash。
- 数据底层构件先切 `cycle_data[:100]`，再复制允许字段；保留 V/A/Ah/秒单位、逐通道 finite mask、三种坐标、固定角色清单。它们尚不是完整 C dataset。

工程主结果：`ENGINEERING_TESTS.xml` **80 passed，0 failed，0 skipped**。覆盖 shape、phase 边界、mask/NaN、全 RAW 空回退、多 key 注意力、共享 query、ΔZ、两分支梯度、有效批次累积、warmup、resume、浮点/整数 query、future 不入推理、metadata 与 RNG 边界。这些是本轮自行实现的测试，不能声称“包内原模型测试全部通过”，也不能代替缺失的完整 TEST_MATRIX。

## 实测计算开销

RTX 4060 Laptop，PyTorch 2.4.1+cu121，FP32、TF32 off。输入均为独立合成张量 `[B,100,2,3,150]`，约 10% 逐点缺失，标准化数值没有来自真实数据。真实 batch 1 和 32 各预热一次、测三次中位数；训练为 microbatch8/effective32 的一次实际 joint 更新。全部七组无 OOM。详见 `SYNTHETIC_PROFILE.json`。

| 组 | 总参数 | batch1 推理 ms | batch32 推理 ms | 累积训练 peak allocated MiB |
|---|---:|---:|---:|---:|
| B_S | 29,440 | 0.472 | 0.481 | 32.3 |
| B_R | 133,120 | 3.880 | 18.316 | 211.8 |
| B_CAT | 203,776 | 3.038 | 16.979 | 212.7 |
| H_FIXED | 200,071 | 3.320 | 15.756 | 203.2 |
| H_ALIGN | 200,065 | 3.589 | 16.939 | 213.4 |
| H_FULL | 200,067 | 3.753 | 18.534 | 213.5 |
| B_BMF | 2,712,434 | 5.317 | 10.936 | 191.2 |

B_BMF 可训练参数为 2,580,849，冻结的 zero-condition weight 和非法 life head 单列，不当作活跃容量。上述显存是 PyTorch 本进程 allocator 峰值，不是整卡其它进程占用；没有停止其它任务或改全局环境。三次短测只供本轮资源可行性判断，不支持效率优越性主张。平台没有编入 flash-attention，实际警告保留于执行记录。

PyTorch profiler 已给出支持算子的 FLOP 与 FLOP/2 等价值，但 fused attention/非线性计数不完整；**精确总 MAC 尚未完成，不能把支持算子下界冒充总 MAC。** `operation_count.scope` 明确记录此限制。

最终 profile 单独计 **7 次合成 optimizer update**，状态已丢弃，没有保存 synthetic 选中权重。另一次只读复核执行了 2 次 CPU 合成更新，比较 H_FULL micro1/micro3：loss 差 4.54e−8，参数最大差 1.21e−6。FP32 累积与整批不能声称逐位等价；主测试同时检验梯度数值接近及更新次数。其它单元测试和早期 profile 重跑的优化步骤均属于合成工程检查，不计为 source debug/formal fit。

## 数据证据与边界

固定四任务所有 train/val/inner 文件名均唯一匹配，跨任务去重为 576 个提供 PKL；这只是文件可用性，不是 C cohort 合格数。

只打开固定 `outer_HUST__inner_ISU_ILCC/source-train/[ANONYMIZED_SOURCE_CELL]` 检查前100记录。整体 pickle 反序列化确实读取 source 未来字节，随后立即只复制前缀、丢弃全对象，没有查看或处理后缀观测、全长或 EOL。底层抽取对“完整对象先切”和“预截对象”一致；这只证明该 primitive，不证明上游 BatteryLife PKL 或未实现的 C 清洗全链条因果性。inner/outer PKL 和旧 NPZ 数组未读取。详情与 SHA 见 `DATA_READINESS.PUBLIC.json`。

目前没有 source-only scaler/coverage 分布实测、完整 cohort 评分、C 逐点标签认证或真实八电池学习检查，相关项明确保留未完成。

## 工程失败和修复

见 `ENGINEERING_FAILURES.json` 和保留的 `ENGINEERING_TESTS_PRE_FIX.xml`。包含 pytest 临时目录权限/父目录错误、CUDA profile 需要显式设备序号、CPU 模型构造意外触碰 CUDA RNG，以及辅助损失累积测试对 FP32 Adam 舍入容差过严。最后一项保留实际失败 XML；改为直接检验梯度，并容许近零梯度经 Adam 放大后的 2e−6 参数绝对误差。没有修改训练归约来迎合测试，也没有抹去失败后声称首次全通过。

## 尚未执行与下一步最小修复

`prepare_hcld.py prepare-c` 实际拒绝缺合同构建；`run_hcld.py check-readiness` 实际拒绝缺 DATA_CONTRACT、execution lock、远端登记的正式 fit。当前 `configs/HCLD_IMPLEMENTATION_SCOPE.json` **不是执行锁**。`run_hcld.py` 只含已测试的单批训练构件和 readiness，尚未接入完整数据加载、epoch/checkpoint 选择或 56 单元调度；`finalize_hcld.py` 只登记 56 个 NOT_STARTED，并拒绝把未知完成 marker 当验证结果。

最小解除步骤：提供完整 HCLD 包，尤其 01。随后按合同补齐 C 路径、逐点来源和共同 cohort/source scaler；在固定 source 样本完成后缀扰动/删除的全路径检查及真实八电池学习检查；再补全数据绑定训练/评分/恢复调度、精确 MAC 与缺包工程矩阵，推送 execution lock、核验远端登记，才开始新的 56 个 P1 fit。全部 source 选择封存之前不打开本批 inner。

**优势：** 架构、信息边界与训练数值路径已成为可运行、可审查代码，完整领域基线也已接通，能减少后续正式开训的工程不确定性。

**劣势与风险：** 尚无合法完整 C 数据与任何真实模型选择结果；上游 PKL 因果来源、quality 信息分布、真实学习性和跨域效果仍未知。工程正确性的当前置信度高，依据为测试与实际 profile；科学收益没有证据，不能评级为已成立。研究建议为 **NO_P1_EVIDENCE**，不套用 PROMISING 或 STOP_CURRENT。
