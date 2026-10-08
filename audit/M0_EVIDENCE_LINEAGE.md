# M0 证据谱系与兼容性审计

## 版本来源

2026-10-08 经 GitHub connector 实时读取：PCSA main 为
`0d7ced3792f555cec10cda69c512bce9ad008246`，目标 codex 分支为
`a2b06ff5e68b6c86ff5c6ed632c98459b6bb30e9`。本地 `PCSA/main`
仍为 `eb6c8968816f89706d415fd0f7e5c149766ad4a1`，且有用户结果变更与删除。
禁止在该旧 checkout checkout/reset/clean。后续研究 checkout 的 codex SHA 与远端相同，
main 是其祖先。新实验独立 worktree 从最新 codex SHA 派生。

## 已审阅材料及三种不可混用的基线

按任务书顺序审閱 docs/01_PROBLEM_AND_PROTOCOL.md、docs/03_PCSA_ARCHITECTURE.md、
docs/04_RESULTS_AND_LIMITATIONS.md、README.md；N3R/N3 Mamba 报告与两个 N3 锁；
N3 model/mamba2_backbone/transformer_backbone；T1 multiseed 报告、锁和两套 T1 runner；
N1 HistoryQueryModel；N1A、N6、N7 runner；N13 报告和 outer 锁；N4R 优化分解报告。
所有源文件以独立 provenance JSON 中的 SHA256 留存身份。

|来源|实际含义|历史数字，仅身份审计|
|---|---|---|
|N3R|RAW+SOH，absolute encoded SOH direct decoder；正确官方 residual Mamba2|H0 1.827311%；H1 1.925552%|
|T1 A1 / H0D0|RAW+SOH，same-battery encoded SOH100 + 原 direct residual head|seed2024 四折 1.757861%；三种子 1.746469%|
|N13|上述强基线额外加 225 参数趋势条件 query correction|三种子开发集 1.689896%|

N4R 的旧正收益几乎全部由第二阶段 AdamW restart 解释。M0 不用任何 restart、
Moirai/LoRA、MCRM、趋势校正或新 decoder。N13 outer 分支工作树已有未追踪目录，
M0 没有打开或修改其中任何 target metrics/predictions。

## H0 实际模型图

“GlobalConv”实际是每循环独立的 Conv1d(4,32,k9,stride4,pad4)、GELU、
Conv1d(32,64,k7,stride4,pad3)、GELU、AdaptiveAvgPool1d(8)，flatten 得到512维，
与3维 physical 拼接后 Linear(515,128)、LayerNorm、GELU。
4个 PreNorm HistoryBlock：8 heads MultiheadAttention、residual/dropout、
Linear(128,256)-GELU-Dropout-Linear(256,128)、residual；末端 LayerNorm；
masked mean；Linear(128,256)-GELU-Dropout-Linear(256,128) direct head。
Learnable position 为零初始化 `[1,100,128]`，不是 sinusoidal encoding。

旧 N1 实例化总参数807652，active路径690784。额外 time_embedding、query_attention、
query_norm、absolute_head、semantic_heads 在 N1-C0 forward 中不参与输出。
M0 保留初始构造顺序与这些兼容字段，但冻结 inactive 参数，不把它们计入容量。
R0 的原图数值重放通过实际单元测试后才记 PASS。

## 输入、坐标与优化

输入 raw `[B,100,4,300]`，channel_order 为 voltage/current/capacity/normalized_coordinate。
physical 是 encoded soh_input + CE/EE；仅 source-train 计算每通道 mean/std，
CE/EE 在标准化之后置零。anchor 为原始 encoded soh_input[:,99]，不使用标准化 q 或未来点。
真实 SOH 转换 `real=0.8+0.2*encoded`；128 query positions 为 float linspace(100,4999,128)，
训练 label indices 为该 grid 的 np.rint 值；插值仍用原 fractional physical grid。
索引100代表物理第101循环。有效标签 mask 额外明确排除 indices0..99。

同一 runner、AdamW、lr3e-4、wd1e-4、batch32、40epoch、patience10、clip1，
seed2024筛选；仅 source-validation 等域宏平均用于 checkpoint 选择。
共享 encoder/direct_head 先通过完整 N1 初始化模板构造，新增 mixer 后恢复模板构造结束的 CPU RNG，
故同 seed 共享初始化与样本顺序相同。正式 fit 保存实际 hash 与各 epoch batch order hash。

## 为什么不直接复用旧 R0

旧 T1 日志记录未保留 checkpoint，未记录可用于审计的完整运行时版本，
无法在当前 WSL 上直接 replay selected state。M0 改为全部四折同 runner 重训，
首个 HUST/2024 为正式重训练复现探针；保留旧 1.687502513075767% 仅供偏差审查。
旧 loss 的 mask/denominator dtype 跟随 pred；本轮在任何减法、掩码和归约之前显式转float32。
这项数值规则对所有候选同时实施，故不把旧指标当成 M0 同协议主基线。

## 容量与 mask

六个官方 Mamba2 capacity 配置只实例化测参数，不访问训练/验证标签。
R3 固定 expand2、d_state128、4 layers、dconv4、headdim64，无 position；
active 686736，相对 R0 690784 差0.5860008%，满足5%阈值。
R1 native active618640；R2额外12800个有效位置参数，不是严格参数匹配。

canonical K100样本全部100循环可观测。对 synthetic trailing padding，
输入、每层 mixer 输出和 residual carry 均遮蔽，最终 residual+norm 后再遮蔽。
官方因果卷积与因果状态更新保证后方padding不改变之前有效token；必须由GPU测试验证。
non-contiguous masks明确hard fail；不能把有间隙的mask抹零后声称等价。

## 研究限制

统计视角：四个fold是四组source-validation配置，电池跨fold重复，不能当独立样本bootstrap。
实现视角：R3改变状态容量，比较仍混合状态配置与参数数，不能声称纯容量因果隔离。
工程视角：GPU吞吐和内存必须实测；K100下复杂度表达式不证明速度优势。
所有旧结果仅历史背景；M0只支持开发集资源分配，不构成新outer LODO、化学体系泛化或创新性证据。
