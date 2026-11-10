# 既有补充 baseline 结果的有效性更正

本文件于 2026-11-10 补充发布，针对 PCSA 提交 f242a300b5297626b5b975b390c9b1ea5db14bb5 中的 supplemental baseline 归档。该提交的训练与评价曾运行至回执写入，本次源码审计发现其中 80 个新增 native 单元的单位和选模失配，以及两个模型的官方身份归属错误。原始报告和数值留作历史记录，下列状态用于决定后续论文证据的引用范围。

## 已证实受影响的 80 个新增 native 单元

| 归档名称 | 新增单元 | 已证实问题 | 当前证据状态 |
|---|---:|---|---|
| S-Mamba-adapted | 30 | native 输出被按 encoded 再次解码，影响 source 选模、早停及 target 评分，核心结构与官方不同 | 暂停引用原准确率与官方模型比较 |
| SambaMixer-adapted | 30 | 同上，另缺少官方双轴 Mamba 与跨层混合结构 | 暂停引用原准确率与官方模型比较 |
| iTransformer，seed 31415 | 10 | native 输出被按 encoded 再次解码，影响 source 选模、早停及 target 评分 | 暂停引用该新增 seed 的正式风险 |
| CPMLP，seed 31415 | 10 | 同上 | 暂停引用该新增 seed 的正式风险 |
| 合计 | 80 | 单位失配已由归档源码核验 | 需要独立恢复计划 |

新增 native 模型的 train_native.py 将 query 和 anchor 的训练标签转换为真实 SOH，转换公式为 native = 0.8 + 0.2 × encoded。归档 scripts/viq10lodo_new_baselines/io.py 直接将模型输出传入 dense_from_queries。原 metrics.score 随后把该数组作为 encoded 再执行一次解码。归档 scripts/viq10lodo_smamba/train_native.py 的 source 选模调用同一 IO。统一 evaluator 也沿用这一失配路径。

当真实 SOH 与模型 native 输出均为 0.9 时，该错误评分把模型预测解释成 0.98。它会产生 0.08 的虚构绝对误差，MAPE 约为 8.89%。这可直接解释为何原有数值不足以代表正确部署单位下的预测风险。

该问题同时影响 selected epoch 与 patience。仅修正现存 selected 权重的 target 输出坐标，所得结论应标为“错误 source 选模轨迹下固定 checkpoint 的更正评分”。公平对照的恢复还需要 source-only 全验证快照重放、正确 selected 权重可用性核查，以及错误早停是否截断合法训练预算的核查。本次零训练证据任务没有修复或重训这些训练轨迹。

## 两个归档模型的名称更正

S-Mamba 官方核心采用 Mamba1 的双向求和和 post-LayerNorm、Conv1d FFN。归档模型将 mixer 改成 DenseMamba2，改成双向平均与 prenorm Linear FFN，增加 token 位置参数，并加入固定的时距偏置。这些改动改变了核心计算。更正材料统一将该归档模型标为 **Custom-BiMamba2-FFN**。它的参数量和推理成本代表该自定义计算图。[锁定版 S-Mamba 模型](https://github.com/wzhwzhwzh0921/S-D-Mamba/blob/e7e8bf04066135afa43d85b0a87afa97cda16e3f/model/S_Mamba.py)，[锁定版双向 EncoderLayer](https://github.com/wzhwzhwzh0921/S-D-Mamba/blob/e7e8bf04066135afa43d85b0a87afa97cda16e3f/layers/Mamba_EncDec.py)

SambaMixer 官方核心包含 token Mamba、沿 channel 轴的 Mamba 或 BiSamba，以及前层两类 mixer 输出的加权混合。归档模型采用 token DenseMamba2 加普通通道 MLP，缺少上述双轴与跨层结构。更正材料统一将该归档模型标为 **Custom-Mamba2-MLP**。官方源链接支持架构比对，精确归档 commit 的所有文件字节仍需在执行环境认证。[SambaMixerBlock](https://github.com/sascha-kirch/samba-mixer/blob/main/samba_mixer/layer/samba_mixer.py)，[SambaMixerBackbone](https://github.com/sascha-kirch/samba-mixer/blob/main/samba_mixer/model/backbones/samba_mixer.py)

## 40 个旧复用单元的状态

iTransformer 与 CPMLP 的 seed 2024、3407 共 40 个单元来自较早的 viq_only_10lodo_extension_v1。当前已取回的该路径源码中，extension/io.py 复用基础 viq10lodo/io.py。基础 predict 对声明 native_output 的模型明确执行 (native − 0.8) / 0.2，再进入 encoded 归档与评分。这与新增故障路径不同。

因此，40 个复用单元保持 **待历史执行身份独立确认**。需要将原执行源码哈希、checkpoint、source archive、receipt 与选模历史对应起来。它们没有被计入前述 80 个已证实失配单元。当前补充汇总中拼接新旧 seed 的 iTransformer 与 CPMLP 总均值，应暂停作为正式三种子比较依据。

## NORM 与 FUSE 的单位、精度和选模状态

这两项从 PM16 派生，模型输出继续使用 encoded SOH。训练配置来自 B0-FAIR，构造器继承的 fair_arm 仍为 B0-FAIR。fair._amp_enabled 对该值返回 False，因此训练与归档评价器均采用 FP32。其训练期验证保存完整 validation_archive_path，compact 快照的早返回分支对这组完整历史不触发。

本轮重新读取 NORM_FUSE_RECEIPT_AUDIT.json 所列 60 个既有评价回执的脱敏字段，覆盖 10 域和 seed 31415、2024、1234。每条回执保留原文件名、SHA256、完成状态、恢复差异、评分复算差异、验证快照重放数及评价新增更新数。

| 组别 | 已完成评价回执 | 原评价记录的验证快照重放数 | selected 全预测最大 encoded 差异 | 评分复算最大差异 | 评价新增优化器更新 |
|---|---:|---:|---:|---:|---:|
| NORM | 30 | 1089 | 0 | 0 | 0 |
| FUSE | 30 | 990 | 0 | 0 | 0 |
| 合计 | 60 | 2079 | 0 | 0 | 0 |

这项核验是对原评价回执及其源码分支的重新审查。2079 表示原评价记录的快照重放总数，本轮没有再次运行 2079 份 snapshot 网络。回执记录表明，这 60 个单元恢复后的 selected 全预测与原 source archive 完全一致，保存数组上的独立评分差异也为零。结合 encoded 单位与 FP32 路径核验，NORM/FUSE 的既有结果可继续用于其原协议下的精度比较。原综合表中跨 native 与 encoded 模型的排名判断仍需撤回。

## 三种子组成和统计口径

已发布 JSON 的实际记录为 iTransformer/CPMLP 使用 31415、2024、3407，其余四项使用 31415、2024、1234。它们共享两个 seed，第三个 seed 不同。该表的三种子均值属于不同 seed 组成的描述性汇总。逐种子配对或同一既定三种子 claim 需要按真实交集和完整单元身份计算。

## 对参数量与推理成本证据的影响

统一计数和指定实现的前向计时仍可测量。精度—成本联合图的风险坐标必须来自已通过单位、source 选模、selected 恢复与评分支持核验的模型。Custom-BiMamba2-FFN 和 Custom-Mamba2-MLP 应放入明确命名的附表。正式官方 baseline 的效率结论需要保留官方核心，并披露任务接口、算子后端与实际模型规模。

现存源码、回执和数组保留了排查与恢复的依据。其局限在于错误 source 指标可能改变早停位置，现存 selected 的正确尺度复算无法自动恢复完整训练轨迹。上述故障的后续恢复范围应单独登记。

## 历史报告的更正入口

PCSA 的 research/viq_only_10lodo_supplemental_baselines_v1 下，建议在 README.md 与 reports/VIQ_ONLY_10LODO_SUPPLEMENTAL_BASELINES_FINAL_REPORT.md 顶部加入指向本文件的有效性说明，保留原表作为历史记录。PUBLIC_ARTIFACT_MANIFEST.json 与 reports/VIQ_ONLY_10LODO_SUPPLEMENTAL_BASELINES_COMBINED_SUMMARY.json 可增加独立的更正引用与证据状态字段。CSV 使用同名 validity sidecar，保留原始数值列及解析格式。原 EXPERIMENT_LOCK.json、SPEC.json、源码快照和历史数值应由本文件引用，维持执行身份可追溯。

可使用如下 Markdown 提示。

> 2026-11-10 有效性更正已发布。80 个新增 native 单元的 source 选模、早停和评分受单位失配影响，两个自定义 Mamba2 模型的官方身份归属已更正。NORM/FUSE 的 60 个回执保留完整 encoded、FP32 路径，原评价记录的 2079 份快照重放及 selected 恢复差异见新更正文件。请结合更正文件解读历史数值。
