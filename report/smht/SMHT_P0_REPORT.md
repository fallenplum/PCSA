# SMHT P0 本地验收报告

**P0 通过：原包 37 项测试与本地 38 项集成/数值对齐测试全部通过。P0 本身未执行正式 fit 或 inner 评价。**

原始缺包时的部分审计保存在 p0_partial_6f8aef9c；补齐 ZIP 的三份 Markdown 与此前逐字节一致，10 项 MANIFEST 身份全部通过。

工程修订 I01_REFERENCE_PARITY 在正式训练前对齐参考实现的直接 FP64 帽基、能量舍入、局部差分掩码归约及乘法顺序。合成 loss/gradient 和四任务真实 source-prior 均对齐。未改变科学公式、alpha=.1、lambda=.001、网格、split 或门槛。

| task | train / val / inner | 细节权重范围 | 0.1×delta / point 梯度比 | 0.001×support / point 梯度比 |
|---|---:|---:|---:|---:|
| outer_HUST__inner_ISU_ILCC | 352 / 38 / 142 | 0.18461–1.35685 | 0.0270458 | 0.0007094 |
| outer_ISU_ILCC__inner_MATR | 299 / 32 / 103 | 0.20090–1.47658 | 0.0672392 | 0.0003177 |
| outer_RWTH__inner_Stanford_2 | 386 / 41 / 101 | 0.25952–1.90748 | 0.0526833 | 0.0004872 |
| outer_MATR__inner_Tongji | 365 / 39 / 69 | 0.25694–1.88852 | 0.0511273 | 0.0004494 |

以上梯度只作 source-train 前后向检查，optimizer 更新为 0，未以 inner 调整尺度。源统计与 N46 原始统计逐位相同；train/val/inner ID 互斥，outer 整域剔除，全100圈可见。NPZ 会临时解压整列，不宣称操作系统从未读取 outer 字节；outer 样本不保留、不构造评价 loader。

flat/hierarchy 参数29,440，宽 MLP58,752；固定128维变换满秩，两者函数空间相同。源实际批次相同 dropout RNG 下初始化一致，转换不消耗 CPU/CUDA RNG。前向只接收可观测前缀；future mask/target/EOL 不作为输入。

源目标网格投影仅为表示上限诊断，使用各条源轨迹自身标签，不能写作可部署预测。P0 的1402个 task-battery 条目跨任务存在重叠，不是1402个独立电池。

本轮从头训练全部40个 S0 组合；不复用历史 fit。相同初始权重并不足以证明完整 AdamW/更新路径匹配。执行锁及远端登记必须早于第一轮正式更新。S1、seed3407、outer/Na/Zn 不自动运行。

优势是原参考数值对齐、强 SOH-only/dense/宽 MLP 控制及明确身份；风险是历史开发暴露、域移位与非随机删失尚在。工程验收置信度高，预测收益必须等待 S0 工件，不由 P0 推定。

复核：`python scripts/prepare_smht.py`（仅 P0）；`python scripts/verify_smht.py p0`。正式训练开始后不要重跑 P0 覆盖其训练前证据；交付使用 `python scripts/verify_smht.py delivery`。
