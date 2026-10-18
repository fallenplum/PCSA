# Battery TSFM BDTF Paper

## HCLD v1：工程实现，正式实验待 C 数据合同

当前 `codex/hcld-observation-dynamics-v1` 以四份新 HCLD 规格实现六组 Transformer 载体与完整同信息 BatteryMFormer。80 项工程测试通过，七组完成 GPU 合成 batch1/32 推理及 effective32 更新 profile。**缺失 01 最小 C 数据合同，C 物化、真实 source debug、正式 P1 与 inner/outer 评分均未执行。** 详见 [本轮报告](report/hcld_v1/RESEARCH_REPORT.md)、[数据缺口](report/hcld_v1/DATA_CONTRACT_GAPS.md) 和 [工程复现](report/hcld_v1/REPRODUCE.md)。下文保留历史阶段结论；不将此前 review-only 范围冒充新 HCLD 的永久禁止，也不将工程检查冒充预测收益。

## A–D 数据、历史证据与文献审查

本分支 `codex/soh-evidence-literature-review` 完成只读审查：16项信息/标签矩阵、16条假设账本、三篇原文与26份固定源码审读，以及1个条件候选的逐层评审。**因果SOH前缀与逐点标签来源未闭环，当前训练资格为0。** 详见 [审查总报告](report/research_review_20261017/REVIEW_REPORT.md) 和 [候选评审](report/research_review_20261017/D_CANDIDATE_REVIEW.md)。未新增训练、数据split或outer评价，N46/SMHT原停止决定保持；不将历史开发暴露称为被新split消除。

## SMHT 新提案：P0 与 S0

分支 `codex/smht-support-matched-trajectory` 从下述 N46 归档提交建立，单独检验 SOH-only 的完整监督、分层坐标和支持正则。**P0 与 S0 已完整执行：40/40 个新 fit、40/40 个选中状态独立重放通过，H_FULL 决定为 STOP_PRIMARY。** 原包37项与本地38项测试通过，执行锁在首个正式 fit 前远端登记，历史 fit 复用为0。完整结果见 [SMHT S0 报告](report/smht/SMHT_S0_REPORT.md)，有限结论见 [结果解读](report/smht/SMHT_S0_FINDINGS.md)，验收见 [S0_DELIVERY_VERIFICATION](report/smht/S0_DELIVERY_VERIFICATION.json)，复现入口见 [SMHT_REPRODUCE](report/smht/REPRODUCE.md)。旧部分审计、全部负结果及本机权重保留，N46 原停止决定及其工件保持原样。S1、第三 seed 和 outer/Na/Zn 未运行，不自动生成新矩阵。

## N46 研究归档决定 2026-10-17

**完整执行，主候选不晋级；保留前缀辅助训练的有限方向性信号，停止PRFA/GLS独立有效性的当前主张。** 暂不启动 N46 C，不生成缺乏新证据的 N47 训练矩阵。重新立项以同信息下的强 SOH-only 及直接函数基线为最低比较标准，事前区分观测历史函数外推、共享预测器残差外推和 RAW 给定 SOH 后的条件增量。

完整决策、保存边界和立项前的原论文/官方代码要求见 [N46 研究归档决定](report/n46/RESEARCH_DECISION_20261017.md)，机器可读记录见 [N46_RESEARCH_HOLD.json](status/N46_RESEARCH_HOLD.json)。以下论文运行说明为既有协议，不构成启动新阶段的授权。

这是论文专用、泄漏安全、可恢复的服务器实验仓库。正式任务固定为：用前 100 个循环预测第 101 个循环至 EOL 的 SOH 轨迹；锂电采用真实数据集身份的 LODO，随机种子固定为 `42, 2024, 3407`。

## 当前锁定范围

- 锂电 K=100 合格语料：576 个物理电池，10 个真实数据集。
- `Tongji1/2/3` 是同一个 Tongji 数据集，必须合并；禁止按文件名前缀当作 3 个独立数据集。
- 外层 test 数据集不参与训练、验证、归一化、超参数选择或 early stopping。
- 训练数据集内验证划分由固定哈希种子 `20260908` 生成；三次优化 seed 共用完全相同的 split。
- 正式 baseline：DLinear、CPMLP、PatchTST、iTransformer、CPTransformer、BatteryMFormer。
- TimesNet 仅在仓库存在可审计稳定实现时纳入；本次审计未发现，因此锁定为 `IMPLEMENTATION_MISSING_NOT_MANDATORY`。
- 新实验的论文模型：A0-PM、Full PCSA。Full PCSA 是最终模型。
- `Final`（Full PCSA + 有界乘法 GRU residual）仅保留为已完成的历史消融；不再调度 Na-ion/Zn-ion 或后续实验，也不进入最终主表。

## 服务器开机后的最短路径

```bash
python scripts/verify_server_pack.py --archive /root/autodl-tmp/paper_canonical_data_v1.tar.gz
python scripts/audit_server_hardware.py --output audit/SERVER_HARDWARE.json
python scripts/preflight_paper_matrix.py --mode server
python scripts/run_li_lodo_matrix.py --group baselines --resume --gpus auto
```

只有 preflight 返回 `READY-FOR-LI-LODO` 才允许执行完整矩阵。完整矩阵结束后运行：

```bash
python scripts/finalize_li_lodo.py --group all
python scripts/run_crosschem_matrix.py --group paper --resume --gpus auto --workers-per-gpu 2
python scripts/finalize_crosschem_paper_group.py
python scripts/build_pcsa_failure_analysis.py
python scripts/finalize_paper_tables.py
```

详细迁移步骤见 `docs/server/AUTODL_RUNBOOK.md`。数据包与权重不进入 Git。

正式评价只以固定 `K=100` 为主指标，即观察前 100 个循环后预测 cycle 101 至 EOL；`K=10/25/50` 仅作辅助切片。禁止把 K=1--100 pooled MAPE 写入主结果表。

## CPTransformer 特征公平性补充实验

为消除 Full PCSA 额外使用 SOH/CE/EE 而普通 CPTransformer 未使用这些信息的混杂，仓库另设独立补充矩阵：`CPTransformer-FM` 与 `CPTransformer-PCSA`。该矩阵不改变原 baseline 配置哈希和 108-cell 完成计数。

```bash
python scripts/run_cptransformer_pcsa_comparison.py --status
python scripts/run_cptransformer_pcsa_comparison.py --resume --gpu 0
python scripts/finalize_cptransformer_pcsa_comparison.py
```

完整定义、可解释对比和局限见 `report/CPTRANSFORMER_PCSA_COMPARISON_PROTOCOL.md`。
