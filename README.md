# Battery TSFM BDTF Paper

这是论文专用、泄漏安全、可恢复的服务器实验仓库。正式任务固定为：用前 100 个循环预测第 101 个循环至 EOL 的 SOH 轨迹；锂电采用真实数据集身份的 LODO，随机种子固定为 `42, 2024, 3407`。

## 当前 Mamba 研究分支：M3.0

本分支 `codex/m3-zero-training-diagnostic` 延续 M0/M1/M2，已完成固定 seed 2024 的 B0/B1/B2 零训练诊断。B2 起点误差劣化在 source-train held-in 与 source-validation replay 上复现，但未建立支持起点抑制约束的机制证据，**M3.1 未运行**。没有可核验的 B0/B1/B2 source-train OOF 预测；held-in 结果不作为交叉验证证据。

完整结果见 [M3 诊断报告](report/M3_ZERO_TRAINING_DIAGNOSTIC_REPORT.md)、[条件判定](results/m3_zero_training/M3_DECISION.json) 和 [发布清单](results/m3_zero_training/M3_RELEASE.json)。Git 保留只含模型输出的 128-query 预测文件、逐电池指标、趋势分组、时距曲线和 SVG/PDF/PNG/TIFF 图；原始输入、target 和权重保持本地。

在普通 NumPy 环境中复核已发布证据：

```bash
python scripts/verify_m3_release.py
```

对原标签独立重算需要 canonical corpus 和本地完整预测文件，使用 `python scripts/audit_m3_zero_training.py --audit-only`；重新前向推理还需要原 M1/M2 检查点与官方 Mamba2 CUDA 环境。以下 PCSA 范围和服务器流程为继承的历史协议，不表示 M3 已运行 outer-test 或确认了新机制。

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
