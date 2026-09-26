# PCSA Core Mechanism V1 — Final Decision

1. **Pattern 是否还有证据支持作为核心机制？**
   本阶段六个 variant 全部为 NoPattern，未包含 pattern-on 对照，因此不能从本矩阵单独支持或否定 pattern 核心性。

2. **State summary 是否是主要 shortcut？**
   配对比较 `NP-NoState - NP-SummaryOnly`：不支持 state summary 的额外贡献。结果显示 NoState 的 MAPE 更低；state summary 可能是有害或与其他路径交互。该结论限定于 seed=2024 的 sealed Li evaluation。

3. **State-conditioned modulation 是否有独立贡献？**
   配对比较 `NP-NoState - NP-ModOnly`：不支持 state-conditioned modulation 的独立正贡献。结果显示 NoState 的 MAPE 更低，当前数据不支持 modulation 带来独立正贡献。

4. **Attention modulation 与 FFN modulation 各自是否必要？**
   预注册比较 `NP-AttnOnly - NP-ModOnly`：支持 attention-only 相对 both modulation 的收益；`NP-FFNOnly - NP-ModOnly`：支持 FFN-only 相对 both modulation 的收益。单独调制都优于同时调制，但两者仍未优于 NoState；因此当前证据不支持把 attention 或 FFN modulation 宣称为必要的正向机制。

5. **下一阶段是否值得继续做 state-content audit？**
   值得。优先级保持为 SOH-only、dynamics-only、no-progress；其次是 short/medium/long 与 lag 定义；最后再审计 latent token delta、StagePyramid、DualCoordinate 和跨 backbone/三种子确认。

## Evidence boundary

本文件不把单种子结果写成三种子稳定性结论；paired bootstrap 只表达 battery/dataset sampling uncertainty。
