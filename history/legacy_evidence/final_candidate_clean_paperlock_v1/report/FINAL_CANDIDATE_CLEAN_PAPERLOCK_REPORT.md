# Final Candidate Clean Paper-Lock Report

## 最终结论

**FINAL-CANDIDATE-PAPERLOCK-PASS-WITH-LIMITATION**；下一阶段：`CLEAN-BASELINE-COMPLETION`。

## 十项必答

1. Canonical GRU residual：已从源码、历史 lock 与 checkpoint 配置恢复，参数量 64,384，乘法修正上界 0.08。
2. true-target residual leakage：部署前向已排除；future target 只用于 train/validation 监督。
3. 9/9 upstream：全部通过实时 LoRA→feature→head 哈希与 split 集合审计。
4. MATR seed42/3407：seed42 A0=5.055311%, Full=2.645656%；seed3407 A0=3.911921%, Full=3.981859%。
5. 三 family macro：A0-PM=6.031824%，Full=5.376269%，Final=4.884727%。
6. Final vs Full 正向 cell：7/9。
7. Final vs A0-PM 正向 cell：6/9。
8. family mean gain（Full−Final）：HUST=0.258509 pp，MATR=0.381185 pp，Stanford=0.834932 pp。
9. Stanford residual repair：2/3 seeds 优于 Full。
10. Stanford Final 是否超过 A0-PM：否。

## 优势

- 使用完全相同的 family-exclusive fold、seed 和 K=100 目标；统计单位先按物理电池并合 seed，再做 family 等权 bootstrap。
- 残差模块轻量、冻结 Full-PCSA、修正有界，部署输入不含未来标签。

## 劣势（风险）

- 若 gate 为 FAIL，GRU 不得作为论文最终模型，必须回退 Full PCSA。
- 历史 contaminated/superseded 数字仅作诊断，未进入正式统计。
- baseline 目前仅做 readiness audit，尚不能全部用于正式横向比较。

## 置信度

协议与 lineage 结论：高；模型 paper-lock 结论：高（由预注册 gate 与 10,000 次分层配对 bootstrap 决定）。
