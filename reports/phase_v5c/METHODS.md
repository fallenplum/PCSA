# V5c 复现与统计口径

## 输入与边界

PCSA 的 `codex/phase6-ce-mamba-main` 分支在分析开始时的 Git HEAD 为 `05e0be542ec0c834ab3423e8f8a8ba212afd0fc0`。对应 V5b 训练基线为 `3abf27c498d915f23182c2d151b2a33c0530772c`。原始任务见 [修订版](../../ElectroSSM_V5c_实验任务修订版.md)，随附核验脚本 SHA-256 为 `5104b6ffa9e85c67b2dde0660c9ffe4c7353ecc5c6b5bc2567ee83d70b3758de`。

训练机只读输入为 `/data1/chen_home/phase6_v5b_3abf27c`，独立运行目录为 `/data1/chen_home/phase6_v5c_05e0be5`。原环境 PyTorch 2.6.0+cu124、NumPy 2.2.6。训练机的归档和缓存位于同一目录，清单和汇总表与本地基准逐字节匹配。只读取 Train_578 缓存，未调用准备外部验证集和测试集的入口。第 10、30 轮只读 outer，不生成早期曲线。没有执行训练步骤。

[缓存报告](cache_check.json) 记录 75 份末轮文件的哈希、形状及有限性检查结果。[一致性记录](validation.json) 包含运行脚本哈希、评分误差和全局权重。按 V5b 所存顺序、assignment 的索引和唯一名称摘要、工况、域、折、held 和 fit 数组核对。train.pt 没有原始名称，身份依据为冻结清单与文件哈希。锚点在同一前缀内相同，目标为实际 SOH 减观测末圈 SOH。未来距离从 1 起算，截尾至最后记录圈。逐前缀误差最大绝对偏差 1.46×10⁻¹⁰。所有 80 行种子、960 行跨度种子、288 行折外轮次结果均通过核对。H=500 硬切换 A0 816.20、Local 815.30。480 个硬切换单元的汇总公式和逐点重算相符。

## 统计约定

- 合法前缀 S 为 10、25、50、100。有效组合数依次为 578、578、575、578。每颗电池的每个前缀内先按有效时点等权，再按有效前缀、电池、五个种子等权。只在域等权口径先求各域均值。所有 [预测组合](models.csv) 在每个种子内部逐点计算。
- 权重均指 A0 或 Local 的占比。常数取 0.25、0.5、0.75，平滑取 u=clip((h−200)/800,0,1) 后的 1−3u²+2u³，反向取补数，硬切换取 h≤H。事后常数由全体电池等权的二次风险最小化给出，分母零时置零。A0 为 0.269656，Local 为 0.252498。使用了答案，只作参照。各子集及单种子分数都使用全局常数。
- [配对区间](paired.csv) 为 10,000 次百分位区间，随机种子 2026。主口径抽取 271 个工况簇及 5 个种子，保留同工况整簇、同电池全部前缀和模型配对关系。每次按抽中电池总数归一并重新求两对全局常数。次要口径对全部十域分层抽簇，跨域共用种子抽样，用全体抽中电池重求常数，然后计算各子集。固定分折，未校正多重比较。RWTH 和 UL_PUR 各仅一簇。单簇域的固定规则区间只反映种子变化。
- [逐一删除](leave_one_out.csv) 每次去掉一个工况或一个种子后重求两对常数，不重新训练各折模型。[同样本](same_prefix.csv) 只纳入四段均有有效标签的电池和前缀，近端 1–500 直接按点合并。其 [符号统计](same_prefix_signs.csv) 中 mean 行先在同一组合上平均五个种子的误差差值再判符号。该子集按覆盖的 103 个工况及五种子配对重抽。
- [区间贡献](bands.csv) 分母为全程有效点数，空段计零。条件误差只在覆盖该段的前缀内求均值，缺失记 NaN。[融合恒等式](mixture_identity.csv) 的正值表示相对等权改善，权重项为 (0.5−w)(E误差²−G7误差²)，分歧项为 (w(1−w)−0.25)(E−G7)²。逐点恒等式最大偏差 4.37×10⁻¹¹。
- [种子分解](seed_decomposition.csv) 将每个时点的五种子平均平方误差分解为种子平均预测与真值的平方差及分母为 5 的种子方差。前者含模型误差和数据噪声，不能解释为纯物理偏差。weighted 列乘该域电池占全体的比重。remaining7 排除 SNL、MATR、Stanford_2，与重合七域定义不同。
- [曲线质量](shapes.csv) 只使用连续且都有真值的相邻未来圈。rise_rate 为预测差分大于零的比例，upward_step 为差分正部对全部相邻点的均值。slope_mse_x1e6 为预测与真实一阶差分的 MSE 乘 10⁶。jump 为 h 到 h+1 的平均绝对变化，gate_step 为绝对权重变化乘 h 处两预测绝对差。无相邻点时排除。跳变与回升量以 SOH 为单位。A0 平滑与 G7 的回升率分别为 4.99% 和 4.97%，斜率误差分别为 4.306 和 4.310。
- [训练支持度](training_support.csv) 采用 B3 远端节点 500、1000、2000、5000 的 ±50 圈描述窗口。以各折训练部分为准，前缀锚点合法且窗口存在有效标签即计入，any 行跨前缀去重。该指标只描述覆盖，不参与权重。
- [推理成本](inference.csv) 用折 0、种子 7 的第 60 轮权重，在 RTX A6000 上取 held 前 32 颗电池，四个前缀，eval 模式、禁止梯度。各路径独立预热一次，再同步测量七次，双路串行含 CPU 端组合。排除加载权重和预处理拟合，显存是已加载模型之外的增量峰值。单批耗时受硬件和并发负载影响。

## 复核

在 PCSA 根目录可以直接执行离线检查。合成单元测试需安装 NumPy 与 PyTorch。

```bash
python scripts/phase_v5c/verify_summary.py
python scripts/phase_v5c/test_fusion.py
```

完整重算需原训练机缓存。以下命令另建输出目录。运行推理计时还需要可用 GPU、原模型依赖与 V5b 目录中已核验的原脚本。

```bash
export V5_ROOT=/data1/chen_home/phase6_v5b_3abf27c
export V5_REPORT="$(mktemp -d)"
export V5_DATA=/data1/chen_home/phase6_ce_mamba
export V5_OUT="$V5_ROOT" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$V5_DATA"
export TRITON_CACHE_DIR="$V5_REPORT/triton"
python ElectroSSM_V5c_cache_check.py --archive reports/phase_v5b --root "$V5_ROOT" --inspect > "$V5_REPORT/cache_check.json"
python scripts/phase_v5c/fusion.py --root "$V5_ROOT" --archive reports/phase_v5b --out "$V5_REPORT"
python scripts/phase_v5c/measure_cost.py
```

[轮次表](epoch_gaps.csv) · [逐工况差值](condition_gaps.csv) · [分种子评分](seed_scores.csv) · [结论](README.md)
