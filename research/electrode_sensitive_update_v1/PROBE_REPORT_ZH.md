# 电极配平与敏感度写入：受控仿真 P0

**本轮建立了可执行的配平和信息写入检验，但尚未证明完整 Fisher 写入优于强收缩控制，也没有建立真实 VIQ 的电极状态辨识能力。** 数学与数组验收通过。完整 Fisher 在本次合成序列中优于直接更新、逐坐标 Fisher 和固定同谱旋转；按独立合成校准集选择的统一收缩系数，平均表现略好于完整 Fisher。这项反例必须保留。

## 数据与身份

复用认证的 `ELECTRODE_REFERENCE.npz`，SHA256 为 `e8e3c7b7a3bfa5089c0a595764c8b77dfe0cf75f87625d680cd91467f7a49be6`。原文件位于私有 `.cache/shared_degradation_state_v1/electrode_observability_v1/`，未修改。使用已导出的 Mohtat2020 正负极 OCP 表，经 PCHIP 插值；不重新调用 PyBaMM，不搜索材料库。

旧探测为同一 SPMe 参数集的 0、4、12 圈三个仿真快照，每快照对应 0.35C、0.55C、0.8C 三种放电电流，共九条曲线。主要使用原求解器 dense 点，通过绝对 Ah 插值到共同支持，不外插。窄窗为 `[0.06711409240961075,1.0604026317596436]` Ah；宽窗为 `[0.06711409240961075,1.9999999999999167]` Ah。每窗201点评分。

**旧九条探测的正负极容量均恒定：** `Cp=5.79569201239544 Ah`、`Cn=5.9732625214546005 Ah`，因此不能拿它们验证 LAM 识别。活性颗粒锂库存对应电量约为5.02194、4.43044、3.82855 Ah。后述两类 LAM 只在明确合成且真值已知的独立控制中验证。

## 配平及有限拟合

状态顺序为 `Cp,Cn,L`，规范化坐标为 `z=log(state/young_state)/0.1`。放电正号下：

\[
\theta_n=a-q/C_n,\quad
\theta_p=(L-C_na+q)/C_p,\quad
U=U_p(\theta_p)-U_n(\theta_n).
\]

带载观测为

\[
V=U+b-I R_0-I R_p(1-e^{-t/\tau}),
\qquad \tau=21.275848605129585\text{ s}.
\]

起点 `a`、电压偏移 `b`、`R0/Rp` 为 nuisance；bulk 条件不使用响应两项。两窗各做三个年龄的 bulk 拟合，及每年龄三次“另外两个电流拟合、第三个电流评分”，共24个有限小拟合。所有拟合只从年轻参照单起点开始，最多600个 SciPy `nfev`，未用已知老化参数初始化或救援。

| 窗口/条件 | 拟合数 | 评分电压平均 RMSE，mV | Cp/Cn/L 平均绝对相对误差，% | 收敛数 |
|---|---:|---:|---|---:|
| 窄窗 bulk | 3 | 1.782 | 4.17 / 2.37 / 18.03 | 2 |
| 宽窗 bulk | 3 | 3.582 | 6.97 / 5.19 / 20.65 | 2 |
| 窄窗带载留一电流 | 9 | 2.273 | 12.61 / 8.11 / 18.78 | 5 |
| 宽窗带载留一电流 | 9 | 4.022 | 9.42 / 7.65 / 23.45 | 7 |

这些数值**不支持当前单起点估计器已经可靠恢复物理状态**。24个拟合中8个未在预算内收敛，全部保留。用已知模拟器状态直接做同表前向时，bulk RMSE仅0.009–0.013 mV。因此电压差距不能归咎于表与配平不闭合；它包含优化失败、起点/偏移补偿、观测条件和模型简化的影响，当前不能将其唯一归因于不可辨识性。

[逐拟合结果](../../results/electrode_sensitive_update_v1/SIMULATOR_FITS.csv) · [已知状态前向核对](../../results/electrode_sensitive_update_v1/KNOWN_HEALTH_FORWARD_CLOSURE.csv)

## Nuisance 投影后的 Fisher

对状态和 nuisance 分别求电压 Jacobian，用 nuisance 的列空间正交投影得到剩余状态敏感度 `J_perp`。固定使用

\[
F=J_\perp^\top J_\perp/(n\,0.010^2),
\qquad G=F(F+I)^{-1}.
\]

有效点数取平均，噪声下界10 mV，不把更多重复点自动当作无限强信息。报告完整3×3矩阵、特征值、nuisance rank和保留敏感度比例。真值处窄窗最弱写入特征值可低至 `1.70e-11`；宽窗所检查条件中的最小值约 `3.01e-4`。这说明不同方向的有效观测程度差异明显，不能只凭某一列 Jacobian 大就说该参数可单独估准。宽窗也不能保证本轮单起点优化器得到更优参数。

验收：解析与有限差分 Jacobian 最大差 `5.89e-10 V`；活性颗粒 Li 摩尔数与 Ah 库存换算差 `1.72e-10 Ah`；全部九条探测的配平 stoichiometry 最大差 `2.04e-14`。

[完整矩阵与谱](../../results/electrode_sensitive_update_v1/PROJECTED_FISHER.csv) · [验收回执](ACCEPTANCE.json)

## 具有明确 LLI/LAM 真值的序列

同一 OCP 表分别合成单独 LLI、LAMn、LAMp 和混合变化；每条24记录，另有起点、电压偏移和响应扰动以及10 mV独立测量噪声。两种覆盖为仅窄窗，以及每第三条可见宽窗。每条观测由同一个有限逆拟合器提出候选 `z_obs`，所有更新控制复用完全相同的候选和 Fisher：

\[
z_k=z_{k-1}+G_k(z_{obs,k}-z_{k-1}).
\]

控制为单位直接更新、完整F、对角F、固定正交旋转后的完整F，以及统一 `alpha I`。固定旋转保留门控算子的谱、迹与矩阵范数；**不保证每条实际创新向量的更新范数相同**，不能称逐步实际位移严格匹配。它不是同容量学习门控，不能替代后续神经模型的可学习门控对照。

全局 alpha 只在独立合成校准噪声上，从预先登记的七项固定值中选择，选中0.05；随后才生成评价噪声，未按评价结果再选。八个评价条件的参数相对误差先各自取三状态/24记录 RMSE，再对条件等权：

| 更新方式 | 平均参数相对 RMSE，% |
|---|---:|
| Direct | 12.8249 |
| FullF | 3.6841 |
| DiagF | 5.3964 |
| RotatedF | 5.4247 |
| GlobalShrink，alpha=0.05 | **3.6035** |

FullF 比 Direct 好8/8，比 DiagF 好7/8，比固定同谱旋转好8/8；但只比 GlobalShrink 好3/8。窄窗 LAMn 是 DiagF 优于 FullF 的反例。FullF 对 GlobalShrink 的正向条件为窄窗 LLI、交替覆盖 LAMp、交替覆盖混合，不能挑出它们代表普遍结果。384个候选拟合中67个未收敛，结果照实保留；该候选生成器的可靠性是后续研究限制。

同谱旋转的数值谱误差小于 `1.0e-15`。本轮说明方向结构可能有作用，同时表明通用平滑就能解释相当部分收益。单套校准/评价噪声和同模型合成不能证明独立物理验证或下游 SOH 预测收益。

[逐场景结果](../../results/electrode_sensitive_update_v1/SYNTHETIC_UPDATE_METRICS.csv) · [统一均值](../../results/electrode_sensitive_update_v1/SYNTHETIC_EVALUATION_MEAN.csv) · [alpha 校准](../../results/electrode_sensitive_update_v1/SYNTHETIC_ALPHA_CALIBRATION.csv) · [候选状态及F](../../results/electrode_sensitive_update_v1/SYNTHETIC_CANDIDATES.csv)

## 工程失败、修订与成本

第一次运行完成24个旧探测拟合后，在第11个合成校准拟合停止：罚项优化器给出 `theta_p=9.9101e-7`，比表下界 `1e-6` 小约 `8.99e-9`。此时未生成评价噪声。原协议、原代码私有副本与失败记录均保留。

唯一修订是数值可行性处理：最终 stoichiometry 越界不超过 `1e-7` 时，在参数空间投影到同一个 OCP 支持；更大越界仍拒绝。窗口、噪声、状态尺度、更新公式、对照和超参数集合不变。不进行 OCP 外插。成功整批中92个合成候选和5个旧探测拟合触发该处理，最大预测改变量不足 `0.00010 mV`，每项幅度均在表中保留。

最终完整运行53.25秒。含第一次失败及一次定位重放，总计454次非神经拟合尝试，SciPy计数56,247次 `nfev`；该计数不含所有数值 Jacobian 内部残差调用。失败运行未单独完整计时，不能将53.25秒当作全部尝试的总成本。神经训练0、真实未来目标标签读取0、原始工件修改0。

[第一次失败](ATTEMPT1_FAILURE.json) · [原协议](ATTEMPT1_PROTOCOL.json) · [当前协议](PROTOCOL.json) · [完整回执](EXECUTION_RECEIPT.json) · [尝试明细](../../results/electrode_sensitive_update_v1/EXECUTION_ATTEMPTS.csv) · [无新增拟合复核](READBACK_VALIDATION.json)

执行命令（工作目录为 `_shared_degradation_state_v1`）：

```powershell
python -m scripts.electrode_sensitive_update.probe
```

## 可以与不能得出的结论

优势：具有真实模拟器内部量、固定 OCP 和明确电荷守恒；可以把观测信息方向、一般收缩和错误方向控制分开检查。局限：旧探测不含 LAM 变化，逆拟合尚不稳定，同一生成模型合成有利于该模型，且没有真实材料 OCP 及电极级标签。

可以写：该配平实现数值闭合，窗口改变 nuisance 投影后的敏感度，完整方向矩阵在本次合成设置中优于对角和固定旋转控制。不能写：已经从真实十域 VIQ 唯一反解 LLI/LAM、FullF 优于强通用收缩、已改进 Mamba/SOH 长期预测或具有物理因果保证。

已有真实前缀的独立审计在其明确双负载匹配合同下为0/576，并非说所有电极建模都不可能，但不能把本轮受控多负载的可辨识性直接移植过去。本轮只完成仿真 P0，未自动启动其他神经训练。
