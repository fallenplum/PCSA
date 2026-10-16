# 交给Codex的执行任务：PCSA N46 v0.1

你在用户本机的BatteryLife/PCSA环境实施本包设计。**先完整阅读 `N46_MODEL_AND_EXPERIMENT_SPEC.md`、`N46_DESIGN_v0.1.json` 和 `LITERATURE_CODE_AUDIT.md`，不要只根据本短任务自由发挥。**

## 目标

实现并受控检验一个固定主候选：SADT＋前缀预测响应识别的函数适配。主候选是P_FULL，不能看分数后将P_IID、C_RESP或某个seed改成主模型。不是完整NCF/DynaInfer/UniCA重现任务，不添加Mamba、ODE、MoE、未来教师或新工况。

## 工作区与安全

1. 定位 `fallenplum/PCSA` 实际本地clone和原BatteryLife数据。此前用户给过 `D:\develop\patchtst\BatteryLife`；不能假定当前缓存仍在旧绝对路径，必须查现有配置与迁移索引。
2. 检查工作树与用户未提交修改。默认以cleanup父提交 `462a4e153acab05b17b33b09c8a1cb8aeba6cf83` 新建 `codex/n46-prefix-response-function-adapter`；如果存在同名分支，先说明身份，不强推。
3. 只读旧数据、split、结果及源实现，不重置用户修改、不覆盖旧报告、不清理旧权重。训练所需小型selected/resume权重放gitignored目录，保留hash。不得把完整dataset、缓存或大权重推送。
4. 本包设计日期和内容不是已执行的预注册。训练前生成真正EXECUTION_LOCK：代码/递归依赖/Git父提交/dirty diff/设备/Python/PyTorch/CUDA/每份数据/split/scaler/query规则全部记录，提交并推送后核对remote HEAD。

## 文件布局建议

```text
src/models/n46_prefix_response/model.py
scripts/n46_common.py
scripts/run_n46.py
scripts/audit_n46.py
scripts/finalize_n46.py
scripts/verify_n46_delivery.py
configs/N46_EXECUTION_LOCK.json
results/n46/{stage}/{variant}/{task}/seed{seed}/...
report/n46/N46_MAIN_REPORT.md
```

`reference/`是本轮原创参考代码，不要修改旧N1文件。可移植到上述目录并补relative imports。若核心行为有变化，更新版本和锁，不能声称和本包v0.1完全相同。

## P0：实现、身份与数据合同

先运行本包20项合成测试。它们在提供方CPU环境通过，不代表本机GPU或真实core已通过。

随后完成真实小批P0：
- 使用原`N1HistoryQueryModel('N1-C0_DIRECT')`，4层128维8head；cycleencoder/head参数原样。
- 原baseline FP32前向与wrapper γ=0、同encoded anchor下结果一致。保留total/active/inactive参数明细。
- 正式target query位置与原`n6.QUERY_INDICES`、N32数据/评估路径核对，记录实际round/floor规则。若与说明推断不同，以原合法实现为基准并在锁中明确；不得静默改原评价。
- `encoded_soh_prefix`来自`soh_input`的未source-standardized encoded版本；`physical`含标准化SOH、CE/EE=0。两者不能互换。
- EOL、target与future mask不进入forward。first100之后的真实曲线不能进入任何context。
- cutoff50/75必须真截断后独立forward，验证改变后缀不会改变较短prefix的输出。支持回合临时eval/dropout-off、FP32但保留梯度；调用后恢复base各子模块状态。不能用torch.no_grad把辅助训练一并冻结。
- 所有归一化只拟合当前task的source-train；outer排除，inner不训练/选epoch；验证实际IDs。
- head初始γ=0，basis非零。第一步basis梯度零是预期，γ应可学习；γ移动后basis各活动参数须出现有限梯度。
- head loss不更新base，base loss不更新head；两个optimizer/clip分离。验证全局CUDA RNG不被新head构造改变。
- 共享锚点R包含第75圈跨回合负相关；掩码先取principal covariance，合法NaN失败、非法NaN先清零。
- support rank/有效维数必须报告。不得为了更大rank临时改支持点或隐藏维度。
- 同步测试原GPU AMP与FP32 loss/solver，不要求安装NCF、FE或UniCA整个依赖栈。
- 冒烟仅1–2 batch，用source训练数据，独立临时目录，标SMOKE_ONLY，不计正式fit。

P0任何数据泄漏/指标/身份故障未解决，不运行S。工程修复需要日志；若改变数学行为或参数，作为新版本提交，不覆盖旧锁。

## S：只运行规定首轮

8组×4task×seed2024，共32个核心fit。SOH-only MLP、FE四配置、Ridge四alpha按设计另计，最大52个神经fit＋16个Ridge拟合；完整六baseline的复用/重跑另行给预算，不凑成同一个完成率。

所有新神经模型最大300epoch、至少40、patience30、batch32、AdamW3e−4/1e−4，原masked query MSE，source-validation等域real-SOH future MAPE选模。新headFP32，base AMP需要P0通过。

B0原K100任务；B1与所有head组含0.1前缀预测辅助目标。C_POOL/C_RESP不得获得不同训练预算或省略与其他head组相同的base调用。P_ISO和P_SHUFFLE照设计实现，不自选更有利的错配。

最终选择同一epoch的base+head。保存全部训练history，不根据inner结果重选epoch、预算、α/λ/β、cutoff、rank。可同时保留40-budget source-val最优快照作为诊断，但主结果固定300/30。

## 状态与数据保存

每fit原子化写入：
- run_manifest：输入/配置/源码哈希、参数、初始化、角色IDs、开始结束、COMPLETED/FAILED；
- epoch_history：训练两类loss、val主指标、学习率、AMP scale、更新数；
- selected_state_sha、initial_state_sha、checkpoint路径；
- train_order_hashes、RNG/resume记录；
- source-validation及inner逐电池MAPE/MAE/RMSE/bias；
- 有效标签/支持点/分段电池数；
- context/rank/γ/correction诊断；
- 时间、峰值显存、实际epoch、40budget及触顶标记。

完整结果优先JSON/CSV再生成Markdown，不能手填主报告数字。禁止输出虚构SOTA、显著性或预期分数。不将重放当新fit，不将多个cutoff当新电池。

## S结束时必须停下汇报

按锁定gate计算，报告P_FULL相对B0/B1/C_POOL/C_RESP以及P_IID/P_ISO/P_SHUFFLE全部对照，包括负域与弱seed。即使P_FULL主均值较低，也不能跳过特异性控制。

默认到S结束即提交报告；C阶段需要用户审阅。若批准，7组×6task×3seed=126组合，其中28条复用S，98个新核心fit。当前任务**不自动运行最终outer/Na/Zn**。

每个完成阶段把代码、锁、轻量结果、失败回执、报告推送新分支，核对remote HEAD。本地权重保持gitignored但有SHA，不删除仍需复现的选中模型。

## 必须回答的结论问题

1. 增益是否超出额外前缀辅助训练？
2. 解析上下文是否优于同容量普通响应MLP？
3. 固定锚点相关结构是否超出IID FE？
4. 正确响应对应是否有独立收益？
5. 早期支持误差与未来主指标是否一致？
6. 哪些域/时段/电池受损，是否集中于病态支持或外推？
7. 相对强SOH-only、FE和完整BMF是否仍有价值？
8. 实际成本是否包含全部三次前缀forward？
9. 是否存在训练内/未知域响应分布差异？
10. 当前证据支持的是工程改进、特定机制，还是仍然不足？不得用命名替代判断。
