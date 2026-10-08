# M0 — Anchored Mamba2 Fair Revalidation

**DONE：P0通过，P1 16/16，P2 24/24（其中8个为本轮seed2024复用）；共32个正式fit。最终决策：`M0_MAMBA_PROMOTABLE_FOR_M1`。**

本轮三种子四配置：R0=1.713733%，R2=1.613208%，MAPE降低0.100525个百分点。
全部数字是 `source-validation development evidence`；outer target与Na/Zn未评估。M0筛选通过不等于论文创新或物理机制已证实。

## PLAN

核心问题：在相同前100循环信息、真实SOH100 anchor与原direct head下，替换history mixer是否有稳定开发收益。
统计视角审查配对与重复电池；模型视角审查官方residual carry、位置与容量；工程视角审查数值、环境、资源及续跑。
预算在P1前锁定：R0/R1/R2/R3四配置seed2024；通过后仅一款候选+R0补42/3407。每fit最多40epochs、patience10。
AdamW lr3e-4、wd1e-4、B32、clip1；训练AMP FP16且损失先转FP32；选择与所有推理评价FP32。没有预训练、restart、correction或额外变体。
R1：官方Mamba2 Block4，d128/state64/conv4/expand2/head64，无position；R2仅增加与R0同形状零初始化position；R3为训前无标签容量搜索的expand2/state128。

## EXECUTED

实际环境：WSL Ubuntu，Python3.12.3，torch2.8.0+cu126，mamba-ssm2.3.2.post1，RTX4060 Laptop8GiB，串行GPU。
实际pytest：23 PASS、0 FAIL、0 ERROR、0 SKIP。初始compiler/linker/header失败日志全部保留；gcc补装，头文件本地解包，没有升级torch或系统libc/Python。
全部fit实际训练epoch总数：1194；选模与保存resume所计训练循环wall总和：1207.76s。该值不含数据预处理、最终诊断与环境修复。
真实执行入口（当前解释器 `/home/polaris/.venvs/tirex2/bin/python`）：

```bash
python scripts/run_m0_anchored_mamba2.py --preflight
python scripts/run_m0_anchored_mamba2.py --stage p1 --resume
python scripts/run_m0_anchored_mamba2.py --stage p2 --resume
python scripts/audit_m0_anchored_mamba2.py --aggregate-only
python scripts/profile_m0_matched_inputs.py
python scripts/inspect_m0_hidden_representations.py
python scripts/describe_m0_evidence.py
python scripts/plot_m0_anchored_mamba2.py
python scripts/verify_m0_delivery.py
```

完成产物逐cell有COMPLETE、manifest、epoch history、per-battery CSV和selected权重SHA。本机权重保留，Git/ZIP只包含轻量证据。
完成后再次执行P1/P2 --resume，所有已完成fit证据字节未改变；R0 source小批次smoke及resume保持1epoch、SMOKE_ONLY且无COMPLETE。

## P1 全部模型与负结果

|模型|四配置MAPE %|R0−模型 pp|正向配置|最坏回退 pp|active参数|
|---|---:|---:|---:|---:|---:|
|R0|1.721240|—|—|—|690784|
|R1|1.619090|0.102150|4/4|0.000000|618640|
|R2|1.603352|0.117888|4/4|0.000000|631440|
|R3|1.681752|0.039488|3/4|0.101081|686736|

|模型|配置|MAPE %|gain pp|选中epoch|实际epoch|训练循环wall s|峰值allocated GiB|状态|
|---|---|---:|---:|---:|---:|---:|---:|---|
|R0|HUST|1.644874|+0.000000|38|40|35.42|0.177|COMPLETE|
|R0|ISU_ILCC|1.650899|+0.000000|37|40|34.18|0.198|COMPLETE|
|R0|RWTH|1.906404|+0.000000|40|40|34.89|0.207|COMPLETE|
|R0|MATR|1.682782|+0.000000|27|37|32.52|0.238|COMPLETE|
|R1|HUST|1.509832|+0.135042|30|40|57.07|0.417|COMPLETE|
|R1|ISU_ILCC|1.629150|+0.021749|24|34|33.07|0.187|COMPLETE|
|R1|RWTH|1.776277|+0.130126|28|38|39.11|0.218|COMPLETE|
|R1|MATR|1.561101|+0.121681|27|37|37.32|0.249|COMPLETE|
|R2|HUST|1.495660|+0.149215|32|40|41.44|0.186|COMPLETE|
|R2|ISU_ILCC|1.629328|+0.021571|24|34|32.86|0.194|COMPLETE|
|R2|RWTH|1.755080|+0.151324|28|38|39.69|0.226|COMPLETE|
|R2|MATR|1.533339|+0.149443|38|40|40.01|0.257|COMPLETE|
|R3|HUST|1.503275|+0.141599|37|40|72.28|0.441|COMPLETE|
|R3|ISU_ILCC|1.751980|-0.101081|7|17|17.65|0.212|COMPLETE|
|R3|RWTH|1.808022|+0.098382|37|40|42.63|0.244|COMPLETE|
|R3|MATR|1.663730|+0.019053|19|29|29.41|0.274|COMPLETE|

R3的ISU_ILCC回退0.101081pp。R2−R1的显式position对照仅seed2024：平均改善0.015739pp，3/4配置正向，ISU_ILCC轻微退步。没有对R1另做三种子确认，因此普遍独立位置增益仍为UNKNOWN。
R3 active686736与R0 690784相差0.586001%，符合≤5%；匹配后平均仍正向但比R1/R2弱，增大state没有一致收益。容量与状态配置仍混杂。
P1全部候选C1–C5通过；四配置平均增益最大的R2被锁定进入P2，选择使用开发validation，不是无偏测试。

## P2 三种子配对与预注册判定

先在(fold,battery_id)内平均seed误差，再域等权、配置等权；没有将重复电池或seed当独立样本。
|seed|配置|R0 MAPE %|R2 MAPE %|gain pp|
|---:|---|---:|---:|---:|
|2024|HUST|1.644874|1.495660|+0.149215|
|2024|ISU_ILCC|1.650899|1.629328|+0.021571|
|2024|RWTH|1.906404|1.755080|+0.151324|
|2024|MATR|1.682782|1.533339|+0.149443|
|42|HUST|1.635143|1.594841|+0.040302|
|42|ISU_ILCC|1.700476|1.579702|+0.120774|
|42|RWTH|1.998455|1.881220|+0.117234|
|42|MATR|1.614922|1.534955|+0.079967|
|3407|HUST|1.558069|1.527464|+0.030605|
|3407|ISU_ILCC|1.674477|1.557123|+0.117354|
|3407|RWTH|1.884000|1.708857|+0.175143|
|3407|MATR|1.614295|1.560922|+0.053373|

|聚合|R0−R2 pp|
|---|---:|
|seed 42 四配置|+0.089569|
|seed 2024 四配置|+0.117888|
|seed 3407 四配置|+0.094119|
|HUST 三种子|+0.073374|
|ISU_ILCC 三种子|+0.086567|
|MATR 三种子|+0.094261|
|RWTH 三种子|+0.147900|
|三种子四配置|+0.100525|

正向配对12/12；正向seed均值3/3；正向配置均值4/4；最坏配置平均回退0.000000pp。
原门槛未更改，最终为 **`M0_MAMBA_PROMOTABLE_FOR_M1`**。种子确认全部完成，没有因结果增加seed或调参。

## Horizon、源域风险与覆盖

四配置validation共有56节独立物理电池，191次配置内出现；这些出现次数不能作为独立n。
|指标|R0三种子宏平均|R2三种子宏平均|配置内电池支持次数（去除seed重复）|
|---|---:|---:|---:|
|mape_percent|1.713733|1.613208|191|
|mae|0.015088|0.014223|191|
|rmse|0.021376|0.020292|191|
|signed_bias|0.002965|0.003647|191|
|relative_bias_percent|0.392778|0.463204|191|
|tau50_mape_percent|0.556604|0.544328|191|
|tau100_mape_percent|0.713120|0.577798|187|
|tau200_mape_percent|1.181011|1.041849|168|
|h50_mape_percent|0.328482|0.351563|191|
|h100_mape_percent|0.508449|0.484629|191|
|h200_mape_percent|0.768713|0.711808|191|
|h400_mape_percent|1.245828|1.133960|191|
|long_mape_percent|3.044711|3.078373|122|

tau50/100/200沿用T1点定义index100+tau（物理循环101+tau）；h50/100/200/400是从index100开始的累计未来区间，long为未来>400。
负结果：R2最早50-cycle累计窗口MAPE比R0高0.023081pp，available long-horizon高0.033662pp；signed/relative bias亦增加。整体MAPE改善不能解释为所有预测时段都改善。
缺失点严格mask排除；long只覆盖仍有有效标签的电池，覆盖数与有效点数见M0_VALIDATION_SUPPORT_AUDIT，不可把其差值直接当等样本寿命效应。
全部per-source-domain MAPE、MAE、RMSE、bias与horizon见M0_DOMAIN_METRIC_SUPPLEMENT.csv。下面是在每电池先平均三seed后的source-domain风险分布，std是域间描述标准差，不是估计误差。

|配置|模型|source-domain risk std %|max MAPE %|最大风险source域|
|---|---|---:|---:|---|
|HUST|R0|0.677560|2.479283|MATR|
|HUST|R2|0.681137|2.529967|MATR|
|ISU_ILCC|R0|0.706046|2.554310|SNL|
|ISU_ILCC|R2|0.680841|2.266548|MATR|
|RWTH|R0|0.650549|2.642294|MATR|
|RWTH|R2|0.645627|2.571017|MATR|
|MATR|R0|0.655356|2.577167|HUST|
|MATR|R2|0.710086|2.693236|HUST|

## 实测时间、吞吐与显存

逐字节相同合成输入、同设备、FP32、K100、B1/16/32：每模型每配置5次预热与30次同步计时，分别记录128-query forward与含插值的5000点完整轨迹。
下面为seed2024四配置的中位profile；推理吞吐取各profile的中位数，均非新机器性能保证。训练epoch中位数排除首epoch；内存峰值仍包含首epoch/JIT。
|模型|稳态训练epoch s|loader s|forward/backward s|B1完整轨迹 ms|B16 ms|B32 ms|B32 batteries/s|训练峰值allocated/reserved GiB|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|R0|0.3949|0.1252|0.2297|2.326|2.708|4.636|6903.4|0.238/0.594|
|R1|0.5631|0.1261|0.3915|5.076|5.591|6.798|4707.2|0.417/0.594|
|R2|0.5570|0.1255|0.3921|4.915|5.567|6.949|4604.8|0.257/0.600|
|R3|0.5477|0.1234|0.3834|4.775|6.118|6.853|4669.8|0.441/0.607|

训练循环wall含每epoch验证/选模与resume保存，但不含数据预处理、模型构造和最终诊断/计时。早停epoch不同，所以不能只比较wall而忽略实际训练步数。
原per-cell runtime_profile仅相同shape、随机值随训练RNG不同，保留原证据；严谨同输入比较使用M0_MATCHED_INPUT_RUNTIME_PROFILE。缓存reserved与首fit JIT影响峰值，不能声称纯模型显存因果优势。
K100下本机Mamba没有仅凭O(K)就能推定的速度优势；结论应按实际表格读取。三张独立图与SVG/PDF/PNG、source CSV、QA位于report/figures/m0_anchored_mamba2。

## 前缀、顺序与表示诊断

|模型|扰动|MAPE %|相对FULL变化 pp|
|---|---|---:|---:|
|R0|FIRST_25|2.536166|+0.822433|
|R0|FIRST_50|2.155254|+0.441521|
|R0|FULL_100|1.713733|+0.000000|
|R0|LAST_25|2.661721|+0.947988|
|R0|LAST_50|2.239547|+0.525813|
|R0|REVERSE_CONTENT|1.710730|-0.003003|
|R0|SHUFFLE_CONTENT|1.710621|-0.003112|
|R2|FIRST_25|2.759808|+1.146600|
|R2|FIRST_50|2.213828|+0.600621|
|R2|FULL_100|1.613208|+0.000000|
|R2|LAST_25|2.803055|+1.189847|
|R2|LAST_50|2.266273|+0.653065|
|R2|REVERSE_CONTENT|1.612911|-0.000296|
|R2|SHUFFLE_CONTENT|1.612610|-0.000598|

FIRST/LAST仅将标准化history evidence在原slots置零，保持100个位置slot/mask和原SOH100 anchor，不是K25/K50任务；reverse/shuffle仅重排content。
R2三种子逆序与打乱宏平均变化分别仅−0.000296与−0.000598pp，而FIRST_25/LAST_25遮挡分别增加1.146600/1.189847pp。当前没有观察到强顺序依赖的宏平均证据。该结论只针对这些扰动；个体误差可能抵消，置零亦存在分布变化，不能证明完全不利用顺序。
原始per-domain前缀最近20点斜率与绝对MAE的Pearson关联见M0_STATE_FAILURE_DIAGNOSTICS，n<5不计算；无pooled p值、因果推断或调参。
selected state另记录每电池history RMS、128维pooled L2、相邻token差、各官方Block residual/branch范数。Mamba与Transformer branch定义不同，不能直接比较范数作机制归因。
**独特退化条件化状态更新失败模式：NOT_ESTABLISHED。** 这些诊断可生成假设，但没有干预selective-update机制、物理state真值或独立确认，尚不足以支持DC-Mamba机制设计。

## 强锚定R0与历史N3R归因

R0的当前原N1模型图、query、共享初始化与前向exact replay已通过P0；没有完整复现旧T1 selected checkpoint/精确数值，因旧权重未保存且运行时记录不完整。
HUST/2024正式复现probe为1.644874359%，旧T1为1.687502513%，偏差−0.042628154pp；旧数值保留，所有主对比使用本轮同runner重训R0。
float32 loss reduction规则与共享训练RNG记录是明确可查差别；环境变化是可能因素，无法确定各因素贡献。
旧N3R absolute坐标的失败没有在本轮强锚点比较中重现为候选平均劣势；但未在当前环境配对重跑absolute与anchor两坐标，**坐标因果贡献与优化随机性贡献仍为UNKNOWN**。
禁止混用旧N3 H0=1.827311%、N4R restart或N13 correction作为本轮主基线。

## 优势

输入、encoder/head初始化、fold统计、训练顺序、优化与选模配对；官方Mamba2严格依赖；训前无标签容量搜索；真实32fit与每文件hash、权重身份、三种子及负结果齐备。

## 劣势（风险）

开发validation反复使用并负责选模；四配置共享电池；三seed只是优化稳定性检查。R2位置对照未单独多seed，R3容量/状态混杂，旧R0不能精确checkpoint复现，资源为单设备顺序测量。没有显著性或新域泛化证明。

## 泄漏边界

canonical corpus/splits只读且SHA与P0一致，统计仅source-train。NPZ完整列临时解压后立即只复制source索引，test不进入统计/Dataset/评价/绘图，不加载EOL，不写fold cache。
全部图仅source-validation；target-test与Na/Zn未运行。合成sentinel和padding测试不读取实际outer标签。main、旧codex配置与结果未修改。

## DONE 与交付证据

P0日志与XML：audit/M0_TEST_RESULTS；P0锁：M0_PROTOCOL_AUDIT；数据：M0_DATA_LINEAGE；公平：M0_PAIRING_AUDIT；完整32fit/权重：M0_FINAL_ARTIFACT_AUDIT。
P1_GATE/P2_GATE/final_decision/M0_COMPLETION是程序生成的门槛与完成证据；续跑/冒烟/覆盖/同输入速度/hidden诊断均有独立审计。
全部正式fit执行源码commit为ca8de0290770587d5aa0880126558da5d74a8c61；后续仅诊断和交付。复现依赖与权重边界见docs/M0_REPRODUCTION_README.md。

## 不能主张的结论

不主张Mamba普遍更优、容量因果解释成立、学习了SEI/LLI/LAM/knee、DC-Mamba已有创新性或新的outer LODO已完成。

## 下一阶段 Go/No-Go

性能筛选结论为`M0_MAMBA_PROMOTABLE_FOR_M1`；按原门槛解释，不用速度或显存代替准确率。
若PROMOTABLE，可保留R2作为下一阶段比较候选；机制结论仍NOT_ESTABLISHED，先预注册可证伪的状态更新假设与控制，不直接堆复杂架构。本轮不启动M1。
置信度：对本机已完成训练、hash核验和开发集描述结果为高；跨域泛化为低；坐标因果分解与退化状态机制为UNKNOWN。评级依据是实际证据覆盖范围，不给没有统计依据的概率。

## 拓展思考 / 你可能想知道

换history backbone可获得开发收益，但这与科研创新是两个证据问题。下一步需要明确Mamba特有、可被反例推翻的假设，而不是将本轮筛选收益直接包装为退化机制。
官方参考：[Mamba2 implementation](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)；实际安装源码SHA见P0与manifest。
