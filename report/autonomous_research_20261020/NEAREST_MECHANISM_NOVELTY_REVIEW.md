# 近邻机制与新颖性边界核验

2026-10-21。只读论文/官方源码；电池数据文件读取、模型运行、fit及新增矩阵均为0。**“动态激励下的电压响应→退化表征→未来容量”，以及用早期参考解释后续演变，已有直接近邻，不能据此或FNN迁移宣称创新。** 当前有限H/IT/ITV资格试验仍可用于证伪条件增量，本审查不是将先进架构立项或宣布论文竞争力达标。

## 实际访问范围

Tao等，*Non-destructive degradation pattern decoupling for early battery trajectory prediction via physics-informed learning*，**EES 18:1544–1559，2025，DOI10.1039/d4ee03839h**。[作者大学正式出版记录](https://research.rug.nl/en/publications/non-destructive-degradation-pattern-decoupling-for-early-battery-/)

|材料|本次真实状态|
|---|---|
|[正式HTML](https://pubs.rsc.org/en/content/articlehtml/2025/ee/d4ee03839h)、[正式PDF](https://pubs.rsc.org/en/content/articlepdf/2025/ee/d4ee03839h)、大学库正式PDF|均403；检索能显示部分摘要/索引，不等于已取得正式全文。|
|[正式SI链接](https://www.rsc.org/suppdata/d4/ee/d4ee03839h/d4ee03839h1.pdf)|检索有索引，实际打开及直接获取404；不能称正式SI已精读。|
|[作者arXiv固定v1](https://arxiv.org/pdf/2406.00276v1)|取得112页，含预印本正文及SI；读pp.9–12、24–29、76、84–89、99、108–109相关方法与边界，渲染核验pp.24、89公式。**不是最终发表版**；[当前v2](https://arxiv.org/abs/2406.00276)已改为作者博士论文，不能混用为同一篇正式全文。|
|[官方模型仓库](https://github.com/terencetaothucb/Early-Battery-Degradation-Prediction-via-Chemical-Process-Inference/tree/64d97571237afd0cec7d65bc7d3973b8a3d9c536)|固定commit `64d97571237afd0cec7d65bc7d3973b8a3d9c536`；完整读README及5个.py，仅静态分析。|
|[官方特征仓库](https://github.com/terencetaothucb/TBSI-Sunwoda-Battery-Dataset/tree/074106b2cdd20567e446dd734970290403536b97)|固定commit `074106b2cdd20567e446dd734970290403536b97`；读README、Gen_Feature/LoadFeature/calculate_slopes/OutData四个.m，未获取或加载.mat、CSV、权重和原始数据。|

预印本PDF SHA256：`50db8a14345e126ca613671572de6e40dababda920fb3485042d0662800b9c6b`。访问回执、逐文件源码SHA及提取文本保存在独立文献缓存`literature/tao2025`。**正式最终版细节访问状态为LIMITED_ACCESS**，以下分别标明预印本与实际代码，不能将两者的差异补编成最终版事实。

## 已有机制究竟是什么

预印本pp.24–29的电化学出发点是

\[
|U_{actual}-U_{theoretical}^{*}|=\Delta E(SOC,SOH,T)+\eta(I,SOC,SOH,T).
\]

在固定九步充电中，以小/大电流阶段及切换瞬态构造热力学/动力学代理；早期九个截止电压与循环query预测42个特征，再以早期目标域变化率作温度迁移，递推未来特征并预测容量。不是直接恢复42个独立可观测的电化学真状态。[作者v1，式1、3、6、12–13](https://arxiv.org/pdf/2406.00276v1)

[官方特征代码](https://github.com/terencetaothucb/TBSI-Sunwoda-Battery-Dataset/blob/074106b2cdd20567e446dd734970290403536b97/Gen_Feature.m)明确包含阶段容量、梯度、弛豫和`ΔV/ΔI`等响应，而不只初始电压。模型代码的基本映射为`[U1..U9,cycle]→42`与`[T,U1..U9,cycle,42 features]→capacity`；实际MLP宽度为32/64/32。[网络定义](https://github.com/terencetaothucb/Early-Battery-Degradation-Prediction-via-Chemical-Process-Inference/blob/64d97571237afd0cec7d65bc7d3973b8a3d9c536/utils.py)

优势是激励阶段与特征定义明确，可追溯哪些响应被用于未来预测；风险是代理、受控协议和模型归因并非健康状态可识别性证明。例如v1 SI p.99按特征重要性与特征变化构造损失贡献，不是独立测得各机制容量损失的真值。[作者v1 SI Note8](https://arxiv.org/pdf/2406.00276v1)

## 信息预算及不能直接迁移的部分

|待核问题|已读证据与限制|
|---|---|
|是否必须半电池OCP？|**读取范围未见Che式半电池OCP作为网络输入/重构监督。** 理论OCV公式是特征解释依据，不能因出现OCV符号就断言需要半电池数据。源码输入/特征均来自完整电池电信号；不代表已认证最终版全部实验信息。|
|是否使用后侧完整诊断？|预印本设源域完整寿命数据、目标域早期特征及容量用于训练/适配，未来特征应预测后再进容量模型；不应说目标未来完整诊断在概念上必需。它也不等于给定完整容量历史后的RAW增量审计。[目标早期/源域全程训练边界](https://arxiv.org/pdf/2406.00276v1)|
|是否免费知道未来工况？|不逐点输入未来随机action，但固定九步激励、SOC/截止定义及温度验证域是任务条件；不能当作未知未来操作下的边际预测已获验证。[作者官方协议说明](https://github.com/terencetaothucb/TBSI-Sunwoda-Battery-Dataset/blob/074106b2cdd20567e446dd734970290403536b97/README.md)|
|倍率/SOH耦合？|v1 SI Table1写`C_RPT`随RPT后的容量更新；官方README另写1C=1.1A。两者保留为版本/协议语义差异，不能自行认证成同一规则。当前合同也不能将这个受控SOC步骤映射到任意存储区间。|
|真寿命归一化？|[loader](https://github.com/terencetaothucb/Early-Battery-Degradation-Prediction-via-Chemical-Process-Inference/blob/64d97571237afd0cec7d65bc7d3973b8a3d9c536/BattDataLoader.py)用`cyc×1299/1099`判200次边界；[特征脚本](https://github.com/terencetaothucb/TBSI-Sunwoda-Battery-Dataset/blob/074106b2cdd20567e446dd734970290403536b97/Gen_Feature.m)按温度写固定1300/1100/900长度。**不能据此断言逐电池真寿命归一化**；但未取得生成训练CSV的完整scaler链，不能认证这些尺度只来自source，或把已知全程长度带给我们的query。|

## 官方代码的具体复现风险

1. **严格前缀加工不同。** `Gen_Feature.m`第143–145行对整段特征作`movmean(...,20,1)`；其默认是居中窗口，会使用后侧循环。[MATLAB官方语义](https://www.mathworks.com/help/matlab/ref/movmean.html) 因而该现成产物不能直接作为本项目严格截止输入。v1式8的采样也覆盖`end+i`，所谓截止点需计入采样窗口末端，不能只取名义`end`。
2. **发布文件不是可直接串起的执行链。** loader返回4项、domain为11维，而`MyNetwork1`是10维；DomainAdaptModel却按5项解包；`MyNetwork3`的父类初始化写法也不一致。这里只报告静态矛盾，未替作者修补或运行。[loader](https://github.com/terencetaothucb/Early-Battery-Degradation-Prediction-via-Chemical-Process-Inference/blob/64d97571237afd0cec7d65bc7d3973b8a3d9c536/BattDataLoader.py)、[适配入口](https://github.com/terencetaothucb/Early-Battery-Degradation-Prediction-via-Chemical-Process-Inference/blob/64d97571237afd0cec7d65bc7d3973b8a3d9c536/DomainAdaptModel.py)、[网络定义](https://github.com/terencetaothucb/Early-Battery-Degradation-Prediction-via-Chemical-Process-Inference/blob/64d97571237afd0cec7d65bc7d3973b8a3d9c536/utils.py)
3. **选模/评估路径不能照搬。** ChemicalProcessModel用`test_loader`误差选checkpoint；独立DegradationTrajectoryModel测试时拼入实测feature，不能将该脚本自身误差视为仅早期信息的整寿命预测。DomainAdaptModel另有预测feature链，也有第139–168行遍历`test_loader`实测feature形成混合权重的路径，且存在上述接口矛盾，不能直接认证prefix-only执行。不能把不完整源码问题扩大为“原论文结论已被推翻”。[过程训练](https://github.com/terencetaothucb/Early-Battery-Degradation-Prediction-via-Chemical-Process-Inference/blob/64d97571237afd0cec7d65bc7d3973b8a3d9c536/ChemicalProcessModel.py)、[容量训练/测试](https://github.com/terencetaothucb/Early-Battery-Degradation-Prediction-via-Chemical-Process-Inference/blob/64d97571237afd0cec7d65bc7d3973b8a3d9c536/DegradationTrajectoryModel.py)

## 与当前路线的实质差别及判断

|路线|与该近邻的区别，及仍不能声称的内容|
|---|---|
|[Che2025](https://web.mit.edu/braatzgroup/Che_Joule_2025.pdf)，复用此前原文/官方代码精读|部分运行曲线→受半电池OCP/低率曲线监督的诊断状态→未来容量；Tao是受控激励特征、初始制造差异与温度迁移。不能把两者都误写成必须同一种半电池输入。|
|N36自身差分/早期参考条件化|自身早期RAW参考与当前差分是输入表示和交互假设；Tao已让早期参考电压条件化未来特征演变。仅“保留绝对参考、理解相同差分”不足以形成新颖性论证。旧L收益也不认证可部署因果信息。|
|前缀响应创新/FNN子算法|统计模型在已观测激励下预测本次响应，再反馈未解释部分，与Tao的手工阶段响应/初始参考不同；但条件响应建模、观测器与创新量均有先例，**这一实现差别尚不是足够的论文创新**。|
|当前H/IT/ITV有限资格|问题是给定已可得容量历史汇总及年龄/暴露/激励摘要后的预测增量；不是宣称首次使用电压预测未来，也不是完整条件健康识别。必须保留产品类型/批次/SOC窗口代理解释。|

**置信度：高**——宽泛组合已有先例，不能用它或FNN名称证明新颖；**中**——预印本与当前官方源码揭示了实质信息假设和迁移风险；**低/未认证**——正式最终版每项实现细节、严格前缀复现效果及本项目尚未得到的条件健康机制。本次不新增网络、修复性实验或训练矩阵。
