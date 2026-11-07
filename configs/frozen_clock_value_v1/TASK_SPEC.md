# 冻结基座后的时钟增量验证 V1

本文件将用户2026-11-07在本会话直接授权的任务书转录为执行合同。基点为03fc37db2e92f2bbdbfdcc1cf0b20c9350fb1adb，分支为codex/frozen-clock-value-v1。授权16次新增训练，每次仅更新323个控制器参数，PM16的100525个参数和所有buffers冻结，始终eval。

## 研究问题

在8个既有认证原Linux PM16 source-selected所定义的固定状态轨迹上，检验前缀条件非线性时钟是否超过同容量恒定模式速率修正及原PM16。原端到端NC-COND目标MAPE9.213036%，PM16为9.160728%，不能由其相对弱控制收益推断主基线改善。冻结同时改变函数可行集合、优化条件、训练噪声及选模轨迹，本轮结果不能识别旧实验失败的唯一根因。

## 固定输入与信息

仅前100条VIQ和point mask。K100主任务，K40/60/80辅助。四个目标域为HUST、RWTH、ISU_ILCC、MATR，每折source为其余九个原来源。复用原电池、split、scaler、合法标签mask、128固定query及dense插值评分。禁止真实SOH/SOH100、温度、材料、工况、协议、dataset ID、真实寿命、未来有效长度作为部署输入。provided-record坐标保留其记录含义。保留phase mask使用静态容量阈值及目标域历史研发曝光的披露。

## 基座与控制器

每fold/seed用上一轮复用的原PM16 source-selected，严格核对SHA。原frontend/local/cycle projection/Mamba/norm/position/condition pool/state projection/generator/anchor/decoder全部冻结。禁止加载训练过的NC或MQ参数。optimizer只包含323个新参数，使用新的AdamW状态。模型总量100848，第一阶段PM16训练成本与新增适配成本分别登记。

控制器为Linear(16,16,bias)→GELU→Linear(16,3,bias)，末层权重与bias为0。初始化键pcsa_normalized_clock_flow_v1_controller，种子3407及2024。认证复用旧未训练NC-RATE控制器归档，两臂初值逐张量相同。RATE的P必须从认证未训练PM16产生，禁止使用selected速率重算。

FNC-CLOCK直接复用scripts/normalized_clock_flow/clock.py的parameters_from_raw和normalized_clock，所有16个模式共享标量T。gamma范围(-.75,3)，b范围(.05,4.9)，w范围(.05,2)，raw0对应gamma0、b1、w.25。tau=(query-K)/1000，T起点0且初速1。未来状态为mu+exp(-lambda*T)*(s-mu)，预测为固定anchor+D(z)-D(s)。原exp/expm1实现保留。

FNC-RATE保持T=tau，仅使用原固定P及exp((log4/3)*P*tanh(r))修正恒定模式速率，三个输出均须参与前向。两臂raw0均恢复PM16。新增可训练anchor或GLOBAL第三组不在本次预算内。

## 缓存与梯度

对每个PM16，source-train每电池K40/60/80/100只确定性eval编码一次，source-validation仅K100一次。FP32缓存state、condition、rate、mean、anchor，逐项绑定checkpoint/scaler/输入/cutoff身份。缓存不含未来标签，监督通过原文件独立读取。两臂使用同一缓存，validation不重复编码。target缓存与标签读取须在16个source选择及必要机制诊断封存后执行。

decoder权重冻结但其前向保留对z的梯度。anchor MSE计入原BOTH目标和日志，对新控制器梯度为0。起点与初始右导数保持不保证101–200整个窗口误差下降。若F为L-Lipschitz且abs(T'')≤M，则abs(F(T(tau))-F(tau))≤LM*tau²/2，其中样本级M=abs(gamma)/(4*w*(1+gamma*p0))。该局部变化界不保证预测准确率。固定时间变换保留原预测起点和渐近终点。

## 正式预算与选择

FNC-CLOCK、FNC-RATE各4折×2种子，共16次，每次4000成功更新，总上限64000。复用8个PM16，共24评价单元。AdamW lr3e-4，weight_decay.01，betas(.9,.999)，eps1e-8，无scheduler，FP32，effective batch32，microbatch8，controller全局clip1。保持原样本顺序与K40/60/80轮换，loss为K100 future MSE+anchor MSE+.25*(辅助future MSE+anchor MSE)，使用完整effective batch合法监督分母。每100成功更新source-val，延用原1500后reset与patience10，最早2500早停。

唯一选择变化为允许中性update0候选。指标仍为K100 source-validation full native point-weighted MAPE，1e-12内并列选更早者。update0最好不能提前取消登记训练，最终报告回退数量及真实修正数量。两臂选模规则完全相同。

## 验收与source诊断

正式训练前核验PM16参数与buffers哈希、仅323参数在optimizer、raw0恢复PM16、两臂初始相同、decoder对controller梯度通路、初步b/w梯度退化及之后激活、各cutoff anchor一致、无效/后续VIQ及禁用字段隔离、query排列和分批、原评分及缓存身份。有限验收通过后连续执行16次。

训练后source-val记录gamma/b/w、T、T/tau、T'、nonaffinity、梯度和激活。CLOCK仅登记IDENTITY与AFFINE两类冻结干预，k由同一原128已知query上的T拟合，不能使用标签、未来支持、真实寿命。RATE保留原输出与倍率诊断。target只统一原模型预测评分。

## 统计与判定

主比较RATE−CLOCK，实用比较PM16−CLOCK，正值有利CLOCK。先同电池双seed风险均值，再域内电池均值，最后四域等权。配对电池bootstrap10000次、seed20261107，区间条件于固定曝光域和已拟合实例。报告native MAE/RMSE、电池等权、每域每seed、六窗口、逐电池改善、近远共同队列、四次描述性删域、水平与去均值残余误差。

CLOCK仅赢RATE而未赢PM16时保留相对线索。两控制相近且均改善时更支持一般校正。CLOCK同时赢两个且seed/域/时距合理时才保留候选。仅source改善或多数update0时接受增量有限。本轮结束后不自动解冻、追加种子、调范围/网络/loss、恢复关闭支线或启动新轮。

## 保存与交付

私有保存原数据身份、完整checkpoint/optimizer/RNG、逐电池预测标签mask、学习clock、梯度记录、cache、scaler和独立重算。Git仅提交代码、任务/SPEC/锁、测试、脱敏认证/执行日志和聚合报告。保留真实失败与恢复事件。16次训练、全部登记评分、独立数组复算和报告推送完成才结束，或在明确无法安全修复的阻塞时交付真实失败报告。

## 代码与文献依据

复用原PM16及本基点normalized_clock_flow实现。冻结适配先例为Houlsby et al., ICML2019, Parameter-Efficient Transfer Learning for NLP，https://proceedings.mlr.press/v97/houlsby19a.html。连续Flow先例为Biloš et al., NeurIPS2021, Neural Flows，https://proceedings.neurips.cc/paper/2021/hash/b21f9f98829dea9a48fd8aaddc1f159d-Abstract.html。本轮任务不预设组合具有论文级原创性。
