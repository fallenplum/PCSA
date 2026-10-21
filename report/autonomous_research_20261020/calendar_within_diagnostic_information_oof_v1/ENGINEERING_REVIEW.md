# Source内部OOF信息审计：独立工程验收

2026-10-21。**当前所审runner接口和纯人工执行守卫通过；尚未运行真实prepare、source目标加载、正式模型拟合或评分。** 本报告只认证下述有界人工/静态范围，不认证候选信息收益、全流程真实执行、训练收敛、网络创新、在线可用性或电化学因果。不改变旧强基线STOP和sealed角色。

## 本审查者实际执行

实际命令（使用既有tslib解释器；路径仅以通用环境名说明，不公布私人绝对位置）：

```text
python -m pytest tests/test_calendar_within_information_execution.py -q --basetemp .cache/autonomous_research_20261020/calendar_within_information_execution_artificial
```

结果为**12 passed in 21.01s、exit0**，本suite只执行一次。stdout没有另存日志，原执行工具记录保留；basetemp保存的是人工文件，不称独立stdout日志。所有真实产品/模型/网络/Git入口用monkeypatch或fake替代；实际优化器构造设tripwire，真实fit/forward/optimizer更新/标签读取为0。

人工执行有4次fake fit接口调用、4次fake prediction接口调用、2次fake恢复接口及2次fake checkpoint写入；这些只产生自造NumPy网格和占位文件，不是研究参数估计、真实模型前向或真实checkpoint恢复。多次synthetic prepare和折内NumPy统计也不冒称真实prepare/scaler。没有重跑其它作者suite。

覆盖：

- 精确40单元：P0五折×6=30、条件P1五折×2=10，与data屏障清单一一对应。
- fake prepare只用120前缀、五个完整非held补集和初值签名；未调用TARGETS或模型fit；公开锁无人工UID值、LF明确。
- 显式PCSA repository/ref与祖先关系使用mock；公开blob按原字节检查，CRLF与LF不同即拒绝，不联网制造发布证据。
- 单元训练仅收到非held补集目标，持久化、checkpoint回调与保存状态恢复路径可对接；完整状态复核后返回不会再次fit，损坏工件不能静默复用。
- FAILED与中断目录不自动重跑；错误详情仅私有，公开保留错误类/消费；P1 gate为false时，在创建单元、读训练标签或fit之前停止。
- held目标访问被训练guard拒绝；实际神经初值状态与锁不符时，在保存最终模型和预测前拒绝；保存回执不能通过自行放宽restore tolerance绕过合同。
- phase完整预测按原固定held UID/fold/grid/anchor核对；30个P0人工grid覆盖全部120前缀，错误held UID拒绝；两臂100个epoch shuffle哈希不一致拒绝。
- 未有完整预测屏障或未通过发布检查时，最终评分目标API不被调用；不把这项负向守卫说成实际完整score端到端成功。

## 静态接口修正已纳入本次suite

root在真实执行前对齐了以下接口，之后本审查者才运行上述12项：epoch payload的`last_checkpoint`会持久化；fit后config初始化签名与执行锁核对，NN实际state hash及init/shuffle seed/维数/参数数另核；complete读取模型实际`shuffle_order_sha256`；receipt强制固定kind容差、同值/finite非负、fit_attempt=completed=1、作用域/retry计数0、CONSUMPTION一致，NN100epoch且0held/val选模。模型作者内部也核实际build状态与初始化info一致。

source data的fold/scaler、真实模型数值、评分公式各由其独立模块人工验收支撑；本suite不调用它们的真实fit路径。模型实际optimizer/RNG是否完整可加载、所有真实held网格及真实保存数组复算，必须等正式产物，不能由fake占位文件推出。

## 模块人工验收来源与边界

|模块|已报告实际人工消费|本审查者是否执行|
|---|---|---|
|data|完整14项PASS4.39s；scoring访问用途日志小修后2项相关PASS0.15s，12项deselected；累计16项case调用|是，先前data实现回合；没有重跑|
|models|作者向root报告9项人工验收通过；0真实fit/optimizer|否；本报告仅转述作者/root报告，不将其写成独立复跑|
|scorer|作者报告首轮9项PASS0.45s；必要P1强控/finite guard修正后仅2项相关PASS0.14s、8项deselected，最终独有10case、累计11项调用，未重跑完整10项；0真实评分/模型执行|否；只读最终guard/P1逻辑及作者报告，不将其写成独立复跑|
|execution|完整12项PASS21.01s，一次；0真实fit/optimizer/数据访问|是，本回合|

Data实际命令是`python -m pytest tests/test_calendar_within_information_data.py -q --basetemp .cache/autonomous_research_20261020/calendar_within_information_data_artificial`，相关命令增加`-k "training_labels or scoring_labels"`并使用`.cache/autonomous_research_20261020/calendar_within_information_target_log_artificial`。两轮stdout未另存日志，工具记录保留。人工data测试有NumPy折内stats计算，不能泛写“一切fit均0”；准确口径为真实source scaler、模型拟合和优化更新0。

Scorer作者报告的必要回归命令为：

```text
python -m pytest tests/test_score_calendar_within_information_oof.py -q -k "test_p1_requires_old_ridge_new_seed_and_risk_mean_not_any_winner or test_pure_gate_rejects_nonfinite_negative_risks" --basetemp .cache/autonomous_research_20261020/calendar_within_oof_scorer_gate_regression
```

该作者未另存pytest stdout日志，tool原始输出保留；本审查者没有执行此命令。我的execution12项发生在这次scorer小修之前，当时导入scorer为`a32cb5ad…`/test`5d997fdd…`快照；execution只测试评分入口屏障与发布guard，**没有调用内部gate或真实评分**，故不能将12项结果标成最终gate复跑。模型、data和runner在此修正中均未改变，本次未添加或重跑case。

我随后仅静态读取最终两处逻辑：生产与独立gate均拒绝None/非有限/负风险及不合法比例；near参考0时新值0才满足乘法不等式；P1同时保留旧Ridge、seed42和新seed3407配对门，并增加两seed风险均值配对门。严格胜四H控制要求针对seed42及风险均值HR，**不额外要求3407单seed胜四H控制**，与协议一致。未改变门值、训练或判定支持。

## 所审文件身份

以下是本次运行/静态读取的原字节SHA256，不把Git换行转换后blob或未来修订冒充同字节：

|文件|SHA256|
|---|---|
|runner|`39d6242adbfc9e20005c14cda8bfbb5ea4a878755404b4e5cda3a990b42dc10a`|
|execution tests|`940615339fb0cef0710f13d7e0e8f7880d16e4c121094ffecb1ebf356f7f09f8`|
|data|`d7443350a86533e2a2d1525ec09e6791e52e08740f90c653e9704faa0aa7ff31`|
|data tests|`6c5c1f206fd4957093674310ca2ddd7499b9d5b489d04cbf038855e59ca0145b`|
|models|`d9ead70ff55dbb9909d6e63e5b538f38ed326c7c949e26b7399b2560498c47e6`|
|model tests|`a3b5a6a9ff4f3c06385ad50553ca0b941fdc4ac9703a7238b3c3191e0b45468e`|
|scorer|`884b6eae91df5d4931cb5c4844a3d1bc7f7cfa1d2b1148172dea4288188d2277`|
|scorer tests|`6a0f9d74946dedab20938b9c096c48307f3b95a7a8452b0318504dd7f447f6fd`|
|本阶段PROTOCOL|`577ad7ae3b1a890f194ce1be0332112ae1f30f57eb4e3ebc0db343240ae4ad26`|

九份文件均LF原字节。本报告不代表模型/scorer作者的报告必然针对未来同名文件修订；正式锁必须绑定最终代码/测试/协议，变更后按影响范围再验收。

## 正式执行仍须核验

在正式prepare前先提交冻结文件；prepare 0TARGETS，全部120及无future前缀留存，fold/scaler/init身份固定；公锁推送核指定远端后才fit。P0全部30held预测/回执冻结并发布后才统一score；P0 gate失败则条件P1十次未启动、不伪报训练失败，也不扩响应/模型/种子。若进入P1，P0所有工件/评分仍须不变；P1新增10完成发布后评分。任何实际失败必须保存完整消费并停止，不能用人工fake PASS绕过。

正式结果还需实际消费/模型与optimizer-RNG/scaler工件hash、100epoch/同shuffle、原held完整7306grid及持久化恢复、唯一OOF覆盖、评分支持/独立math.fsum复算和出版隐私审查。既有source历史曝光未被新fold抹去；同条件source内部风险不等于封存测试、未知条件泛化或在线时钟认证。

优势是本轮固定的信息对照、静态折和失败守卫有具体可审工件；限制是fake不检验真实数值稳定性/成本，也不替代模型数值或最终预测验收。当前所核接口/守卫的置信度高；预测增量或机制价值尚无本轮证据。
