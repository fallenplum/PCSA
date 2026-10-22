# C-v1：给定容量历史后的RAW条件增量资格

2026-10-23，正式读取本阶段RAW/训练前登记。用户已授权自主研究、常规source预算及方法迁移；本阶段是新候选必须面对的信息与强函数控制，不是新网络贡献，不恢复observer或HCLD主候选的STOP。

## 已有证据与真正缺口

旧L的N36差分增量属于回顾性结果，上游SOH未来依赖风险不由共同输入抵消。C-v1已有576前缀/20固定干预的prefix-first验收和逐点trace，提供RAW、mask、覆盖与完整容量历史；本阶段复用这些数据，不嫁接旧L曲线，不重新清洗或认证仪器级血缘。C是max(Qd)/(prefix-static nominal×DoD)提供记录容量代理，不是统一标准RPT SOH、真实不可逆健康或认证EOL。

HCLD旧轮已经完成56个包含B_R/B_CAT/B_BMF的source fit及已暴露inner描述，其300epoch上限/MAPE选模与新强H/Ridge/直接函数的40epoch/MAE规则不同。不能将其抹去、称从未研究RAW、或只比较B_R与B_S（前者缺完整SOH历史）。本阶段补充与新强H控制同估计目标、同监督/预算的条件信息比较；不是重复旧HCLD模型或修复其quality gate。

最近observer两臂8fit虽主MAPE点改善0.034320pp，却仅2/4任务有利且近端恶化，按原门槛停止、条件8fit未启动。该决定保持。NCF ICLR2025新增原文/官方核心实现核查支持跨context向量场训练约束这一不同对象，但其环境/支持状态假设未验证，当前不启动NCF或新的状态模型。

## 冻结数据与范围

使用既有HCLD_C_V1四任务原train/val NPZ、scaler、manifest和PROVENANCE_MANIFEST；核原内容哈希及生成源码身份。不读取inner/outer数组，不改split、样本、标签、查询、原scaler或旧结果。当前曾阅读HCLD已发布报告中的历史inner聚合，不据此重新选模；所有开发暴露保留，新split也不能恢复盲态。

同源C RAW为[N,100,2,3,150]：charge/discharge分开，V/I/Q，电流原物理单位A，进入本阶段前已按C source-train phase/channel统计标准化。point_valid/observed显式保留支持，coverage为每phase的15个固定10点区间支持比例；区间是record-local time-resampling存储位置，不称相同SOC或相同物理状态。S100沿用原source标准化容量历史；anchor使用本电池encoded容量99，只加一次。nominal/DoD参与既有提供产品定义，但不新增为部署特征；没有T、体系、域身份、未来工况、寿命或未来长度输入。

## 四信息组与固定特征

所有组使用同批电池、相同C监督/mask及source-MAE选模：

- H：S100。
- HM：H加210维观测支持描述。
- HMR：HM加90维早期参考。
- HMRD：HMR加270维跨记录自身变化。

M210：coverage在100记录轴的全均值、最早5均值、末10均值、0..99记录序号OLS斜率，各30共120；早期reference point支持在每10点区间的比例30；当前点与reference都有效的可比较支持，在全100/末10记录的平均coverage各30共60。没有数值VIQ进入M。

R90：标准化RAW的最早五固定槽，先逐point带mask作25/75 winsorized均值，然后各phase/channel每10点作带mask均值。早期五槽全缺失的point设ref_valid=False，数值0，仅由M表达缺失；不向后找五个有效记录，不删电池。

D270：仅当前point和reference均有效处计算RAW−reference，再对每record/phase/channel的10点作masked mean得到90维；分别取全100有效record均值、末10有效record均值、以记录序号0..99对有效bin作OLS斜率。少于2个有效record的斜率0，全缺失均值0；缺失模式进入共同M。逐点参考先于patch汇总，不另称N36原R3复现。H/M/R/D均仅依赖100记录。

M只是事前定义的支持摘要，不是完整point/record mask，不能声称已经排除所有缺失模式、有效record数或采样协议解释。D按有效record等权，部分M按点coverage平均，其信息不完全等价。

原C scaler不改。对这批新派生特征，仅source-train计算每列均值/总体std；H仍使用原S数值（不再zscore），其余列按新派生统计标准化。source-train std≤1e-8的常数列丢弃，保留列清单/scaler在训练前锁定，不删行，不用val决定列。所有组从同一完整670维特征和同一source列统计取其子集。该步骤是派生特征归一化，不是替换原C RAW/容量scaler。

## 直接函数及容量控制

四组均用两层特征提取器Linear(d,w)→GELU→Linear(w,128)→GELU，再接共同Linear(128,128)输出固定queries，加anchor一次；w=round((93344−16640)/(d+129))。参数总数=w(d+129)+16640，目标93344，偏差≤0.5%；参数均实际计算，不用无效参数补数。维数/宽度不同，不能宣称effective capacity或整个初值逐位相同。相同seed的共同128→128头初值相同，各组初值/结构/真实梯度和参数数量单列。

此前同C的强H/Ridge/Transformer结果作为固定外部函数参照，不重训，不与旧L数值排名；选中Ridge的四task身份与source-MAE在执行前绑定。新H是约93k参数的真实强容量控制，不借旧29k BS的弱点解释RAW收益。即便HMRD较H有效，也不是架构创新证明。

## 预算与执行

四组×四原任务×seeds42/3407，共32次新source训练；不复用或隐藏旧32预算。全部32完成后才统一比较，inner/outer评估0，不自动追加种子、损失、窗口、冻结/联合微调或先进网络。

固定AdamW lr3e-4、weight_decay1e-4、batch32、CPU FP32 threads1、workers0、clip1、max40epoch、patience10。仅原128-query masked encoded-capacity MSE；query训练索引np.rint(linspace100..4999,128)，dense评分保持原FP32插值。选权重仅按source-validation等电池/域真实容量比例MAE严格下降，平局保留较早epoch。共同epoch数据顺序同seed。真实/人工调试optimizer更新0；合成前向/backward不算训练。

执行前冻结原文件/划分/scaler/trace哈希、派生feature/scaler/保留列、四组参数/初值/共同head哈希、完整32清单、代码/协议/合成验收与指标。每单元完成保存selected/last checkpoint、optimizer/RNG、历史、scaler、逐电池完整预测/标签/mask、哈希和独立构造恢复；随后推送公共聚合回执才继续。失败或推送阻止时保留本地、停止队列，不自动重训/换路径。

## 事前比较、判定与解释

固定HM−H为支持/协议描述增量；HMR−HM为数值参考增量；HMRD−HMR为给定参考后的跨记录变化增量；HMRD−H为整体RAW描述增量。收益均为control−candidate，先同电池、域、task、seed。报告主MAE、RMSE、MAPE、所有task/domain/seed/支持、τ50/100/200/400、近端100:150、逐电池比例、水平/残余及交叉项；不把seed或跨task重复当独立样本，不作CI。MAPE只补充，不因低容量分母改主指标。

只有全部达到以下资源门槛才将“动态RAW描述值得更高级机制”列为候选：HMRD相对新H和HMR的主MAE均改善≥3%；两seed方向均有利；至少3/4任务两seed均值有利；任一task相对两控制恶化≤5%；按同电池先平均seed后的等域/task改善比例≥0.55；τ50/100及近端MAE相对两控制的平均恶化均≤5%；并且总体主MAE优于原固定source选中H-Ridge。门槛不是显著性或论文充分标准。

所有总体3%/5%先逐电池→等域→等任务→等seed；最坏task的5%限制先平均两seed再按该task原等域风险计算；τ及近端5%限制使用各自共同支持、域/任务/两seed均值；逐seed只检查总体主MAE收益方向。无支持不能通过相应门槛。R/D派生归一化、列筛除和宽度不同仍可影响优化，结果只证明指定表示/函数类下的增量，不是纯信息定理。

若仅M有效，解释为支持/协议信息；若R有效而D未达到门槛，保留静态参考条件信息但不主张学习动态状态必要；若只均值改善、单域主导或近远冲突，则停止复杂化。负结果只限制本组派生特征、函数类与预算，不证明完整RAW无信息；正结果亦不证明LLI/LAM、因果解耦或跨体系通用状态。原始值的领域指纹、尺度和运行策略解释仍须后续匹配排除。

## 交付边界

本地私有.cache/autonomous_research_20261020/c_raw_information_v1保存全部制品；远端仅代码、协议、测试、锁、匿名聚合和不透明hash，不上传原始值、ID、标签、权重、scaler数值、凭证或私人绝对路径。source-validation已参与开发与选模，不称OOF或新泛化，旧STOP不改，outer继续封存。优势是补齐同C信息分解与强函数控制；风险是摘要损失、函数类/优化差异、有限源域及容量代理语义，当前不将其包装为投稿达标结果。
