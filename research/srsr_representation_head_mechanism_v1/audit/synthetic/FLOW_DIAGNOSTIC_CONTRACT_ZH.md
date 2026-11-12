# 实验C的冻结Flow诊断合同

## 固定对象

使用原SR111-Flow的十折、31415／2024／1234三个种子，共30份source-selected checkpoint。保持原100,525参数、16维状态、K100输入、原始scaler、128个query与合法标签支持。源验证上下文保留evaluation fold与原始来源，重复出现的source电池继续按上下文计数。

`flow_state_capture.py`提供`capture_flow_cache(model, inputs, cutoff=100)`。模型须已认证并处于FP32 eval。inputs仅包含`raw`、`point_mask`和`reference`。函数不会读取未来标签、future mask、寿命或未来长度。调用方负责在整个单元前后验证checkpoint、参数和buffers的身份。

## 原计算的核对

原代码的时间坐标为`tau=(query_record−cutoff)/1000`。`Generator`输出`rate=softplus(raw_rate)+1e−4`和`mean=tanh(raw_mean)`。状态推进使用FP32的`exp(−rate*tau)*state + (−expm1(−rate*tau))*mean`。

最终修正先计算`decoder(future)−decoder(state)`，再与anchor相加。捕获工具保留该括号顺序，避免FP32结合次序改变原128个query。数组分析要求捕获query与原selected预测归档逐值完全相同，并重放原128节点dense插值。

固定诊断预测偏移为100、200、400、800、1200、2000、4000，分别对应记录200、300、500、900、1300、2100、4100。全部偏移在读取本轮结果前登记。原六评分窗口也同时保留。

## 私有缓存

捕获函数返回state、rate、mean、learned_anchor、decoder_initial_encoded、decoder_mean_encoded、asymptote_encoded、queries、probe_queries、probe_future_state及initial_output_derivative_encoded_per_tau。另含固定query_records、probe_records、cutoff与time_scale。

调用方保存前追加ids、domains、selected_checkpoint_sha256与scaler_sha256。监督继续由独立的原selected预测归档读取。逐电池缓存、标签、mask、身份和配对表均保留在私有输出。

初始输出斜率由冻结decoder对初态的梯度与`rate*(mean−state)`内积得到，换算至native SOH每provided record单位。该state-only autograd调用不会更新参数，也不向参数.grad累积梯度。

## 诊断量与支持

- 各固定偏移的λτ分布、exp(−λτ)均值及最大值、衰减因子不高于0.05的模式比例。
- 初态至趋近位置距离、实际FP32未来状态距离，以及FP64解析相对距离。初态已经等于mean时，相对距离记录缺失，绝对距离继续保留；定义该比值的种子数另列。
- 连续Flow读出相对其渐近读出的差。该渐近值由anchor与decoder(mean)计算，未使用真实终点。
- 原dense预测误差、预测累计下降量、真实累计下降量、下降量误差。下降量误差为预测下降量减真实下降量，正值表示累计下降过多。
- 原dense预测与固定时距连续Flow探针的差。连续探针只服务于机制诊断，主风险继续使用原dense预测。
- 各偏移分别记录future、anchor、两者配对支持数。真实下降量仅在有效anchor与对应未来真值均有支持时计算。

同电池时距配对固定为100对400、800、2000、4000。每项只在两处真值和anchor均合法的相同电池上比较。无支持的来源显式保留cells=0。全部原主评分电池仍保留在各自有支持的窗口中。

三种子先在同电池、同evaluation fold内平均已拟合风险，再形成来源内电池均值。来源、上下文与支持数保留。source上下文重叠，不将其包装成独立样本。该诊断不新增置信区间或结果驱动阈值。

## Source-first入口

`flow_rate_diagnostics.py`接受私有JSON manifest。每项包含model=`SR111-FLOW`、role=`source`或`target`、fold、seed、selected_checkpoint_sha256，以及cache与prediction两个path／sha256绑定。每种role须完整覆盖十折、三种子30项。

target入口在打开任何预测或标签数组前核验manifest顶层source_selection_seal的path与SHA。seal状态必须为`ALL360_SOURCE_FITS_AND_A_PROBES_SEALED`，target_used_for_selection必须为false。所有新的source训练及A读出封存后再统一运行target诊断。

CLI使用`--manifest`、`--role`、`--public-output`、`--private-output`四项。公开与私有输出须位于分离的目录。公开输出为`FLOW_FIXED_HORIZON_DOMAIN_PROFILE.csv`、`FLOW_WINDOW_DOMAIN_RISKS.csv`、`FLOW_SAME_CELL_HORIZON_PAIRS.csv`及`FLOW_DIAGNOSTIC_SUMMARY.json`。

## 优势与解释边界

优势在于同一固定模型可同时核对潜在推进、原dense误差与连续读出，且能区分起点误差和累计下降误差。工程核验覆盖原query、native单位、mask、checkpoint与scaler身份。

风险来自潜变量解释与有限未来支持。λ是模型潜在变化速率。潜状态接近mean并不自动推出SOH读出误差小，因此状态距离与实际解码差同时报告。decoder具有非线性，latent衰减因子不能直接用作输出饱和误差界。模型渐近读出与某个已观测未来真值之间的差，也不足以认证真实最终趋近SOH。

若ISU在相同电池的较近偏移已显示正的下降量误差，支持早期下降过多的描述。若晚期误差同时接近模型渐近读出，且模型渐近水平持续低于已观测真值，可保留模型趋近位置相关的错误线索。两者均属于冻结模型的对应关系诊断，无法单独证明唯一机制或化学因果。

## 有限工程QA

`test_flow_rate_diagnostics.py`仅使用合成数据。覆盖原FP32括号顺序、初始导数、潜状态距离、缺失anchor与未来支持、逐种子配对、checkpoint／query身份拒绝、target gate先于数组解码，以及完整30项source和30项target合成调用。没有访问真实电池数组或服务器，没有优化器更新。
