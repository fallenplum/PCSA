# P0 48维VIQ代理特征字典

## 固定选择与信息预算

**输入为冻结的前100条保留记录FP32 VIQ与point mask。每条记录输出48维，四组各6值与6个availability指示。全部量为B级观测代理。**

此48列是执行代理在用户完整阶段授权下自主固定的操作化选择。它们是原有VIQ与mask的确定性重表达，增加参数化和聚合路径。SOH、真实anchor、未来标签、未来有效长度、温度、化学体系、dataset ID、物理时间及额定容量输入为0。P3继续使用有效保留记录坐标进行探索。

记记录编号n为retained provided-record位置，p为存储相位0或1。每个相位只对mask为真的150格点子集计算。相位顺序与原缓存一致。只有存在对应合法支持的值才有availability=1，另列的coverage量始终可定义。

## 绝对摘要6列

| 值序号 | 名称 | 定义 | 原始单位 | 支持条件 |
|---:|---|---|---|---|
| 0 | Q_span_phase0_Ah | 相位0合法Q的max减min | Ah | 至少1个合法点 |
| 1 | Q_span_phase1_Ah | 相位1合法Q的max减min | Ah | 至少1个合法点 |
| 2 | V_median_phase0_V | 相位0合法V的中位数 | V | 至少1个合法点 |
| 3 | V_median_phase1_V | 相位1合法V的中位数 | V | 至少1个合法点 |
| 4 | abs_I_median_phase0_A | 相位0合法绝对电流的中位数 | A | 至少1个合法点 |
| 5 | abs_I_median_phase1_A | 相位1合法绝对电流的中位数 | A | 至少1个合法点 |

Q_span为已观测支持上的范围，存在gap时仍是整个合法点集合的极差。它不等同于完整相位容量或额定容量。V中位和绝对电流中位由当前采样及mask决定，不能等同于OCV或认证C-rate。

## 首个有效记录参考变化6列

对每一绝对列单独找到首个有支持的记录n0，基值为a[n0]。Q与绝对电流列使用s=max(abs(a[n0]),1e−8)，电压列使用s=1。各列的参考记录可能不同。

参考变化定义为(a[n]−a[n0])/s。Q和电流为无量纲，电压为V。当前记录有支持时availability=1，第一条有效记录的变化值为0且可用。未采用前20条或前5条平均，也没有借用N视图q_ref作为该组分母。

## 前一有效记录差分6列

每列将当前有支持记录n与该列前一个有支持记录m比较，输出(a[n]−a[m])/s。s与上述首个有效记录组相同。第一条有支持记录的差分值为0且availability=0。

m和n之间允许缺失记录，差分没有除以缺失槽数、record距离、dt或物理循环距离。本文称其为前一有效观测差分或innovation proxy。任何退化速率、物理时间导数或单位循环增量解释都需要另建合同。

## 观测质量6列

| 值序号 | 名称 | 定义 | 单位与availability |
|---:|---|---|---|
| 0 | valid_fraction_phase0 | 相位0合法格点数/150 | 比例，始终可定义 |
| 1 | valid_fraction_phase1 | 相位1合法格点数/150 | 比例，始终可定义 |
| 2 | nondecreasing_edge_fraction_phase0 | 相位0相邻格点均合法的边中，ΔQ≥−ε的比例 | 比例，至少1条合法相邻边 |
| 3 | nondecreasing_edge_fraction_phase1 | 相位1同定义 | 比例，至少1条合法相邻边 |
| 4 | adjacent_support_fraction_phase0 | 相位0相邻格点均合法的边数/149 | 比例，始终可定义 |
| 5 | adjacent_support_fraction_phase1 | 相位1同定义 | 比例，始终可定义 |

方向容差ε=max(1e−8 Ah,1e−6×当前相位Q_span)。这一容差是本轮特征定义，与旧Q审计的方向规则存在差异，不能直接把旧方向计数当作本特征的计数结果。nondecreasing比例包括容差内平台边，单凭该值不能认证充放电角色。

## 48列布局

| 全局列号 | 组别 | 内容 |
|---|---|---|
| 0–5 | absolute | 上述绝对6值 |
| 6–11 | absolute | 对应6个availability |
| 12–17 | reference_change | 首有效记录参考变化6值 |
| 18–23 | reference_change | 对应6个availability |
| 24–29 | innovation | 前一有效记录差分6值 |
| 30–35 | innovation | 对应6个availability |
| 36–41 | observation_quality | 上述质量6值 |
| 42–47 | observation_quality | 对应6个availability |

availability随输入点支持计算。缺失值输出0，availability保留0。质量coverage即使为0也是可定义的观测状态，因而对应availability为1。

## 标准化、前缀隔离与上游边界

每个任务只在对应source-train电池的100条允许记录上拟合24个value列的均值与总体标准差，且仅统计该列availability=1的位置。24个availability列保持0/1。训练无支持或标准差小于1e−8的value列在所有角色中置0。其他不可用值也置0。

source-only由数据准备调用处的训练ID子集约束。features.acceptance返回的source_only_scaler字段属于声明，真实角色隔离需结合调用者身份和执行锁核验。

每条记录的特征只依赖本记录及此前支持记录。K40/60/80截断后不使用后续记录计算该前缀特征。单条记录内允许使用完整合法phase点，因此这里的前缀隔离针对record轴。原N视图仍沿用原前20条q_ref与独立source参考scaler，不能与本特征的首有效记录参考混写。

处理后grid_time、duration和插值质量另有576块白名单cache，作为P0证据保留，本轮固定48维未使用这些time成员。这样可以继续完成B代理与effective-record P3，物理时间解释另行认证。

## 可支持与待验证的解释

可写的结论包括观测范围、幅值摘要、前缀变化、支持质量及其受控计算路径。若匹配实验出现稳定收益，可讨论这种确定性表示与条件化设计在当前VIQ-only任务中的增量。

真实SOC、ICA峰、DV峰、OCV、极化、电化学损伤量以及SEI/LLI/LAM均缺相应认证。预测增益、梯度关联或参数单调性本身无法完成这些物理身份的识别。近似当前前缀也不能唯一确定未知工况下的未来轨迹。
