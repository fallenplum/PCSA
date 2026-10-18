# 04 失败诊断与修订手册

规则：**现象不是根因；必须先拿到对应检查结果，再执行一项针对性改动。** 全部修订保留原版本，代码bug与科学改动分开。不因修订复原已失去的测试独立性。以下阈值仅为工程触发器，不作为性能/因果证明。

| ID | 失败现象 | 首先检查的证据 | 对应动作 | 边界/升级规则 |
|---|---|---|---|---|
| D01 | 改未来记录，SOH100变 | raw→prefix extractor依赖、source统计输入范围 | 先截原对象再处理；新C数据版本 | 不覆盖旧cache，不先宣判全部历史泄漏 |
| D02 | 表现突然远超所有历史 | target/anchor混用、future mask/EOL、全生命周期归一化、ID特征 | 做后缀干预和forward参数审计 | 数据版本改变不能与旧分数混排 |
| D03 | 差分RAW全零或严重量化 | 原始float32/64对旧float16，source分位差 | 从原提供记录重建FP32；保留原幅值 | FP16升FP32不恢复原信息，不能仅换dtype称修复 |
| D04 | 缺phase或all-masked NaN | valid来源、softmax有效行、NaN先清零 | 跳过空phase；全RAW缺失精确退回S | 不排除失败预测后再评分 |
| D05 | RPT/编号断裂当连续时间 | retained index/cycle_number/time三列 | 保留观测序号任务；必要时另立不规则时间版本 | 不补不存在循环、未知不当零时间 |
| D06 | 新旧标签/尾部不同 | 每点来源、nominal/DoD、末端筛选/外推规则 | 主C与legacy分表，所有主对照重训 | 不追求复原全部历史链才允许推进 |
| D07 | 质量权重无变化 | coverage分布、每个域all-one比例 | 去掉soft-quality，仅硬mask；H_ALIGN+warm仍可运行 | quality不适用，不是RAW研究不成立 |
| R01 | 16个region学成相同内容 | query attention相关、有效rank、patch覆盖 | source-only比较8/16region或小幅分散初始化；必要时单一coverage/diversity约束 | 防止为了“多样”强读噪声；多样性不是效用 |
| R02 | 区域跨cycle跳来跳去 | 相邻attention/中心描述、raw局部变化 | 对共享query加轻度位置先验或相邻一致性，保留允许真实转换的对照 | 不强制真实峰位不移动；新增loss单项登记 |
| R03 | learned alignment不如固定位置 | H_FIXED配对、读图是否输出常数、query/V梯度 | 可采用固定区域的简化候选，另保留新读区失败 | 不是因为“已有模块”而否决简化方案 |
| R04 | 完整融合比S差、R单独还不错 | R独训vsjoint辅助头，梯度relative update，ensemble表现 | 先30epoch预热再joint；核对辅助λ；仅确有欠优化再调分支lr | 不要求两路梯度相等或R必须优于S |
| R05 | R单独差但joint好 | 在给定S后的真实/错配/null比较 | 保留协同方案，减弱不必要R独立目标 | 独立分支失败不能作为协同否决门 |
| R06 | concat/ensemble等好或更好 | 同信息、相同训练预算和source权重选择 | 保留更简单融合；创新转向有效局部表示/训练规律 | 不能谎称条件attention必要 |
| R07 | 模型只认材料/域 | 条件已知子群、prefix I/Q分层、dataset预测可分性诊断 | 先给SOH同样合法条件控制；缩小claim；必要时source-held-domain稳健训练 | 不自动对所有域特征adversarial去除，可能删掉真正退化信息 |
| R08 | 打乱RAW与真实一样 | 真正打乱整条对应，保持phase及可比S，单例可置换比例 | 先检查干预有效支持；若重训仍同等好，停“个体对应”claim | 非显著不等价；不据小样本错配结果判RAW零信息 |
| O01 | 小source批训练loss不降 | query索引、z与real、anchor重复、detach、optimizer参数 | 修工程，再查LR/初始化，丢弃debug权重重训 | 不是立即换Mamba/xLSTM |
| O02 | loss下降但source-val不降 | 过拟合、输入维数、正则与数据量 | 降宽/层数、dropout0.1→0.2或适度WD，一次一项 | 容量对照和调参预算相同 |
| O03 | R支路gradient很小 | RMS/relative update而非单看norm、激活尺度、饱和 | 标准化、非零小初始化、去饱和gate、适量分支辅助 | 不强迫模型依赖无效RAW |
| O04 | 辅助loss改善，joint变差 | 主/辅梯度cosine与各loss消融 | λ_R .1→.01或0；若梯度冲突持久再试一种梯度协调 | 不同时上PCGrad/MCR/重采样；分类MCR不能直接复制为MSE概率解释 |
| O05 | 两seed一正一负 | 个体差、每域差、checkpoint位置、训练曲线 | 允许一次固定seed3407；不变超参 | 不反复找好seed；不宣称两seed SD稳定 |
| O06 | cap300未收敛 | source验证斜率、更新数、末端最优epoch | 对候选及最相关baseline共同扩到600的新预算版本 | 原300结果保留，不能在inner上二选一预算 |
| O07 | 首epoch巨大loss/NaN | 物理单位/normalizer、attn mask、exp/rate、gradscale | FP32禁TF32→检查分母→保护exp；超出范围报错 | 不直接裁剪输出掩盖错误 |
| E01 | 8GB OOM | activation而非仅参数、B×region×K、attention内存 | microbatch8/4+正确accum到32、checkpointing，先单run | 不减少候选样本或缩短目标而不给基线同合同 |
| E02 | Mamba/xLSTM kernel不能编译 | OS/torch/CUDA/Triton、官方small配置支持 | 隔离环境；同方程native/非fused验证；仍失败BLOCKED_IMPLEMENTATION | 不拿错误/欠训实现的低分否定论文；不自动下载7B权重 |
| P01 | 硬趋势使真实上升/转折丢失 | phase/目标来源、rise窗口、b达到界限比例 | 从硬单调转非增latent trend+bounded residual；对比direct | “回升”未认证时叫残差，不命名可逆机理 |
| P02 | trend与residual剧烈抵消 | D与b幅度、总误差、不同seed分解差 | 限残差幅度/容量；若仍不可识别只输出总轨迹或去趋势头 | 不把任意分解当SEI/LLI/LAM |
| P03 | ODE慢、NFE过高或solver敏感 | NFE、固定/半步长误差、梯度、rtol/atol | 标准化时间，固定RK4；仍不划算退回离散头 | 积分softplus不冒充Neural ODE；参数少不等于快 |
| P04 | ICA/DVA噪声大 | 原始V/Q单调片段、ΔV近0、真实坐标和滤波 | 本轮不用显式导数；后续仅可用片段附valid mask及无导数对照 | 当前归一化slot上不虚称物理ICA，平台区小ΔV不自动当坏数据 |
| G01 | source好而inner差 | source数据域、可见质量/工况范围、每个域误差 | 在source内做域留出选模；检查质量是否域代理；有限group稳健目标 | 不能直接用inner调LR、温度编码或mask权重 |
| G02 | 只有一个域大幅提升 | 等域效应分解、leave-one-domain-out诊断、负域 | 允许保留特定场景问题，但不得自动改主目标/删域 | 本轮保留K100主任务，SNL K25只是诊断 |
| G03 | 近端改善远期恶化/反之 | 相同时段相同支持群体、长度组成、bias | 主指标不变，分段报告；有证据才另试horizon-conditioned head/loss | 不因看到了远期正数就换主指标 |
| G04 | 细节/曲率更好但MAPE不变 | 代理是否对应真实任务、每电池水平偏移 | 代理降为辅助诊断；用主risk检验，不加更多平滑loss | SMHT已经显示行为改变不等于精度收益 |
| G05 | 有些模型少几条评分样本 | NaN/缺失skip、long-battery排除、loader drop_last | 固定共同cohort、全样本计入失败率；必要时判工程失败 | 不静默删失败case使分数变好 |
| G06 | CI很宽/均值接近0 | paired正确性、domain数、seed数、相关重复 | 写INCONCLUSIVE；按预定一次补seed或独立来源 | 不把不显著写等效，不以所有域必须赢作不合理门槛 |

## 修订纪律与动作权限

1. P0实现等价/数值修复：允许，修订有前后差分和回归测试，旧结果不覆盖。
2. 开inner之前的source开发：最多3个LR配置/模型家族；其他科学变动一次只改一个因素，登记具体问题、替代假设、同预算控制与训练次数。
3. 开inner之后：任何由结果启发的结构/超参改动标exploratory revision。至多两次有证据的科学修订；继续确认所用未评分来源必须独立说明，不能口头“重新封存”旧域。
4. 小效果可保留为方向性，好的简化版本可继续，不强迫full获胜；没有支持的模块删除。
5. 模型贡献、训练贡献、鲁棒性贡献分别成立；只在人工缺测上改善时只主张该场景，不说正常数据SOTA；正常分数更好但缺测失败时不主张可靠性。
6. 不自动停用户其他作业，不修改网络/代理/全局环境，不覆盖原数据。所有大文件下载进dataset，耗时/存储/权重备份状态据实报告。
