**HCR v1 P1：功能、源训练小样本与显存资格预登记**

P0源缓存mask已通过，原始前缀因果性仍未确立，本轮为L-retrospective。模型/损失纯合成与定向读取测试在进入本资格前完成；测试含backward但optimizer更新0。所有真实source训练调试和合成optimizer更新共用最多200次全局预算，不计正式fit，调试权重弃用。不得绕过该预算反复试跑。

本次唯一真实小样本为HUST任务原train名单在corpus顺序中的前4节，依次K=1/10/50/100。只加载这4节的存储前100圈VIQ、输入SOH、目标及mask，不加载任何当前任务val/outer数值、旧权重或预测；字节hash和身份元数据按P0链复核。旧stored标签mask是[100,end)，为复用原K1..100训练，须逐值核验这4节原目标前100与输入SOH完全一致、全部合法标签有限，否则停止，不修Y。后续正式运行还须对各fold全部source单独通过相同资格，不能由4节推广。

模型、所有健康坐标与损失的单位按用户公式；核心返回q1..qL，L_mid只用[:-1]，桥接无mid。桥接为anchor+.2×旧active encoded head，不加.8第二次。static第三个状态输入恒0，承认其部分参考权重不活跃，不声称有效容量完全相同。所有模型权重维持FP32，通过CUDA autocast FP16计算允许低精度的hidden；q、anchor、状态差、G计算和累加强制FP32，不把整个模型.half()当作已支持模式。

确定硬件设置仅依据显存和吞吐，不看val结果。使用query chunk1000、非重入checkpoint并保留dropout RNG；依次探测microbatch32/64/128/256，用同一固定4节小样本重复构造探测batch。探测仅forward/backward，不调用optimizer。保留每次实际时间、峰值allocated/reserved、OOM及有限性，所有成功候选中取最大且reserved≤4.5GiB的一个。随后五臂都使用这一microbatch做两步真实AdamW，核完整optimizer状态后的显存与梯度；若某臂失败不单独降配进入P2，应停止并提出统一配置。正式effective batch始终512，不以microbatch替换训练预算。

固定调试更新清单：A00/A10/A01/A11/A_native_anchor各2步，共10；A11另在同一固定4节batch继续32步过拟合检查，dropout关闭下比较初始/结束同batch总损失须下降；A11保存自己生成的完整checkpoint，在连续路径和恢复副本各执行一次相同后继更新，新增2步，比较模型/AdamW/scaler/RNG与预测。预计共44次optimizer step调用，额度200其余不自动花费。每次调用前记录attempt，真实optimizer.step执行后记录completed；AMP跳过、失败与未执行分别记录。任何更新前需新P1执行锁，失败留claim/日志，不自动从头重跑。

在两次更新各自backward/unscale之后、step之前检查q updater、有效state投影列、history encoder有有限且非零梯度，并记录随后的step是否真实完成；static恒零输入列不要求非零。此记录不是第2步更新后的另一次梯度重算。记录所有参数量和初始state hash，四核心臂相同；桥接共同history/fusion初值逐项相等。核心HCR每层anchor精确不变；桥接为旧一次性head，没有内部q_l边界，不能把其原head的历史位置输出套入HCR内部边界断言，历史位置也不参加future监督。native/encoded roundtrip误差<1e-6，真实首batch point reduction对照旧公式手算；人工1e-4更新的FP32保留已另有合成测试，GPU路径还检查q dtype。checkpoint资格仅限这个固定后继更新，不声称任意恢复都等价。

chunk vs unchunk仅要求eval数值一致；正式dropout=.2且同一chunk计划下，checkpoint开关的输出/梯度/RNG另做合成断言。相同训练配对共享初值、样本顺序、chunk顺序及随机种子；不宣称分块与旧未分块训练逐bit一致。本资格只证明可执行性，不报告泛化收益，不选择新损失/窗口/阈值，不触发任何outer评估。
