# QSR信息、比较与阶段准入合同

本文件在任何新QSR正式训练前固定。基点9dddcf66f0b3b4ea4cdc91ac685e20344eed4418；旧V1/V2报告、选择身份及V2未启动MATR记录不改。

## 信息与结构

只用前100条provided记录的双相VIQ、SOH、mask、本电池SOH100 anchor。标签/容量观测支持为原V1.1，原ISU G1/G2和MATR MG1/MG2、scaler、128 query、native转换均不变。不能据此重新认证仪器原始循环或唯一电化学隐状态。

A把M置零。B仅将预测时已知且原source-train标准化的计划字段送入新增query_projection；原V2 encoder、driver、旧context/head的M仍强制零。A/B注册同样的M输入列；A中相应列不活跃，不能把名义同参数量说成跨预算有效容量严格相同。每预算的FULL/PROJECTED/BYPASS注册结构、参数初值和训练协议完全相同。

固定epsilon=1e-6仅用于U正交分量的平滑范数sqrt(norm²+epsilon²)。C方向投影不加epsilon分母；maxabs缩放后使用严格投影，精确C=0独立处理，不对小而正C裁切。正C<=1e-6仅是工程描述桶，绝不作为预测或选模阈值。

FULL_CFIX只对选中的FULL权重关闭新增U项作冻结干预；不新增训练，不是重训的同容量/同活跃图因果对照。它不参与阶段准入或事后选择模型。CFIX的FULL/PROJECTED同权重数学/代码等价必须通过；真实训练后三臂各自权重不同，不要求它们的CFIX预测相同。

## 固定阶段与上限

- P1：A三臂×G1/G2×42/3407，必执行12次。
- P2：只有P1源验证准入通过，才执行B相同12次。
- P3：只按ISU相应预算的源验证强比较准入，A优先，否则B；一次只选一个预算的MATR三臂×MG1/MG2×两seed，最多12次，不扩成两个预算24次。

新神经正式训练最大36次。各阶段9600成功更新、含恢复最多9800物理计费更新，单模型最多800成功/1000尝试，每25成功更新验证、minimum200/patience6、AdamW3e-4、wd1e-4、batch32、clip1、原masked Query MSE、BF16训练及FP32 scan/未来算子/评估，TF32关闭。失败/废弃/恢复计入不可清空journal。真实数据调试优化0，不因测试结果延长训练、换rank/eps/basis/loss。

先完成所有获准阶段的source训练和source-validation选模，再统一新test评分。每阶段先封存完整终态，包括失败占位，封存后不恢复重训失败单元。阶段准入仅使用所需source-val原人口all风险，不使用CFIX干预、新test、B_joint更好子集或未来长度。

## P2预算B准入：逐字量化

在每split×seed内，先对实际协议组等权求native full/near MAE；跨seed再跨G等权风险，不集成预测。

FULL_A对PROJECTED_A及BYPASS_A的full均须：G1与G2方向正、各自至少3/4 split×seed方向正。FULL对PROJECTED还须总体相对改善>=2%且绝对改善>=0.0005。对两个control，两G的near恶化各不得超过5%。不额外增加CI排零、group多数或far门槛。

## P3 MATR准入：同预算的强参考

仅用已运行ISU预算的源验证组风险。每项比较均要求相对>=2%、绝对>=0.0005、两G方向正、至少3/4 split×seed方向正、先均两seed后的协议组出现改善比例>=0.60、两G near恶化<=5%；CI报告但不作门槛。

A参考族：PROJECTED_A、BYPASS_A、旧pooled MambaFlow_A、GRUFlow_A、Ridge_RAW_A、Ridge_S_A、V2 SSMCarry_A。B参考族：PROJECTED_B、BYPASS_B、旧pooled MambaFlow_B、GRUFlow_B、Ridge_RAW_B、Ridge_S_B。缺少任何预登记参考或支持不一致时拒绝准入，不删参考后继续。

旧Ridge源验证只复用已选中模型的真实group风险与系数身份，不重拟合、不重选、不伪造逐电池误差。其原selected scalar风险与V1重放逐项相同；paired group支持必须与NN相同。确定性Ridge只有一份身份，配对两seed不构成两个独立模型。

MATR若选A，复用V1同预算Ridge_RAW/S与旧MambaFlow_A；若选B，复用旧kernel eta0的L-FULL/L-SM，别名为Ridge_RAW/S_B，不重拟合。MATR没有已训练的旧MambaFlow_B或GRUFlow_B；旧Flow_A只能明确标为较低信息的context，不能冒充B同信息baseline。P3主结论仍须FULL胜PROJECTED、BYPASS及同预算两Ridge。

## 统一评分、证据与停止

主指标为native SOH MAE，附RMSE、bias、每G/seed/组、near/mid/far及固定B_joint、逐电池改善比例。CI为2000次source×G内配对协议组重采样，先平均同组seed风险；不包含重训不确定性，不把seed当独立电池。

正式效果按额外正交状态信息、显式SSM接口、同信息最强预测器三个层次分开。整个query族最多可直接看384个投影量，不是全部2048；FULL−PROJECTED新增直接初态通路是暂态，不保证持久远期或物理因果。

若QSR未满足，关闭本轮固定C到query C的架构假设，不自动加更多U、谱、rank或新骨干去反复优化已暴露测试。若满足，也仍需同合同现代强基线及未暴露验证后才讨论论文机制。所有旧负结果保留。
