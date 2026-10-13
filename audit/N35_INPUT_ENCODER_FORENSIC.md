# N35 编码器逐算子审计

SADT shape trace：P0/SADT_SHAPE_TRACE.json。300→75→19→8；pool8/展平线性层仍保留粗位置，不是完全位置无关。

N33 depthwise kernel1 无跨圈混合；N35 kernel5/dilation1,2,4 感受野29圈，合成响应见 RECEPTIVE_FIELD_TEST.json。L8 用位置参数均值且读出逐 patch 非线性后取均值，消除隐式展平位置路径。

N34 F0 保留 SOH/normalized-coordinate，CF归零；F4 改写SOH prefix；F5替换主干为descriptor MLP；F3为全电池同一固定重排。不能把上述数字当严格特征因果证明。

本轮26主cell+6必要补充control在训练前锁定。F2/F8/部分替换结构缺少完全同构容量和输入控制，即使分数低也禁止晋级。F9 遇到同域同分割单例，标 BLOCKED_SINGLETON_DONOR，不借用别的分割 donor。

BatteryMFormer官方代码位于 ../third_party/BatteryMFormer/models/BatteryMFormer.py：SOCPatchEncoder 把[B,K,C,L]转[B*P,D,K]，真实Linear(K,ff)跨圈聚合，产生[B,P,D]；完整模型还包含aging_condition_embed、memory和decoder。RawShape/HMS/pretrained/PDET衍生实现改变head或引入checkpoint/metadata，因此本轮ADAPTED_NOT_FAITHFUL_REPRODUCTION，只借鉴合法patch跨圈思想。
