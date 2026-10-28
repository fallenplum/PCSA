# 有效 VIQ 信息归因与同特征强基线：完整研究报告


**主模型比较：Summary-MLP-AM - Ridge-A+M；状态：DOES_NOT_EXCEED_SAME_FEATURE_RIDGE。**

**主要研究决定：**同特征小型 MLP 未达到超越 Ridge 的预定资源门槛。保留同信息 Ridge 为最低强基线，不自动加宽、加深或增加训练预算；利用本轮完整通道/时间对照登记具体表示问题，不能据此关闭全部跨工况研究。

本轮连续完成冻结工件复用、16 个 Ridge 特征对照、8 个 Summary-MLP 配置、全部选择封存与统一开发留出评分。实际执行与失败状态以下表为准，未完成单元不能从配对中删除。

## 研究范围与保持项


只复用 ISU_ILCC 的 142 块电池、52 个作者 G、43 个倍率 pair，以及已冻结 G1/G2；两份 test 共 57 块电池、18 个不相交 pair，训练集重叠。没有随机 R 新训练、G3、额外 seed、D/H、标签或损失变更。

输入是 provided cycles 1–100 的 SOH/VIQ/共同观测支持；不是 first 100 physical cycles 的认证。M 仅为预测时已知的充电倍率、放电倍率。N/S 保留共同 mask/coverage，不能叫严格 SOH-only。目标是 V1.1 有观测支持的现有容量保持率轨迹，不能视为每块电池完整认证 EOL。

历史开发 test 已经暴露；本轮不是新独立确认或盲测，不是跨来源验证，也不能全部称为严格组合泛化。原协议包含训练范围内新数值；逐维范围覆盖不保证联合密集支持。

## 固定特征与表示边界


公共 S 为 520 维，RAW 摘要 F 为 [4 cycle blocks,2 phases,3 channels,15 bins] 共 360 维，M 为 2 维；Summary-MLP 使用与 Ridge-A+M 相同字段顺序 S+F+M，共 882 维。NM 仅将 360 个 RAW 数值槽全部置零，其他输入不变。

四段固定为 1–25、26–50、51–75、76–100；每 phase 的 150 个重采样位置分成 15 个 bin。这些是存储/重采样索引，不宣称真实 SOC 或电化学阶段对齐。EARLY/LATE 只限制 VIQ，仍使用 SOH_1:100 与 SOH100 anchor，不能解释成只观察前 25 圈。

I/V/Q/VQ/EARLY/LATE/ENDS 直接选择原 train 尺度列；MEAN 从列标准化前四段摘要按有效点数加权，再只用当前 G 的 train 支持 cell 拟合 90 列尺度。MEAN 同时改变维数和正则化条件，不是严格容量匹配的因果消融。

Summary-MLP 固定 882→64→64→128，GELU、dropout=0.1，输出层 W/b 零初始化，最后只加一次本电池 anchor；无 clipping、ensemble、单调投影或 test 校准。与原大网络的比较同时改变了表示和容量，不能单凭胜负归因其中一个因素。

## 正式执行与恢复账本


冻结新增 16 个 Ridge grid（每个九个 alpha）和 8 个神经配置。神经终态计数：{"COMPLETE": 8}。

| 有效成功 | 物理成功 | 物理尝试 | AMP跳步 | 未决/作废 | 实际计费 | 有效上限 | 含恢复硬上限 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3325 | 3325 | 3325 | 0 | 0 | 3325 | 6400 | 6600 |


按成功更新数每 25 步验证，minimum_updates=200、patience=6、每轨迹≤800；源验证选 full group-macro native MAE。真实数据调试更新为 0。工程恢复不清零账本，不增加模型或超参数。

| G | 模型 | seed | 状态 | 成功更新 | 尝试 | AMP | best step | 完整遍历 | 停止原因 | late best |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | Summary-MLP-NM | 42 | COMPLETE | 275 | 275 | 0 | 125 | 68 | EARLY_STOPPING | 否 |
| G1 | Summary-MLP-AM | 42 | COMPLETE | 800 | 800 | 0 | 800 | 200 | MAX_SUCCESSFUL_UPDATES | 是 |
| G1 | Summary-MLP-NM | 3407 | COMPLETE | 200 | 200 | 0 | 25 | 50 | EARLY_STOPPING | 否 |
| G1 | Summary-MLP-AM | 3407 | COMPLETE | 200 | 200 | 0 | 25 | 50 | EARLY_STOPPING | 否 |
| G2 | Summary-MLP-NM | 42 | COMPLETE | 675 | 675 | 0 | 525 | 168 | EARLY_STOPPING | 否 |
| G2 | Summary-MLP-AM | 42 | COMPLETE | 425 | 425 | 0 | 275 | 106 | EARLY_STOPPING | 否 |
| G2 | Summary-MLP-NM | 3407 | COMPLETE | 450 | 450 | 0 | 300 | 112 | EARLY_STOPPING | 否 |
| G2 | Summary-MLP-AM | 3407 | COMPLETE | 300 | 300 | 0 | 150 | 75 | EARLY_STOPPING | 否 |


Ridge 按原九个 alpha、FP64、不惩罚截距逐 query 求解；仅以各自 val 的 full group-macro MAE 选 alpha，1e-12 内取较大 alpha；零监督 query 返回零残差。旧 B0/Bfull 不重新拟合、不用 test 重选 alpha。

| G | 特征组 | 状态 | alpha | 候选数 | 维数 | 系数身份 |
| --- | --- | --- | --- | --- | --- | --- |
| G1 | Ridge-I | COMPLETE | 10 | 9 | 642 | e4dd6e9cc2b1fac8b1c19e6a14cdb964d72c197549104f6eb3cf2d5979e43a9e |
| G1 | Ridge-V | COMPLETE | 10 | 9 | 642 | 1f5c5ce9577a0987b60346bdafd9b4f0cc5fdbd8a9d8a65ddeb0ebcae10fab24 |
| G1 | Ridge-Q | COMPLETE | 10 | 9 | 642 | a90e6fcb9161b48984b9e25ab1d3cdb7d63929b46c265d76afd93a3274ed6239 |
| G1 | Ridge-VQ | COMPLETE | 10 | 9 | 762 | ab2930ab965082bda4380109e4fb3a8350b2c6bc0c8aa63550b2d608b9c44bbb |
| G1 | Ridge-EARLY | COMPLETE | 10 | 9 | 612 | aa4e4d7ce3e87128b5a439456abe756fd4500a978b9bea05774110bf0f4af08c |
| G1 | Ridge-LATE | COMPLETE | 10 | 9 | 612 | bccf9f1171add694579880da6eb1c071aedfeb7193c939a495ed4f6671e0e471 |
| G1 | Ridge-ENDS | COMPLETE | 10 | 9 | 702 | ade41ee61f99a82f6f9642374e22f742559ca9196ff1fbc650d53f403a2806b1 |
| G1 | Ridge-MEAN | COMPLETE | 10 | 9 | 612 | 212ac6cc74bf5d25ba86b6894492932e84582f998fc1fb373d6f438675549c1f |
| G2 | Ridge-I | COMPLETE | 100 | 9 | 642 | 79c7e1f619bda7636dab4debbae2685eed15ebfa7073215db7c0a58632140b99 |
| G2 | Ridge-V | COMPLETE | 1000 | 9 | 642 | a3cce967dd8395a79f5e3c12fa2a447dbed26636c177de13821c3395a9d23cd0 |
| G2 | Ridge-Q | COMPLETE | 100 | 9 | 642 | 8095c98ee1f4f02b0a247d844baa690f72f6e321385e3e4c888163bb73f7f48f |
| G2 | Ridge-VQ | COMPLETE | 100 | 9 | 762 | 23a698a18e263780d6c28f0319be27a91f306d1cb1bb1a1077c2bd3c11c34950 |
| G2 | Ridge-EARLY | COMPLETE | 100 | 9 | 612 | 2d77360f0297fb49a7b97ab9c2abe8bbd468ff7146e1dd7ff29bcd339e91fbeb |
| G2 | Ridge-LATE | COMPLETE | 100 | 9 | 612 | 16ab575821cf9ce8e9a5b701ca387115386d1e09b8853bf7a964d1db6ce2d77b |
| G2 | Ridge-ENDS | COMPLETE | 100 | 9 | 702 | 8fa55495d6d823c24faee770b538e888579dc2af5482aea77a6f0af8ff4e31aa |
| G2 | Ridge-MEAN | COMPLETE | 100 | 9 | 612 | d5638242f7b98025fd155079fd81dc68a405ae6fb24102a4bcd969609bea8074 |


## 全程与近远端结果


误差单位为 native 容量保持率；0.0005 对应 0.05 个百分比点。聚合为 cell 内有效点→pair 内 cell→来源→G→seed 风险等权，不先平均预测。Ridge 没有训练 seed，复用到两神经 seed 的配对不构成两个独立 Ridge 样本。RMSE/bias 先在 cell 计算再按相同层级聚合。

| G | 模型 | group MAE | cell MAE | RMSE | bias | cell | pair | point | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | A | 0.019655744 | 0.01804073 | 0.02398611 | 0.0037324612 | 29 | 9 | 22248 | COMPLETE |
| G1 | A+M | 0.0183967 | 0.016524993 | 0.022700622 | 0.0061075772 | 29 | 9 | 22248 | COMPLETE |
| G1 | Anchor | 0.071458177 | 0.064420928 | 0.08314349 | 0.069293997 | 29 | 9 | 22248 | COMPLETE |
| G1 | N | 0.030096235 | 0.025868772 | 0.03897511 | 0.012169107 | 29 | 9 | 22248 | COMPLETE |
| G1 | N+M | 0.030093438 | 0.025866949 | 0.038969593 | 0.012132174 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-A | 0.018062177 | 0.017161055 | 0.022275663 | 0.0024942275 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-A+M | 0.018072587 | 0.017188484 | 0.022288306 | 0.0023748558 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-EARLY | 0.018499042 | 0.018480603 | 0.022901313 | 0.0019739129 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-ENDS | 0.019301846 | 0.019005763 | 0.023737115 | 0.0027152691 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-I | 0.022170328 | 0.019657493 | 0.027580612 | 0.0040440806 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-LATE | 0.019583299 | 0.019521253 | 0.023959105 | 0.0015183684 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-MEAN | 0.019147884 | 0.019132783 | 0.023467389 | 0.0017083694 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-Q | 0.019806915 | 0.019832964 | 0.023780555 | 0.0028246965 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-S | 0.031349693 | 0.027078114 | 0.039990199 | 0.015992799 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-S+M | 0.031348757 | 0.027077152 | 0.039988105 | 0.015990524 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-V | 0.019877973 | 0.020344064 | 0.023688158 | -0.00024252879 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-VQ | 0.019858743 | 0.019876038 | 0.023719619 | 0.0025203739 | 29 | 9 | 22248 | COMPLETE |
| G1 | Summary-MLP-AM | 9.353741 | 8.707468 | 10.911702 | -8.519254 | 29 | 9 | 22248 | COMPLETE |
| G1 | Summary-MLP-NM | 4.5172178 | 4.2043296 | 5.2533809 | -2.0733309 | 29 | 9 | 22248 | COMPLETE |
| G2 | A | 0.029295741 | 0.027423587 | 0.033535371 | -0.0050606333 | 28 | 9 | 21235 | COMPLETE |
| G2 | A+M | 0.03010093 | 0.028128244 | 0.034494643 | -0.0073998095 | 28 | 9 | 21235 | COMPLETE |
| G2 | Anchor | 0.07022658 | 0.070140403 | 0.083600065 | 0.066466485 | 28 | 9 | 21235 | COMPLETE |
| G2 | N | 0.037377126 | 0.035385648 | 0.043391875 | -0.00390553 | 28 | 9 | 21235 | COMPLETE |
| G2 | N+M | 0.040616963 | 0.038191203 | 0.046966771 | -0.00098108881 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-A | 0.024649941 | 0.024074359 | 0.028452453 | 7.3602313e-05 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-A+M | 0.024635489 | 0.024069242 | 0.02843828 | 9.7357062e-06 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-EARLY | 0.026739189 | 0.02598569 | 0.031048166 | 0.0020924344 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-ENDS | 0.025621576 | 0.024967093 | 0.029669099 | 0.0009822822 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-I | 0.027577068 | 0.027329845 | 0.032720454 | 0.0051816202 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-LATE | 0.026547483 | 0.025727674 | 0.03088595 | 0.0019757502 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-MEAN | 0.026613552 | 0.025831577 | 0.030928321 | 0.0018753905 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-Q | 0.025303999 | 0.024703928 | 0.029284559 | 0.00012508302 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-S | 0.038271933 | 0.036916374 | 0.045277068 | 0.015850047 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-S+M | 0.03672148 | 0.035869948 | 0.043238595 | 0.017460799 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-V | 0.033957697 | 0.031993552 | 0.040024185 | 0.0069931113 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-VQ | 0.025614312 | 0.024823158 | 0.029377732 | -0.00048410383 | 28 | 9 | 21235 | COMPLETE |
| G2 | Summary-MLP-AM | 10.788208 | 13.859536 | 13.326001 | -8.5350703 | 28 | 9 | 21235 | COMPLETE |
| G2 | Summary-MLP-NM | 11.515558 | 14.793723 | 14.032092 | -11.341338 | 28 | 9 | 21235 | COMPLETE |


| G | 模型 | 队列 | 窗口 | MAE | cell | pair | point | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | A | B_joint | far | 0.025464694 | 21 | 9 | 12499 | COMPLETE |
| G1 | A | B_joint | full | 0.021668505 | 21 | 9 | 20274 | COMPLETE |
| G1 | A | B_joint | mid | 0.020610617 | 21 | 9 | 5840 | COMPLETE |
| G1 | A | B_joint | near | 0.011641224 | 21 | 9 | 1935 | COMPLETE |
| G1 | A | all | far | 0.025464694 | 21 | 9 | 12499 | COMPLETE |
| G1 | A | all | full | 0.019655744 | 29 | 9 | 22248 | COMPLETE |
| G1 | A | all | mid | 0.01960072 | 29 | 9 | 7088 | COMPLETE |
| G1 | A | all | near | 0.011378445 | 29 | 9 | 2661 | COMPLETE |
| G1 | A+M | B_joint | far | 0.025280897 | 21 | 9 | 12499 | COMPLETE |
| G1 | A+M | B_joint | full | 0.019369329 | 21 | 9 | 20274 | COMPLETE |
| G1 | A+M | B_joint | mid | 0.018168439 | 21 | 9 | 5840 | COMPLETE |
| G1 | A+M | B_joint | near | 0.0096038043 | 21 | 9 | 1935 | COMPLETE |
| G1 | A+M | all | far | 0.025280897 | 21 | 9 | 12499 | COMPLETE |
| G1 | A+M | all | full | 0.0183967 | 29 | 9 | 22248 | COMPLETE |
| G1 | A+M | all | mid | 0.018735568 | 29 | 9 | 7088 | COMPLETE |
| G1 | A+M | all | near | 0.0098516931 | 29 | 9 | 2661 | COMPLETE |
| G1 | Anchor | B_joint | far | 0.12750252 | 21 | 9 | 12499 | COMPLETE |
| G1 | Anchor | B_joint | full | 0.075422423 | 21 | 9 | 20274 | COMPLETE |
| G1 | Anchor | B_joint | mid | 0.063032622 | 21 | 9 | 5840 | COMPLETE |
| G1 | Anchor | B_joint | near | 0.016528441 | 21 | 9 | 1935 | COMPLETE |
| G1 | Anchor | all | far | 0.12750252 | 21 | 9 | 12499 | COMPLETE |
| G1 | Anchor | all | full | 0.071458177 | 29 | 9 | 22248 | COMPLETE |
| G1 | Anchor | all | mid | 0.065383882 | 29 | 9 | 7088 | COMPLETE |
| G1 | Anchor | all | near | 0.017890693 | 29 | 9 | 2661 | COMPLETE |
| G1 | N | B_joint | far | 0.059063099 | 21 | 9 | 12499 | COMPLETE |
| G1 | N | B_joint | full | 0.031619299 | 21 | 9 | 20274 | COMPLETE |
| G1 | N | B_joint | mid | 0.02916561 | 21 | 9 | 5840 | COMPLETE |
| G1 | N | B_joint | near | 0.011840436 | 21 | 9 | 1935 | COMPLETE |
| G1 | N | all | far | 0.059063099 | 21 | 9 | 12499 | COMPLETE |
| G1 | N | all | full | 0.030096235 | 29 | 9 | 22248 | COMPLETE |
| G1 | N | all | mid | 0.030973172 | 29 | 9 | 7088 | COMPLETE |
| G1 | N | all | near | 0.011860111 | 29 | 9 | 2661 | COMPLETE |
| G1 | N+M | B_joint | far | 0.059032265 | 21 | 9 | 12499 | COMPLETE |
| G1 | N+M | B_joint | full | 0.031622274 | 21 | 9 | 20274 | COMPLETE |
| G1 | N+M | B_joint | mid | 0.029166132 | 21 | 9 | 5840 | COMPLETE |
| G1 | N+M | B_joint | near | 0.01188525 | 21 | 9 | 1935 | COMPLETE |
| G1 | N+M | all | far | 0.059032265 | 21 | 9 | 12499 | COMPLETE |
| G1 | N+M | all | full | 0.030093438 | 29 | 9 | 22248 | COMPLETE |
| G1 | N+M | all | mid | 0.030970016 | 29 | 9 | 7088 | COMPLETE |
| G1 | N+M | all | near | 0.011890307 | 29 | 9 | 2661 | COMPLETE |
| G1 | Ridge-A | B_joint | far | 0.023047738 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-A | B_joint | full | 0.019982655 | 21 | 9 | 20274 | COMPLETE |
| G1 | Ridge-A | B_joint | mid | 0.02145369 | 21 | 9 | 5840 | COMPLETE |
| G1 | Ridge-A | B_joint | near | 0.00965326 | 21 | 9 | 1935 | COMPLETE |
| G1 | Ridge-A | all | far | 0.023047738 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-A | all | full | 0.018062177 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-A | all | mid | 0.020730356 | 29 | 9 | 7088 | COMPLETE |
| G1 | Ridge-A | all | near | 0.0094538939 | 29 | 9 | 2661 | COMPLETE |
| G1 | Ridge-A+M | B_joint | far | 0.023062442 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-A+M | B_joint | full | 0.01998378 | 21 | 9 | 20274 | COMPLETE |
| G1 | Ridge-A+M | B_joint | mid | 0.021509023 | 21 | 9 | 5840 | COMPLETE |
| G1 | Ridge-A+M | B_joint | near | 0.0096291629 | 21 | 9 | 1935 | COMPLETE |
| G1 | Ridge-A+M | all | far | 0.023062442 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-A+M | all | full | 0.018072587 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-A+M | all | mid | 0.020797891 | 29 | 9 | 7088 | COMPLETE |
| G1 | Ridge-A+M | all | near | 0.0094401371 | 29 | 9 | 2661 | COMPLETE |
| G1 | Ridge-EARLY | B_joint | far | 0.023224578 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-EARLY | B_joint | full | 0.019910043 | 21 | 9 | 20274 | COMPLETE |
| G1 | Ridge-EARLY | B_joint | mid | 0.019203264 | 21 | 9 | 5840 | COMPLETE |
| G1 | Ridge-EARLY | B_joint | near | 0.009957413 | 21 | 9 | 1935 | COMPLETE |
| G1 | Ridge-EARLY | all | far | 0.023224578 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-EARLY | all | full | 0.018499042 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-EARLY | all | mid | 0.019229675 | 29 | 9 | 7088 | COMPLETE |
| G1 | Ridge-EARLY | all | near | 0.010014801 | 29 | 9 | 2661 | COMPLETE |
| G1 | Ridge-ENDS | B_joint | far | 0.024325146 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-ENDS | B_joint | full | 0.020621474 | 21 | 9 | 20274 | COMPLETE |
| G1 | Ridge-ENDS | B_joint | mid | 0.019069395 | 21 | 9 | 5840 | COMPLETE |
| G1 | Ridge-ENDS | B_joint | near | 0.010080796 | 21 | 9 | 1935 | COMPLETE |
| G1 | Ridge-ENDS | all | far | 0.024325146 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-ENDS | all | full | 0.019301846 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-ENDS | all | mid | 0.019184121 | 29 | 9 | 7088 | COMPLETE |
| G1 | Ridge-ENDS | all | near | 0.01036921 | 29 | 9 | 2661 | COMPLETE |
| G1 | Ridge-I | B_joint | far | 0.03139696 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-I | B_joint | full | 0.021856988 | 21 | 9 | 20274 | COMPLETE |
| G1 | Ridge-I | B_joint | mid | 0.017758415 | 21 | 9 | 5840 | COMPLETE |
| G1 | Ridge-I | B_joint | near | 0.0084814369 | 21 | 9 | 1935 | COMPLETE |
| G1 | Ridge-I | all | far | 0.03139696 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-I | all | full | 0.022170328 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-I | all | mid | 0.020608041 | 29 | 9 | 7088 | COMPLETE |
| G1 | Ridge-I | all | near | 0.0092238969 | 29 | 9 | 2661 | COMPLETE |
| G1 | Ridge-LATE | B_joint | far | 0.024223174 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-LATE | B_joint | full | 0.021120417 | 21 | 9 | 20274 | COMPLETE |
| G1 | Ridge-LATE | B_joint | mid | 0.02131127 | 21 | 9 | 5840 | COMPLETE |
| G1 | Ridge-LATE | B_joint | near | 0.011078724 | 21 | 9 | 1935 | COMPLETE |
| G1 | Ridge-LATE | all | far | 0.024223174 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-LATE | all | full | 0.019583299 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-LATE | all | mid | 0.021178358 | 29 | 9 | 7088 | COMPLETE |
| G1 | Ridge-LATE | all | near | 0.011470223 | 29 | 9 | 2661 | COMPLETE |
| G1 | Ridge-MEAN | B_joint | far | 0.023827301 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-MEAN | B_joint | full | 0.020784622 | 21 | 9 | 20274 | COMPLETE |
| G1 | Ridge-MEAN | B_joint | mid | 0.020803315 | 21 | 9 | 5840 | COMPLETE |
| G1 | Ridge-MEAN | B_joint | near | 0.01073434 | 21 | 9 | 1935 | COMPLETE |
| G1 | Ridge-MEAN | all | far | 0.023827301 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-MEAN | all | full | 0.019147884 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-MEAN | all | mid | 0.020574663 | 29 | 9 | 7088 | COMPLETE |
| G1 | Ridge-MEAN | all | near | 0.01080822 | 29 | 9 | 2661 | COMPLETE |
| G1 | Ridge-Q | B_joint | far | 0.024590756 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-Q | B_joint | full | 0.021239091 | 21 | 9 | 20274 | COMPLETE |
| G1 | Ridge-Q | B_joint | mid | 0.022149587 | 21 | 9 | 5840 | COMPLETE |
| G1 | Ridge-Q | B_joint | near | 0.011108326 | 21 | 9 | 1935 | COMPLETE |
| G1 | Ridge-Q | all | far | 0.024590756 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-Q | all | full | 0.019806915 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-Q | all | mid | 0.022003647 | 29 | 9 | 7088 | COMPLETE |
| G1 | Ridge-Q | all | near | 0.011502835 | 29 | 9 | 2661 | COMPLETE |
| G1 | Ridge-S | B_joint | far | 0.055994946 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-S | B_joint | full | 0.031987327 | 21 | 9 | 20274 | COMPLETE |
| G1 | Ridge-S | B_joint | mid | 0.02871981 | 21 | 9 | 5840 | COMPLETE |
| G1 | Ridge-S | B_joint | near | 0.009828028 | 21 | 9 | 1935 | COMPLETE |
| G1 | Ridge-S | all | far | 0.055994946 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-S | all | full | 0.031349693 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-S | all | mid | 0.031971423 | 29 | 9 | 7088 | COMPLETE |
| G1 | Ridge-S | all | near | 0.010487174 | 29 | 9 | 2661 | COMPLETE |
| G1 | Ridge-S+M | B_joint | far | 0.055993762 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-S+M | B_joint | full | 0.031987235 | 21 | 9 | 20274 | COMPLETE |
| G1 | Ridge-S+M | B_joint | mid | 0.02871756 | 21 | 9 | 5840 | COMPLETE |
| G1 | Ridge-S+M | B_joint | near | 0.0098363036 | 21 | 9 | 1935 | COMPLETE |
| G1 | Ridge-S+M | all | far | 0.055993762 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-S+M | all | full | 0.031348757 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-S+M | all | mid | 0.031969595 | 29 | 9 | 7088 | COMPLETE |
| G1 | Ridge-S+M | all | near | 0.010493613 | 29 | 9 | 2661 | COMPLETE |
| G1 | Ridge-V | B_joint | far | 0.025824453 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-V | B_joint | full | 0.021289863 | 21 | 9 | 20274 | COMPLETE |
| G1 | Ridge-V | B_joint | mid | 0.022213183 | 21 | 9 | 5840 | COMPLETE |
| G1 | Ridge-V | B_joint | near | 0.010818993 | 21 | 9 | 1935 | COMPLETE |
| G1 | Ridge-V | all | far | 0.025824453 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-V | all | full | 0.019877973 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-V | all | mid | 0.022269957 | 29 | 9 | 7088 | COMPLETE |
| G1 | Ridge-V | all | near | 0.010981087 | 29 | 9 | 2661 | COMPLETE |
| G1 | Ridge-VQ | B_joint | far | 0.023892168 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-VQ | B_joint | full | 0.0213112 | 21 | 9 | 20274 | COMPLETE |
| G1 | Ridge-VQ | B_joint | mid | 0.022437056 | 21 | 9 | 5840 | COMPLETE |
| G1 | Ridge-VQ | B_joint | near | 0.011883538 | 21 | 9 | 1935 | COMPLETE |
| G1 | Ridge-VQ | all | far | 0.023892168 | 21 | 9 | 12499 | COMPLETE |
| G1 | Ridge-VQ | all | full | 0.019858743 | 29 | 9 | 22248 | COMPLETE |
| G1 | Ridge-VQ | all | mid | 0.022365848 | 29 | 9 | 7088 | COMPLETE |
| G1 | Ridge-VQ | all | near | 0.012185949 | 29 | 9 | 2661 | COMPLETE |
| G1 | Summary-MLP-AM | B_joint | far | 16.880251 | 21 | 9 | 12499 | COMPLETE |
| G1 | Summary-MLP-AM | B_joint | full | 9.2316015 | 21 | 9 | 20274 | COMPLETE |
| G1 | Summary-MLP-AM | B_joint | mid | 8.9820066 | 21 | 9 | 5840 | COMPLETE |
| G1 | Summary-MLP-AM | B_joint | near | 4.2610904 | 21 | 9 | 1935 | COMPLETE |
| G1 | Summary-MLP-AM | all | far | 16.880251 | 21 | 9 | 12499 | COMPLETE |
| G1 | Summary-MLP-AM | all | full | 9.353741 | 29 | 9 | 22248 | COMPLETE |
| G1 | Summary-MLP-AM | all | mid | 10.031092 | 29 | 9 | 7088 | COMPLETE |
| G1 | Summary-MLP-AM | all | near | 4.3140177 | 29 | 9 | 2661 | COMPLETE |
| G1 | Summary-MLP-NM | B_joint | far | 9.0652582 | 21 | 9 | 12499 | COMPLETE |
| G1 | Summary-MLP-NM | B_joint | full | 4.7156999 | 21 | 9 | 20274 | COMPLETE |
| G1 | Summary-MLP-NM | B_joint | mid | 4.1636219 | 21 | 9 | 5840 | COMPLETE |
| G1 | Summary-MLP-NM | B_joint | near | 3.1688834 | 21 | 9 | 1935 | COMPLETE |
| G1 | Summary-MLP-NM | all | far | 9.0652582 | 21 | 9 | 12499 | COMPLETE |
| G1 | Summary-MLP-NM | all | full | 4.5172178 | 29 | 9 | 22248 | COMPLETE |
| G1 | Summary-MLP-NM | all | mid | 4.2004974 | 29 | 9 | 7088 | COMPLETE |
| G1 | Summary-MLP-NM | all | near | 3.3766419 | 29 | 9 | 2661 | COMPLETE |
| G2 | A | B_joint | far | 0.038008291 | 19 | 8 | 11993 | COMPLETE |
| G2 | A | B_joint | full | 0.030639518 | 19 | 8 | 18938 | COMPLETE |
| G2 | A | B_joint | mid | 0.028673236 | 19 | 8 | 5207 | COMPLETE |
| G2 | A | B_joint | near | 0.019394301 | 19 | 8 | 1738 | COMPLETE |
| G2 | A | all | far | 0.038008291 | 19 | 8 | 11993 | COMPLETE |
| G2 | A | all | full | 0.029295741 | 28 | 9 | 21235 | COMPLETE |
| G2 | A | all | mid | 0.030151161 | 28 | 9 | 6701 | COMPLETE |
| G2 | A | all | near | 0.016971651 | 28 | 9 | 2541 | COMPLETE |
| G2 | A+M | B_joint | far | 0.039143935 | 19 | 8 | 11993 | COMPLETE |
| G2 | A+M | B_joint | full | 0.031870031 | 19 | 8 | 18938 | COMPLETE |
| G2 | A+M | B_joint | mid | 0.030256806 | 19 | 8 | 5207 | COMPLETE |
| G2 | A+M | B_joint | near | 0.020508871 | 19 | 8 | 1738 | COMPLETE |
| G2 | A+M | all | far | 0.039143935 | 19 | 8 | 11993 | COMPLETE |
| G2 | A+M | all | full | 0.03010093 | 28 | 9 | 21235 | COMPLETE |
| G2 | A+M | all | mid | 0.031230893 | 28 | 9 | 6701 | COMPLETE |
| G2 | A+M | all | near | 0.017792828 | 28 | 9 | 2541 | COMPLETE |
| G2 | Anchor | B_joint | far | 0.11709088 | 19 | 8 | 11993 | COMPLETE |
| G2 | Anchor | B_joint | full | 0.072851322 | 19 | 8 | 18938 | COMPLETE |
| G2 | Anchor | B_joint | mid | 0.053520347 | 19 | 8 | 5207 | COMPLETE |
| G2 | Anchor | B_joint | near | 0.019873298 | 19 | 8 | 1738 | COMPLETE |
| G2 | Anchor | all | far | 0.11709088 | 19 | 8 | 11993 | COMPLETE |
| G2 | Anchor | all | full | 0.07022658 | 28 | 9 | 21235 | COMPLETE |
| G2 | Anchor | all | mid | 0.060523148 | 28 | 9 | 6701 | COMPLETE |
| G2 | Anchor | all | near | 0.019302126 | 28 | 9 | 2541 | COMPLETE |
| G2 | N | B_joint | far | 0.053247352 | 19 | 8 | 11993 | COMPLETE |
| G2 | N | B_joint | full | 0.041479633 | 19 | 8 | 18938 | COMPLETE |
| G2 | N | B_joint | mid | 0.038788119 | 19 | 8 | 5207 | COMPLETE |
| G2 | N | B_joint | near | 0.02014206 | 19 | 8 | 1738 | COMPLETE |
| G2 | N | all | far | 0.053247352 | 19 | 8 | 11993 | COMPLETE |
| G2 | N | all | full | 0.037377126 | 28 | 9 | 21235 | COMPLETE |
| G2 | N | all | mid | 0.037048128 | 28 | 9 | 6701 | COMPLETE |
| G2 | N | all | near | 0.017119296 | 28 | 9 | 2541 | COMPLETE |
| G2 | N+M | B_joint | far | 0.059990008 | 19 | 8 | 11993 | COMPLETE |
| G2 | N+M | B_joint | full | 0.044627311 | 19 | 8 | 18938 | COMPLETE |
| G2 | N+M | B_joint | mid | 0.040396558 | 19 | 8 | 5207 | COMPLETE |
| G2 | N+M | B_joint | near | 0.020490781 | 19 | 8 | 1738 | COMPLETE |
| G2 | N+M | all | far | 0.059990008 | 19 | 8 | 11993 | COMPLETE |
| G2 | N+M | all | full | 0.040616963 | 28 | 9 | 21235 | COMPLETE |
| G2 | N+M | all | mid | 0.039808321 | 28 | 9 | 6701 | COMPLETE |
| G2 | N+M | all | near | 0.017575286 | 28 | 9 | 2541 | COMPLETE |
| G2 | Ridge-A | B_joint | far | 0.032723501 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-A | B_joint | full | 0.025776604 | 19 | 8 | 18938 | COMPLETE |
| G2 | Ridge-A | B_joint | mid | 0.024916825 | 19 | 8 | 5207 | COMPLETE |
| G2 | Ridge-A | B_joint | near | 0.015586047 | 19 | 8 | 1738 | COMPLETE |
| G2 | Ridge-A | all | far | 0.032723501 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-A | all | full | 0.024649941 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-A | all | mid | 0.02498085 | 28 | 9 | 6701 | COMPLETE |
| G2 | Ridge-A | all | near | 0.014895778 | 28 | 9 | 2541 | COMPLETE |
| G2 | Ridge-A+M | B_joint | far | 0.032660897 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-A+M | B_joint | full | 0.025754596 | 19 | 8 | 18938 | COMPLETE |
| G2 | Ridge-A+M | B_joint | mid | 0.024929056 | 19 | 8 | 5207 | COMPLETE |
| G2 | Ridge-A+M | B_joint | near | 0.015592368 | 19 | 8 | 1738 | COMPLETE |
| G2 | Ridge-A+M | all | far | 0.032660897 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-A+M | all | full | 0.024635489 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-A+M | all | mid | 0.024991053 | 28 | 9 | 6701 | COMPLETE |
| G2 | Ridge-A+M | all | near | 0.014916534 | 28 | 9 | 2541 | COMPLETE |
| G2 | Ridge-EARLY | B_joint | far | 0.035949501 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-EARLY | B_joint | full | 0.028701516 | 19 | 8 | 18938 | COMPLETE |
| G2 | Ridge-EARLY | B_joint | mid | 0.026296009 | 19 | 8 | 5207 | COMPLETE |
| G2 | Ridge-EARLY | B_joint | near | 0.016023632 | 19 | 8 | 1738 | COMPLETE |
| G2 | Ridge-EARLY | all | far | 0.035949501 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-EARLY | all | full | 0.026739189 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-EARLY | all | mid | 0.025797727 | 28 | 9 | 6701 | COMPLETE |
| G2 | Ridge-EARLY | all | near | 0.015010018 | 28 | 9 | 2541 | COMPLETE |
| G2 | Ridge-ENDS | B_joint | far | 0.034049877 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-ENDS | B_joint | full | 0.027143726 | 19 | 8 | 18938 | COMPLETE |
| G2 | Ridge-ENDS | B_joint | mid | 0.025726149 | 19 | 8 | 5207 | COMPLETE |
| G2 | Ridge-ENDS | B_joint | near | 0.015783374 | 19 | 8 | 1738 | COMPLETE |
| G2 | Ridge-ENDS | all | far | 0.034049877 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-ENDS | all | full | 0.025621576 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-ENDS | all | mid | 0.025463051 | 28 | 9 | 6701 | COMPLETE |
| G2 | Ridge-ENDS | all | near | 0.014970903 | 28 | 9 | 2541 | COMPLETE |
| G2 | Ridge-I | B_joint | far | 0.038305853 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-I | B_joint | full | 0.029885535 | 19 | 8 | 18938 | COMPLETE |
| G2 | Ridge-I | B_joint | mid | 0.026616951 | 19 | 8 | 5207 | COMPLETE |
| G2 | Ridge-I | B_joint | near | 0.016129403 | 19 | 8 | 1738 | COMPLETE |
| G2 | Ridge-I | all | far | 0.038305853 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-I | all | full | 0.027577068 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-I | all | mid | 0.025818164 | 28 | 9 | 6701 | COMPLETE |
| G2 | Ridge-I | all | near | 0.014830063 | 28 | 9 | 2541 | COMPLETE |
| G2 | Ridge-LATE | B_joint | far | 0.035449769 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-LATE | B_joint | full | 0.028560654 | 19 | 8 | 18938 | COMPLETE |
| G2 | Ridge-LATE | B_joint | mid | 0.026572205 | 19 | 8 | 5207 | COMPLETE |
| G2 | Ridge-LATE | B_joint | near | 0.016193087 | 19 | 8 | 1738 | COMPLETE |
| G2 | Ridge-LATE | all | far | 0.035449769 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-LATE | all | full | 0.026547483 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-LATE | all | mid | 0.025819019 | 28 | 9 | 6701 | COMPLETE |
| G2 | Ridge-LATE | all | near | 0.015108883 | 28 | 9 | 2541 | COMPLETE |
| G2 | Ridge-MEAN | B_joint | far | 0.035702508 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-MEAN | B_joint | full | 0.028620529 | 19 | 8 | 18938 | COMPLETE |
| G2 | Ridge-MEAN | B_joint | mid | 0.026466584 | 19 | 8 | 5207 | COMPLETE |
| G2 | Ridge-MEAN | B_joint | near | 0.016177385 | 19 | 8 | 1738 | COMPLETE |
| G2 | Ridge-MEAN | all | far | 0.035702508 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-MEAN | all | full | 0.026613552 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-MEAN | all | mid | 0.025795841 | 28 | 9 | 6701 | COMPLETE |
| G2 | Ridge-MEAN | all | near | 0.015099674 | 28 | 9 | 2541 | COMPLETE |
| G2 | Ridge-Q | B_joint | far | 0.032310026 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-Q | B_joint | full | 0.027193477 | 19 | 8 | 18938 | COMPLETE |
| G2 | Ridge-Q | B_joint | mid | 0.026574388 | 19 | 8 | 5207 | COMPLETE |
| G2 | Ridge-Q | B_joint | near | 0.016607891 | 19 | 8 | 1738 | COMPLETE |
| G2 | Ridge-Q | all | far | 0.032310026 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-Q | all | full | 0.025303999 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-Q | all | mid | 0.026034471 | 28 | 9 | 6701 | COMPLETE |
| G2 | Ridge-Q | all | near | 0.014906152 | 28 | 9 | 2541 | COMPLETE |
| G2 | Ridge-S | B_joint | far | 0.049812646 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-S | B_joint | full | 0.039451703 | 19 | 8 | 18938 | COMPLETE |
| G2 | Ridge-S | B_joint | mid | 0.037916908 | 19 | 8 | 5207 | COMPLETE |
| G2 | Ridge-S | B_joint | near | 0.019098701 | 19 | 8 | 1738 | COMPLETE |
| G2 | Ridge-S | all | far | 0.049812646 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-S | all | full | 0.038271933 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-S | all | mid | 0.038714455 | 28 | 9 | 6701 | COMPLETE |
| G2 | Ridge-S | all | near | 0.017097351 | 28 | 9 | 2541 | COMPLETE |
| G2 | Ridge-S+M | B_joint | far | 0.047284835 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-S+M | B_joint | full | 0.037622056 | 19 | 8 | 18938 | COMPLETE |
| G2 | Ridge-S+M | B_joint | mid | 0.035871161 | 19 | 8 | 5207 | COMPLETE |
| G2 | Ridge-S+M | B_joint | near | 0.017921395 | 19 | 8 | 1738 | COMPLETE |
| G2 | Ridge-S+M | all | far | 0.047284835 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-S+M | all | full | 0.03672148 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-S+M | all | mid | 0.036885044 | 28 | 9 | 6701 | COMPLETE |
| G2 | Ridge-S+M | all | near | 0.01647482 | 28 | 9 | 2541 | COMPLETE |
| G2 | Ridge-V | B_joint | far | 0.052274717 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-V | B_joint | full | 0.03822988 | 19 | 8 | 18938 | COMPLETE |
| G2 | Ridge-V | B_joint | mid | 0.031535781 | 19 | 8 | 5207 | COMPLETE |
| G2 | Ridge-V | B_joint | near | 0.017767311 | 19 | 8 | 1738 | COMPLETE |
| G2 | Ridge-V | all | far | 0.052274717 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-V | all | full | 0.033957697 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-V | all | mid | 0.029381684 | 28 | 9 | 6701 | COMPLETE |
| G2 | Ridge-V | all | near | 0.015523734 | 28 | 9 | 2541 | COMPLETE |
| G2 | Ridge-VQ | B_joint | far | 0.034081224 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-VQ | B_joint | full | 0.027097752 | 19 | 8 | 18938 | COMPLETE |
| G2 | Ridge-VQ | B_joint | mid | 0.025683008 | 19 | 8 | 5207 | COMPLETE |
| G2 | Ridge-VQ | B_joint | near | 0.015799253 | 19 | 8 | 1738 | COMPLETE |
| G2 | Ridge-VQ | all | far | 0.034081224 | 19 | 8 | 11993 | COMPLETE |
| G2 | Ridge-VQ | all | full | 0.025614312 | 28 | 9 | 21235 | COMPLETE |
| G2 | Ridge-VQ | all | mid | 0.025512621 | 28 | 9 | 6701 | COMPLETE |
| G2 | Ridge-VQ | all | near | 0.015041678 | 28 | 9 | 2541 | COMPLETE |
| G2 | Summary-MLP-AM | B_joint | far | 26.021979 | 19 | 8 | 11993 | COMPLETE |
| G2 | Summary-MLP-AM | B_joint | full | 11.826696 | 19 | 8 | 18938 | COMPLETE |
| G2 | Summary-MLP-AM | B_joint | mid | 11.42633 | 19 | 8 | 5207 | COMPLETE |
| G2 | Summary-MLP-AM | B_joint | near | 1.6344271 | 19 | 8 | 1738 | COMPLETE |
| G2 | Summary-MLP-AM | all | far | 26.021979 | 19 | 8 | 11993 | COMPLETE |
| G2 | Summary-MLP-AM | all | full | 10.788208 | 28 | 9 | 21235 | COMPLETE |
| G2 | Summary-MLP-AM | all | mid | 11.182623 | 28 | 9 | 6701 | COMPLETE |
| G2 | Summary-MLP-AM | all | near | 2.5161334 | 28 | 9 | 2541 | COMPLETE |
| G2 | Summary-MLP-NM | B_joint | far | 28.235373 | 19 | 8 | 11993 | COMPLETE |
| G2 | Summary-MLP-NM | B_joint | full | 12.972196 | 19 | 8 | 18938 | COMPLETE |
| G2 | Summary-MLP-NM | B_joint | mid | 13.278639 | 19 | 8 | 5207 | COMPLETE |
| G2 | Summary-MLP-NM | B_joint | near | 2.0032249 | 19 | 8 | 1738 | COMPLETE |
| G2 | Summary-MLP-NM | all | far | 28.235373 | 19 | 8 | 11993 | COMPLETE |
| G2 | Summary-MLP-NM | all | full | 11.515558 | 28 | 9 | 21235 | COMPLETE |
| G2 | Summary-MLP-NM | all | mid | 12.664873 | 28 | 9 | 6701 | COMPLETE |
| G2 | Summary-MLP-NM | all | near | 2.0925739 | 28 | 9 | 2541 | COMPLETE |


all 各窗口支持可能不同，不能直接把其误差差解释为同一电池的时距效应。B_joint 固定为同时有 near 与 far 支持的同一批电池；表中两套支持和计数并列保留。

## 主比较：同特征非线性能否超过 Ridge


| 比较 | 状态 | Ridge MAE | MLP MAE | 绝对收益 | 相对收益 | abs 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Summary-MLP-AM - Ridge-A+M | DOES_NOT_EXCEED_SAME_FEATURE_RIDGE | 0.021354038 | 10.070975 | -10.049621 | -470.61922 | [-25.463845815217564, -0.010718562530830122] |


| 预定门槛 | 通过 | 证据 |
| --- | --- | --- |
| absolute_full_gain_at_least_0_0005 | 否 | {"gain_abs": -10.049620645336258, "threshold": 0.0005} |
| both_G_directions_positive | 否 | {"gain_abs_by_G": {"G1": -9.33566840309432, "G2": -10.763572887578196}} |
| both_seed_overall_directions_positive | 否 | {"gain_abs_by_seed": {"3407": -12.03502090795945, "42": -8.064220382713067}} |
| near_overall_degradation_at_most_5_percent | 否 | {"baseline_mae": 0.012178335476562156, "candidate_mae": 3.41507555228906, "candidate_minus_baseline_abs": 3.402897216812498, "candidate_minus_baseline_rel": 279.4221938918953, "maximum_degradation": 0.05} |
| relative_full_gain_at_least_2_percent | 否 | {"gain_rel": -470.61922041225074, "threshold": 0.02} |


只按任务书门槛：平均完整相对收益≥2%、绝对收益≥0.0005、两 G 方向正、两个 seed 总体方向正、near 总体恶化≤5%。2000 次分层配对 protocol-group 区间是描述性结果，不新增 CI 排除零或 60% 组改善的硬门槛。

| 辅助模型比较 | full gain | G1 gain | G2 gain | seed42 gain | seed3407 gain | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| Summary-MLP-AM - A+M | -10.046726 | -9.3353443 | -10.758107 | -8.0585372 | -12.034915 | DESCRIPTIVE |
| Summary-MLP-AM - Summary-MLP-NM | -2.0545868 | -4.8365232 | 0.7273496 | 2.110432 | -6.2196056 | DIRECTION_SENSITIVE |


## VIQ 通道和时间段的信息作用


以下所有固定对照均报告，不能按 test 排名给 MLP 换特征。gain_abs=baseline MAE−candidate MAE，正值表示候选更好。variant 对 B0 回答其相对 S+M 的增量；FULL 对 variant 回答四段全部 VIQ 的额外价值。方向一致和区间均属描述，不把近零数值差异自动称为机制。

| candidate | baseline | full gain | relative gain | G1 | G2 | abs 95% CI | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ridge-I | Ridge-S+M | 0.0091614206 | 0.26917551 | 0.0091784289 | 0.0091444122 | [0.0028504599091099332, 0.0154899923184849] | COMPLETE |
| Ridge-V | Ridge-S+M | 0.0071172837 | 0.20911588 | 0.011470785 | 0.0027637829 | [-0.00011445421981716146, 0.014880154684397219] | COMPLETE |
| Ridge-Q | Ridge-S+M | 0.011479662 | 0.33728872 | 0.011541842 | 0.011417481 | [0.0036085979410076944, 0.019340247337703988] | COMPLETE |
| Ridge-VQ | Ridge-S+M | 0.011298591 | 0.33196861 | 0.011490014 | 0.011107169 | [0.0037165515925461265, 0.019373443942505824] | COMPLETE |
| Ridge-EARLY | Ridge-S+M | 0.011416003 | 0.33541834 | 0.012849715 | 0.0099822911 | [0.004025662173104687, 0.018978342339904086] | COMPLETE |
| Ridge-LATE | Ridge-S+M | 0.010969728 | 0.32230614 | 0.011765459 | 0.010173997 | [0.003505434421042279, 0.018838116186386453] | COMPLETE |
| Ridge-ENDS | Ridge-S+M | 0.011573407 | 0.3400431 | 0.012046911 | 0.011099904 | [0.004439695545053925, 0.018999119938017183] | COMPLETE |
| Ridge-MEAN | Ridge-S+M | 0.0111544 | 0.32773208 | 0.012200873 | 0.010107928 | [0.00364533563491584, 0.018946337022722717] | COMPLETE |
| Ridge-A+M | Ridge-I | 0.0035196603 | 0.14150129 | 0.004097741 | 0.0029415796 | [0.0007098035307853057, 0.006998672472566452] | COMPLETE |
| Ridge-A+M | Ridge-V | 0.0055637971 | 0.20669557 | 0.0018053854 | 0.0093222088 | [0.0018797332011280523, 0.009479681144681529] | COMPLETE |
| Ridge-A+M | Ridge-Q | 0.0012014192 | 0.053265124 | 0.0017343276 | 0.00066851078 | [-0.0005961890804054654, 0.002832388308730421] | COMPLETE |
| Ridge-A+M | Ridge-VQ | 0.0013824897 | 0.060804785 | 0.0017861561 | 0.00097882321 | [-0.00028203039085647377, 0.0028506996791206316] | COMPLETE |
| Ridge-A+M | Ridge-EARLY | 0.0012650779 | 0.055929593 | 0.00042645522 | 0.0021037007 | [-7.707486721328031e-05, 0.0024829942832805016] | COMPLETE |
| Ridge-A+M | Ridge-LATE | 0.0017113532 | 0.074195714 | 0.0015107115 | 0.0019119948 | [0.00017806303091082168, 0.003078292392184113] | COMPLETE |
| Ridge-A+M | Ridge-ENDS | 0.0011076735 | 0.049313852 | 0.0012292592 | 0.00098608782 | [0.0001677792162743613, 0.0018719328137013255] | COMPLETE |
| Ridge-A+M | Ridge-MEAN | 0.0015266805 | 0.066723453 | 0.0010752972 | 0.0019780638 | [6.105456631970412e-05, 0.0027997625552472673] | COMPLETE |


| 特征 | MAE | FULL MAE | 相对B0收益 | 占FULL预测改变量比 | FULL额外收益 | 特征−B0两G均正 | FULL−特征两G均正 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| I | 0.024873698 | 0.021354038 | 0.0091614206 | 0.72244793 | 0.0035196603 | 是 | 是 |
| V | 0.026917835 | 0.021354038 | 0.0071172837 | 0.56125214 | 0.0055637971 | 是 | 是 |
| Q | 0.022555457 | 0.021354038 | 0.011479662 | 0.90525893 | 0.0012014192 | 是 | 是 |
| VQ | 0.022736528 | 0.021354038 | 0.011298591 | 0.89098014 | 0.0013824897 | 是 | 是 |
| EARLY | 0.022619116 | 0.021354038 | 0.011416003 | 0.90023895 | 0.0012650779 | 是 | 是 |
| LATE | 0.023065391 | 0.021354038 | 0.010969728 | 0.86504674 | 0.0017113532 | 是 | 是 |
| ENDS | 0.022461711 | 0.021354038 | 0.011573407 | 0.91265149 | 0.0011076735 | 是 | 是 |
| MEAN | 0.022880718 | 0.021354038 | 0.0111544 | 0.87960959 | 0.0015266805 | 是 | 是 |


“占 FULL 预测改变量比”=(B0 MAE−variant MAE)/(B0 MAE−FULL MAE)，只有分母为正时报告，允许超过 1，不裁剪。它衡量两个固定预测器相对 B0 的改变量，通道间不具可加性，不是信息量或因果贡献百分比。本轮未登记等效界值，不能只凭接近的点估计证明 I-only/快照与 FULL 等效。

I-only 接近 FULL 仅支持实际电流特征能够实现主要预测收益，不证明健康信息完全不存在。VQ 优于 B0 说明两项规定倍率与 SOH/common 之外仍有可利用曲线信息，不等于控制所有工况。FULL 优于端点/MEAN 与多时段信息有用相容，也可能包含测量去噪、阶段状态或函数类差别，不能直接宣布已辨识退化动力学。

## 原作者 G 内平方误差分解与覆盖率


仅复用旧 26 个冻结预测；按原作者 G，不按粗倍率 pair。固定该 G 的所有 test 成员，成员≥2且取其 V1.1 有效坐标交集；每个坐标计算 mean_i(e_i²)=mean_i(e_i)²+mean_i[(e_i−mean_i(e_i))²]。每 seed 先平方再平均风险，不先 ensemble 预测。

| 模型 | 窗口 | 状态 | 原G | cell | 共同组-位置 | cell-point覆盖率 | total MSE | 共同误差平方 | 中心化误差 | 中心化占比 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | far | ESTIMABLE | 9 | 23 | 4531 | 0.45500572 | 0.0018344626 | 0.0015135917 | 0.00032087087 | 0.17491274 |
| A | full | ESTIMABLE | 19 | 56 | 9554 | 0.5770301 | 0.0010388014 | 0.00068246194 | 0.00035633949 | 0.34302946 |
| A | mid | ESTIMABLE | 19 | 56 | 3557 | 0.70636014 | 0.0010265415 | 0.00056669318 | 0.00045984836 | 0.44795884 |
| A | near | ESTIMABLE | 19 | 56 | 1466 | 0.80872741 | 0.00047773893 | 0.00032590043 | 0.00015183849 | 0.31782734 |
| A+M | far | ESTIMABLE | 9 | 23 | 4531 | 0.45500572 | 0.0018757225 | 0.001542936 | 0.0003327865 | 0.17741777 |
| A+M | full | ESTIMABLE | 19 | 56 | 9554 | 0.5770301 | 0.0010576296 | 0.00068621713 | 0.00037141243 | 0.3511744 |
| A+M | mid | ESTIMABLE | 19 | 56 | 3557 | 0.70636014 | 0.0010463487 | 0.00057073853 | 0.00047561021 | 0.45454273 |
| A+M | near | ESTIMABLE | 19 | 56 | 1466 | 0.80872741 | 0.00049495405 | 0.00033329992 | 0.00016165413 | 0.32660432 |
| Anchor | far | ESTIMABLE | 9 | 23 | 4531 | 0.45500572 | 0.0093550055 | 0.009091858 | 0.00026314751 | 0.02812906 |
| Anchor | full | ESTIMABLE | 19 | 56 | 9554 | 0.5770301 | 0.0043493496 | 0.0040554771 | 0.00029387251 | 0.067567002 |
| Anchor | mid | ESTIMABLE | 19 | 56 | 3557 | 0.70636014 | 0.0041739426 | 0.0037920567 | 0.00038188589 | 0.091492846 |
| Anchor | near | ESTIMABLE | 19 | 56 | 1466 | 0.80872741 | 0.00056210588 | 0.00046815258 | 9.3953296e-05 | 0.1671452 |
| N | far | ESTIMABLE | 9 | 23 | 4531 | 0.45500572 | 0.0036143422 | 0.003020123 | 0.00059421915 | 0.16440589 |
| N | full | ESTIMABLE | 19 | 56 | 9554 | 0.5770301 | 0.0017580128 | 0.0013494552 | 0.00040855759 | 0.2323974 |
| N | mid | ESTIMABLE | 19 | 56 | 3557 | 0.70636014 | 0.0019956243 | 0.0015338735 | 0.00046175086 | 0.23138166 |
| N | near | ESTIMABLE | 19 | 56 | 1466 | 0.80872741 | 0.00054383249 | 0.00044039212 | 0.00010344037 | 0.1902063 |
| N+M | far | ESTIMABLE | 9 | 23 | 4531 | 0.45500572 | 0.0041898674 | 0.0034978661 | 0.00069200129 | 0.16516067 |
| N+M | full | ESTIMABLE | 19 | 56 | 9554 | 0.5770301 | 0.0019506416 | 0.0014569906 | 0.00049365097 | 0.25307108 |
| N+M | mid | ESTIMABLE | 19 | 56 | 3557 | 0.70636014 | 0.0021384876 | 0.0015699553 | 0.00056853228 | 0.26585718 |
| N+M | near | ESTIMABLE | 19 | 56 | 1466 | 0.80872741 | 0.00056894988 | 0.00044891951 | 0.00012003037 | 0.21096827 |
| Ridge-A | far | ESTIMABLE | 9 | 23 | 4531 | 0.45500572 | 0.0009389618 | 0.00074109093 | 0.00019787087 | 0.21073367 |
| Ridge-A | full | ESTIMABLE | 19 | 56 | 9554 | 0.5770301 | 0.00066692396 | 0.00036773735 | 0.00029918661 | 0.44860679 |
| Ridge-A | mid | ESTIMABLE | 19 | 56 | 3557 | 0.70636014 | 0.00085516189 | 0.00042842668 | 0.00042673521 | 0.49901102 |
| Ridge-A | near | ESTIMABLE | 19 | 56 | 1466 | 0.80872741 | 0.00031343384 | 0.00020638028 | 0.00010705356 | 0.34155074 |
| Ridge-A+M | far | ESTIMABLE | 9 | 23 | 4531 | 0.45500572 | 0.00093721574 | 0.00073856792 | 0.00019864782 | 0.21195528 |
| Ridge-A+M | full | ESTIMABLE | 19 | 56 | 9554 | 0.5770301 | 0.00066746886 | 0.00036864581 | 0.00029882305 | 0.44769586 |
| Ridge-A+M | mid | ESTIMABLE | 19 | 56 | 3557 | 0.70636014 | 0.0008590075 | 0.00043284641 | 0.00042616109 | 0.4961087 |
| Ridge-A+M | near | ESTIMABLE | 19 | 56 | 1466 | 0.80872741 | 0.00031414359 | 0.0002077388 | 0.00010640479 | 0.33871386 |
| Ridge-S | far | ESTIMABLE | 9 | 23 | 4531 | 0.45500572 | 0.0025844535 | 0.0023101596 | 0.00027429381 | 0.10613223 |
| Ridge-S | full | ESTIMABLE | 19 | 56 | 9554 | 0.5770301 | 0.0015794752 | 0.0012822831 | 0.00029719213 | 0.18815878 |
| Ridge-S | mid | ESTIMABLE | 19 | 56 | 3557 | 0.70636014 | 0.001988046 | 0.0016056648 | 0.00038238126 | 0.19234024 |
| Ridge-S | near | ESTIMABLE | 19 | 56 | 1466 | 0.80872741 | 0.00047747373 | 0.00037991033 | 9.7563404e-05 | 0.20433251 |
| Ridge-S+M | far | ESTIMABLE | 9 | 23 | 4531 | 0.45500572 | 0.002393323 | 0.0021011011 | 0.00029222189 | 0.12209881 |
| Ridge-S+M | full | ESTIMABLE | 19 | 56 | 9554 | 0.5770301 | 0.001472788 | 0.0011723023 | 0.00030048578 | 0.20402513 |
| Ridge-S+M | mid | ESTIMABLE | 19 | 56 | 3557 | 0.70636014 | 0.0018664324 | 0.0014865073 | 0.00037992507 | 0.20355684 |
| Ridge-S+M | near | ESTIMABLE | 19 | 56 | 1466 | 0.80872741 | 0.00044411518 | 0.00034823924 | 9.5875933e-05 | 0.21588079 |


分解汇总在原 G 内共同坐标平均，再按原 G、source、G、seed 风险等权，是其明确支持子集上的描述，不能替代全队列主指标。覆盖率分母为该 split/model/window 的全部 test 有效 cell-point；另保存 repeated-group 分母与参与电池比例。单电池 G、缺映射或没有共同位置报告不可估。

每个可重复原 G 的成员数、共同位置数、组内有效 cell-point 分母与分量在 ORIGINAL_G_ERROR_BY_GROUP.csv 匿名保存；不将一个粗 pair 内不同 DoD 的作者 G 混合计算。

这是误差代数恒等式；第二项不是已识别的纯个体老化方差。未用 test 真值均值改写预测、校正输出或重新评分。

## 事实、假设与研究决定


同特征小型 MLP 未达到超越 Ridge 的预定资源门槛。保留同信息 Ridge 为最低强基线，不自动加宽、加深或增加训练预算；利用本轮完整通道/时间对照登记具体表示问题，不能据此关闭全部跨工况研究。

事实：按本轮冻结预算记录的模型风险、每种固定特征对照、跨 G/seed 方向、区间与分解覆盖。假设：曲线可能通过规定倍率之外的状态或未观测工况提供预测信息；需要后续受控研究区分。当前结果不证明电化学因果、隐状态可识别性、论文新颖性或 CCF 等级。

优势：复用相同划分、输入支持、尺度、anchor、监督和评分；MLP 与 Ridge 同固定特征；保留完整负结果、配对风险及计费恢复身份。风险：两个 seed、少量组、G 训练集重叠、历史 test 暴露、温度/DoD/休息等未观测工况、固定训练结果下区间不涵盖训练选模不确定性。执行核验置信度高，外部迁移与物理机制结论尚无独立证据。

本轮没有新增温度/DoD/RPT、第二来源训练或旧 outer 评分。M 不稳定不能外推成温度、DoD、材料无用。MATR 补齐状况见 METADATA_RECOVERY_STATUS.md，不阻断或改变本轮固定矩阵。

## 交付与停止


固定特征/配置、Ridge 九 alpha 风险与身份、8 个神经训练历史/选中 checkpoint、各 G/seed/group/window 指标、配对表、bootstrap、原 G 分解覆盖均保存。原始逐 cell 数据、标签、预测、权重与 RNG 本地私有保留；远端仅源码、配置、匿名聚合和研究报告。

本轮至此停止，不按 test 追加超参数、训练预算、seed、G3、D/H 或新模型。后续外部范围确认及针对性机制必须另行登记。


## 完成后的独立核验与综合解释

16/16 个新增 Ridge grid（各九个 alpha，共144个已登记候选）及 8/8 个 MLP 全部完成。程序失败0、未启动0；MLP有效成功、物理成功、有监督尝试及计费均为3,325，AMP跳步、未决/作废/额外恢复、真实数据调试更新均为0。模型预测严重失败与工程执行完成分别报告，不能把 COMPLETE 理解为模型有效。所有输入、尺度和输出均未按测试成绩改写或 clipping。

独立只读复核 50 个预测工件、48 份冻结源码、56,497 项数值、152 个描述性 bootstrap 区间、原G分解104行及原G明细988行；指标最大绝对差2.27e-13，独立插值差1.82e-12。另核固定信息摘要64行、1,152项算术关系（差0），合计57,649项核对。未发现标签编码、native单位、mask、字段顺序或重复anchor错误；没有新增模型forward、干预或训练。核验摘要见 INDEPENDENT_FINAL_READOUT_REPLAY.json 和 POST_TRAINING_MLP_AUDIT.json。

### 小型MLP为什么不能作一般非线性结论

Summary-MLP-AM 全程 MAE 为10.07097468，同信息 Ridge-A+M 为0.02135404，前者出现灾难性的有限数值外推。训练前即已登记 G1 的24个S列在train中恒零、val中变动，最大绝对值933,333；仍严格保留了任务要求的同字段同尺度。训练结束后的独立复刻确认，测试882维输入与旧Ridge逐元素完全相同。

| split/role | 发生变化的训练恒零S列 | 涉及电池 | S最大绝对值 |
| --- | ---: | ---: | ---: |
| G1/val | 24 | 3/14 | 933333 |
| G1/test | 25 | 3/29 | 826667 |
| G2/val | 0 | 0/12 | 2.697 |
| G2/test | 24 | 3/28 | 933333 |

这是共同支持特征在训练零方差列尺度下的外推风险。MLP首层相应列在train没有监督梯度，Ridge中心化后相应系数为零；数值核验通过不证明尺度设计合理。没有执行去列、置零、重缩放或重新预测的干预，因而不能把全部误差定量归因于这些列。当前结果仅关闭本固定表示/尺度/网络合同下的这次候选，不支持“非线性普遍无价值”，也不能用追加宽度、深度或预算救援。

### 信号作用的可写结论

B0的全程MAE为0.03403512；I为0.02487370，Q为0.02255546，VQ为0.02273653，FULL为0.02135404。VQ相对B0两G方向均正，描述性绝对收益区间[0.00371655,0.01937344]，所以现有增量不能仅归结为规定倍率或I数值。Q-only误差较低，但FULL相对Q/VQ的区间均跨0，不能声称所有通道都独立必要，也不作排名差异的机制包装。

EARLY为0.02261912，LATE为0.02306539，ENDS为0.02246171，MEAN为0.02288072。快照/均值已保留大量预测改善；FULL相对ENDS和MEAN的平均收益分别为0.00110767与0.00152668，两G方向正，描述性区间分别[0.00016778,0.00187193]和[0.00006105,0.00279976]。FULL相对EARLY的区间跨0。全部区间来自已暴露开发数据，辅助比较未多重校正；未事前设等效界，因此不能把接近误差说成已证明等效。这与多时段RAW数值有小幅补充价值相容，但去噪、状态差异、表示维数及正则化改变均未排除，不能宣布辨识了退化动力学。EARLY仍保留SOH1:100与SOH100，不是仅观测25圈的寿命预测。

### 原作者G内误差分解的具体线索

全程共同支持子集包含19个重复原G、56块电池、9554个组-坐标位置，使用25091个cell-point，占43483个全测试有效cell-point的57.703%。在两G等权的该子集上，Ridge-S+M→Ridge-A+M的共同误差平方由0.0011723023降至0.0003686458；中心化误差由0.0003004858至0.0002988230，G1下降、G2略升。现象主要是原G共同的轨迹误差减小，中心化项总体接近，不能把后者等同纯个体老化，更不能宣布已识别个体退化状态。该分解不是全队列主MAE，未用test真值均值修改预测。

### 一个主要后续研究决定

**保留同信息Ridge为最低强基线，下一阶段首先登记并解决共同支持列的跨组数值外推问题；在普通同特征基线稳定、且明确还有哪项条件/状态信息未被处理后，再决定针对性网络机制。** 本轮没有形成优于Ridge的模型贡献，不自动加宽、加深、重训、追加seed或变更划分。Q/VQ的增量和四段相对部分静态摘要的小幅增益保留为有边界的信息证据，不关闭全部跨工况研究。

MATR资料已实质补齐原72个候选的原策略映射；55条满足旧严格parser，17条未知后缀仍待核，31个b4不在此次恢复范围。只恢复静态原策略和来源，不进行新MATR训练/划分或声称第二来源效果。详见 METADATA_RECOVERY_STATUS.md。
