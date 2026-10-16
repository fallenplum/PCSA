# K100 波形条件信息增益筛查

**决定：NO_GO_THIS_CONDITIONAL_GAIN_SCREEN。** 保留预注册门槛，不按开发最好结果换K、调门槛或启动TS-InvConv。

## 数据与公平性

冻结HUST/MATR原eligible电芯与fit/select/calibration/development身份：28/9/10/15及61/20/21/34。所有模型仅fit训练，selection每5轮从epoch30至120选checkpoint，共19次；本轮不将selection并入refit。校准只在全部训练结束后报告，不参与训练、缩放或模型选择；development已曝光，仅探索性。official test未读未评。

K100为预声明唯一主诊断；K20在看结果前因50-fit上限推迟。目标为冻结v10总循环寿命标量，不是未来SOH轨迹；N46/PRFA未执行、未混比，也不声称残差学习首创。

F为原62维工程/早期容量统计；S为F加180维从同一可见波形提取的充放电分段统计。波形W保留电压V、电流A、充/放电累计容量Ah，未除以每周期峰值；150充电+150放电采用相位内记录坐标，不是SOC或物理时间。预算按前100个保留列表位置，不按EOL比例；原始cycle_number另记。FIT-only全局通道缩放可逆，保留电芯间幅值与退化趋势。

四个小网络参数为8865/8753/8473/8753，差异<5%；更新次数与selection机会相同。CNN约3.536M MAC/电芯、统计MLP约8800 MAC，不能声称等算力；ET/Ridge也不能按神经参数量比较。波形-only是消融，核心条件比较为S+W对S-only及强F基线。

残差目标严格为FIT内3折OOF的log(y)-log(ET^{-fold}(F))，18个OOF森林、6个完整FIT森林和2个Ridge共26特征拟合；24神经拟合，合计50。完整FIT预测只用于select/calibration/development残差合成，未用in-sample伪残差训练。OOF身份与缩放审计留存。

## 开发MAPE百分数

| 来源 | 模型 | seeds | MAPE | seed标准差 | MAE循环 |
|---|---|---:|---:|---:|---:|
| HUST | ExtraTrees | 3 | 11.755 | 0.190 | 213.97 |
| HUST | Ridge | 1 | 14.598 | 0.000 | 252.05 |
| HUST | stats_mlp | 3 | 9.915 | 1.015 | 181.00 |
| HUST | wave_cnn | 3 | 11.904 | 1.386 | 219.03 |
| HUST | stats_wave | 3 | 9.535 | 1.084 | 172.08 |
| HUST | et_wave_residual | 3 | 10.236 | 0.439 | 192.81 |
| MATR | ExtraTrees | 3 | 11.318 | 0.329 | 125.32 |
| MATR | Ridge | 1 | 14.638 | 0.000 | 132.53 |
| MATR | stats_mlp | 3 | 11.339 | 0.149 | 117.81 |
| MATR | wave_cnn | 3 | 15.828 | 1.884 | 153.11 |
| MATR | stats_wave | 3 | 12.510 | 0.148 | 128.30 |
| MATR | et_wave_residual | 3 | 10.539 | 0.284 | 118.72 |

逐源逐seed及selection/calibration/development全部指标见metrics_by_seed.csv。Ridge只拟合一次确定性配置，未重复三次凑seed。

## 配对cell bootstrap

增益为baseline MAPE−candidate MAPE，正数更好；以下CI对同一批cell重采样，三seed在同一cell抽样上汇总，不把seed或周期当独立电芯。

| 来源 | baseline → candidate | 增益pp | 相对增益% | 95%CI pp | 正向seed |
|---|---|---:|---:|---|---:|
| HUST | stats_mlp → stats_wave | 0.380 | 3.83 | [-1.363, 2.171] | 3/3 |
| HUST | ExtraTrees → stats_wave | 2.220 | 18.89 | [-1.454, 6.288] | 3/3 |
| HUST | ExtraTrees → et_wave_residual | 1.519 | 12.92 | [-0.934, 4.005] | 3/3 |
| HUST | ExtraTrees → wave_cnn | -0.148 | -1.26 | [-3.628, 3.210] | 1/3 |
| HUST | ExtraTrees → stats_mlp | 1.840 | 15.65 | [-2.427, 6.470] | 3/3 |
| MATR | stats_mlp → stats_wave | -1.172 | -10.33 | [-2.858, 0.470] | 0/3 |
| MATR | ExtraTrees → stats_wave | -1.193 | -10.54 | [-4.179, 1.849] | 0/3 |
| MATR | ExtraTrees → et_wave_residual | 0.778 | 6.88 | [-0.531, 2.159] | 3/3 |
| MATR | ExtraTrees → wave_cnn | -4.510 | -39.85 | [-7.802, -1.401] | 0/3 |
| MATR | ExtraTrees → stats_mlp | -0.021 | -0.19 | [-2.326, 2.370] | 2/3 |

主门要求S+W对ET及S-only在两源均相对改善≥5%、至少2/3正向seed、配对CI下界>0、MAE/RMSE不恶化。原样保留此门；不按本轮结果重写。残差是次要诊断，不用其最优开发结果替换主模型。

主指标门通过：False；主单元完整：True；稳定性门通过：False。稳定性计数：{'HUST': {'stats_mlp': 0, 'stats_wave': 0}, 'MATR': {'stats_mlp': 0, 'stats_wave': 1}}。相对loss变化在接近数值零时可能不稳定，原始flag保留，不能据此把已经极低训练loss说成未拟合，也不事后改门强行晋级。

## 耗时、测试与限制

数据缓存79.360秒；模型阶段190.547秒；合计269.907秒。完整神经单元24/24，失败0。CPU2线程，未停止用户进程。11项新合成输入/OOF测试通过，198条开发记录可见前缀缓存成功，原文件size/mtime前后一致。

完整训练曲线、数值标签/预测、原始幅值曲线缓存与私有权重留local_private，不上传。新缓存SHA256与字段语义另存，未覆盖旧归一化缓存；工程特征缓存复用。19次checkpoint选择只用selection；少量selection电芯及已曝光development仍可能产生乐观选择，配对CI不是确认性显著性或外域保证。

普通逐周期标准化负对照和TS-InvConv迁移本轮未跑；本轮只覆盖最小50-fit幅值保留筛查，不能排除其他波形表示、网络容量或任务上的增益。当前结果不授权继续堆模块或换门槛；下一步应按本轮证据单独决定。
