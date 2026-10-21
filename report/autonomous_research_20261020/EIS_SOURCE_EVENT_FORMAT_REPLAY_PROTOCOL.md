# EIS同缓存格式重放：V2独立协议

2026-10-21。仅因V1明确的末空导出列解释错误而立项，不是统计结果不利后的换数据/救援训练。V1的36完整CRC均通过、原始字节合计3,344,570B、数值解析尝试0，全部失败均在第二行宽校验；V1冻结文件与回执不修改。

## 唯一修正与来源

必需schema维持GCPL六列`time/s,Ecell/V,<I>/mA,Capacity/mA.h,P/W,ox/red`、GEIS四列`freq/Hz,Re(Z)/Ohm,-Im(Z)/Ohm,time/s`及原表头末空声明列。数据行可以包含恰好六/四个必需字段，或这些字段加恰好一个显式末空字段；两者同义。不得补必需值、截去额外非空字段、吞空行、换单位、接受NaN/Inf或按数值选择格式。

只复用V1原固定36个`.raw.bin`、旧私有selection/lock/receipt；prepare须核全部完成的CRC标记、长度及各raw SHA、固定两source/8cycle和原代码身份。总复用字节上限仍32MiB、单2MiB，实际仍应为3,344,570B。不开ZIP、不重新下载/重读成员，不增加电池、block、窗口或source标签。

新脚本与测试独立文件。可导入冻结V1的`member_statistics`及`compare_events`，先绑定V1脚本SHA `71d82beba5390a5d6f844846eca07f9be952e114f24018f93f86b426e256d66c`；不得调用其`run`/`parse_rows`/ZIP读取路径。V1私有最终回执固定SHA `9f29b3eb8fcf7419d5468bb19c307f8860f74de351cfd2e308fc83fcc09e09a3`，private lock SHA `ea307ddf2de84fa282ee1d6263b7d5a7f35c01deef08d9bf67334f951fd405a9`。

## 验收、执行与解释

先以纯人工fixture验证带/不带末空两格式均可、必需字段缺失及额外字段拒绝、原单位/符号/行序不变、身份变化在解析前阻断、失败保留原8cycle且不补选。只运行一次prepare/run，CLAIM后失败不得自动重放；脚本/测试/协议身份与匿名锁在run前发布并核PCSA远端。

事件/频率/积分定义全部继承V1协议，不按结果调整容差或修时钟；失败逐成员保留并继续原集合，私有保存数组/统计，公共只匿名汇总/状态/hash。原始容量值、个体身份和路径不公开。

新增模型fit/context/forward/优化及新ZIP成员读取均0；数值解析将单独计入V2，不能保留“全程numeric0”的过时说法。通过只认证这两源首4cycle的有限数据解释，仍不能证明全资源可建模、全球时钟、事前命令、标准健康或模型创新。正式训练预算仍未登记。
