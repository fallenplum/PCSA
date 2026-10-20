# 执行前更正账本

2026-10-21。所有更正均发生在首次真实TabPFN context/forward之前，不删除旧制品，不增加真实拟合预算。

1. 安装阶段：首个venv的ensurepip失败（原始子进程详细stderr未捕获）；保留目录。后续配置重写重复CR导致退出103，已定位并改用LF字节写入。首次pip安装成功，共享环境版本未改变。详见ENVIRONMENT.json。
2. 首次纯人工prepare生成`qualification/QUALIFICATION_LOCK.json`，SHA256 `5d84d8a125d3585dd166db5b44a9d1d27dc32234a3524f81208eb4ad16d39433`，仅有人工数组和锁，**从未执行TabPFN**。执行前发现失败快照把“已冻结参数”写为固定True；将改为实际冻结计数派生。旧prepare锁及数组保留为未执行，后继另用`qualification_v2`，不是覆盖旧身份或失败后重新拟合。
3. 控制器首次mock验收为1通过、3个临时目录fixture错误：系统sandbox临时根无可写目录。没有执行Git、模型或网络。随后只将pytest临时根改为新的工作区私有目录，测试算法和控制器不变；实际重验结果单列。该错误不计为正式context失败。

原144/99-fit代码、锁、结果和STOP不变；真实source标签、额外8例及最终outer在本更正阶段均未读取。人工准备与mock调用不等于模型验收成功。
