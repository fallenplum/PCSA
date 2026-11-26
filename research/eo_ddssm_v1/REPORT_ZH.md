# EO-DDSSM V1 当前执行报告

## 状态
本轮正式实验未完成，状态为 BLOCKED。任务书要求的 16 个 source-selected 单元、统一 target 评分和机制结论均未完成。

## 已完成
- 从本地已核验的最新相关提交 372a151d1bd3351b33837cc4f73287a9e1e9419 建立 codex/eo-ddssm-v1。任务书指定的 9796f7ebe6a6d315e845884c0b7b5257a6fee36f 在本地仓库不存在，已写入执行锁。
- 保留 ISU_ILCC/MATR、2024/1234、M00/M10/M01/M11、provided-record VIQ 合同和 source-only 选择字段。
- 完成一个真实 source 单元 ISU_ILCC__M00__2024。
- ISU_ILCC__M10__2024 只运行到中断前的部分更新，没有选中权重，不计入完成。
- 真实数据有限 forward/gradient 检查、qref/point-mask 几何 helper 的代码验收已保存。

## 阻塞原因
当前可训练路径使用了记录级向量化观测近似，虽然计算了 q/u、记录级 dt、预测电压和创新，但没有完成任务书要求的逐点 64 结点共同支持参考、逐点 V_prior → innovation → L 闭环扫描、遮挡一致的 U_ref 构造。observer.py 中的逐点参考实现目前只用于小规模正确性核对，尚未接入正式训练内核。继续使用当前路径并不能支持 EO-DDSSM 的正式机制结论，因此已停止源训练，未读取 target 标签。

## 不能写出的结论
当前不能报告 M11 相对 M00 的预测收益，不能报告跨域泛化，不能报告四臂因素交互，也不能把已完成的单元称为 16 次正式实验。

## 后续必要工作
先将 observer.py 的逐点几何、参考插值和闭环反馈接入训练路径，并补齐前缀隔离、隐藏 V 不回灌、真实 source 梯度和完整 source seal 验收，再从同一新分支重新执行 16 个单元。

