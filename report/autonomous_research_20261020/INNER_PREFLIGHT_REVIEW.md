# 固定 C-inner 推理阶段独立执行前审阅

日期：2026-10-21。状态：**PASS_PREFLIGHT_SCOPE_AND_IMPLEMENTATION_ONLY**。只读复核新协议、独立脚本、人工测试及验收身份；未运行真实 prepare/freeze/predict/score，未打开真实 inner 数组，未新增训练或修改冻结 source 文件。

**结论：最终版本没有发现阻止本登记阶段冻结的未解决问题。真实执行仍必须等待全部 source 完成、独立复算和新阶段提交/锁通过；本审阅不是门槛已经满足或 inner 已完成的证明。**

## 本次核验的最终身份

|文件|实测 SHA256|
|---|---|
|`scripts/run_autonomous_capacity_baseline_inner.py`|`c87b35c752cb7b2154a74f1615ee250031a17c9340c8ce0d0aaa60c980972969`|
|`tests/test_autonomous_capacity_baseline_inner.py`|`83b5a10edaf6a90109c4f9aea6cc99ddf25c914560458a2298b0fc625a328257`|
|`BASELINE_INNER_PROTOCOL.md`|`e50058c620855a6ecfcb841a09ec8dbcb2fa3a503b3a7c74a0763c378b43f7dd`|
|`INNER_ACCEPTANCE.json`|`355381f3d49e1b0d230926bc022fad79ba1e21760d150057f9dcd2da20a61e55`|

验收记录中的代码/测试/协议三项 hash 与本次实测全部一致。记录为最终 10/10 人工测试通过、optimizer 更新 0、真实 inner 数组解码 0；人工 forward 与较早失败/集成修订有单独记账。本人核读测试和记录，未重复运行测试，故不称第三方重跑通过。

## 冻结选择、信息和顺序

1. `source_gate` 在 prefix 数组解码前要求 60 个原 source 单元完成及原独立复算 PASS，并核原锁、receipt、参数工件、复算输入/输出和 Ridge 选择哈希。新脚本不修改旧锁的 source-only 权限。
2. 推理清单固定为 32 个 source 选中神经 checkpoint、4 个 source 已选 Ridge alpha、8 个函数预测，共 44 包。无 optimizer、backward、fit、校准或 inner 重选路径；OLS 局部斜率计算作为预测消耗披露。
3. prefix 只显式解码 `S`、`soh_encoded`、`z100`、`ids`、`domains`。源/未来文件字节哈希并非解码标签；不得将此表述为从未读取未来文件字节。域和 ID 仅私有对齐，不进入模型 forward。
4. 最终新增的 ID guard 从同任务、哈希绑定的 train/val NPZ 只解码 `ids`，拒绝 inner/train、inner/val 和 train/val 交集，并验证唯一性/数量。不声称跨任务训练集和评估域全局独立。
5. 神经恢复核原 source 锁、task/arm/seed、epoch、初始化、训练/验证/scaler 和选中 state 身份；eval 与 no_grad 对齐原 evaluator，不恢复优化循环。函数真实返回值 tuple 已正确拆包，Ridge 仅复用 source 参数。
6. COMPLETE 仅核哈希后跳过；非空未完成目录、FAILED/RUNNING 不自动重新 forward。恢复或源文件变化不能变成隐藏重新训练/推理。

## 标签解码与发布屏障

44 个预测包内容不含未来标签/mask，冻结清单绑定全部 receipt 和私有预测包 hash。`score_all` 在实例化未来 `target`/`mask` 前要求全部 44 包完成，并核显式 40 位提交中的屏障字节及专用分支远端祖先关系；使用明确的 PCSA HTTPS 地址，不读取错误 origin 来决定发布目标，不改 remote。

评分不调用模型 forward；所有模型保留同一 cohort、原评分支持、MAE 主指标及 MAPE/RMSE、时距和误差分量。评分复用 source 阶段独立 NumPy 实现，不伪称新增第三套独立计分实现；全部模型与比较预定，不按 inner 数字选新模型。

## 科学表述与边界

协议明确这是既有已暴露 C-inner 的风险描述，保留 source 任务重叠、两种子并非独立电池和长距离支持差异。C 仍是提供记录的容量代理，不能写成标准 RPT 健康；不能跨旧 L 归因、否定 RAW 信息、识别物理因果或宣称达到会议录用标准。未来标签只用于固定评估和离线分解，不用于部署路由或重新选模。

**优势：**source 选择固定，44 包先冻结再统一评分，恢复/发布与信息边界可核。**风险：**人工验收不能代替实际数据身份与运行门槛；历史开发暴露不会由新锁消失；真实执行与最终聚合仍须按工件独立复核。

**置信度：**上述代码路径、最终文件身份和科学范围审阅为高；真实 inner 执行尚未在本审阅中发生，其完成状态和效果不作判断。outer 继续为 0。
