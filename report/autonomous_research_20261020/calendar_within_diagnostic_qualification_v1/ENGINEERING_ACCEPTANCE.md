# 首次真实字段读取前的验收

2026-10-21。实现作者完成纯人工验收，根代理审阅完整新增脚本/关键测试并实际执行CLI帮助和identity；另由方法代理审协议、能源代理独立审字段与执行路径。**此记录生成时真实prepare/build均未启动，新增字段解码0、模型调用/拟合/优化更新0。**

## 最终执行身份

|文件|原字节SHA256|
|---|---|
|qualify_calendar_within_diagnostic.py|73f534e4e3d9690061c5307e36314e6b2e3f5891fffb61a15d21a346e995eaa6|
|test_qualify_calendar_within_diagnostic.py|234d074cb37be17eab15f04ab9bd13b3589a1d9c9289cafdd10bfd811c441f72|
|PROTOCOL.md|a7c74b8e2203f46c8deacb9b2ac4a234b4e0ef1165a819823ef79e9c28a357d4|

三个新增执行身份文件均为LF。复用data绑定与旧Cursor模块哈希由identity实际核对，通过；没有修改旧文件。

## 实际测试与审查范围

实现作者在本worktree实际执行：

1. `python -m pytest tests/test_qualify_calendar_within_diagnostic.py -q --basetemp .cache/autonomous_research_20261020/calendar_within_diagnostic_artificial`：15 passed，0.66秒，退出0。
2. 随后仅增强共同字段不一致时的工件持久化，执行 `python -m pytest tests/test_qualify_calendar_within_diagnostic.py -q -k "prepare_only or bad_common" --basetemp .cache/autonomous_research_20261020/calendar_within_diagnostic_failure_persistence_artificial`：2 passed、13 deselected，0.51秒，退出0。

共15个不同测试、17次测试case执行，不称17个不同测试，也不声称修改后完整suite重新运行。实际Python为既有tslib环境，无安装或新依赖。stdout依据工具执行回执记录，未另保存为测试日志；上述basetemp保存人工工件，不伪装真实数据或stdout日志。

测试用人工两cell缓存与future poison，验证不解码整column/未来行/其它列，固定key映射及重排、缺失不补位、无效/容器mask、共同第三D一致性与失败持久化、一次claim及错误角色/身份拒绝、响应和支持聚合。人工prepare/build不计真实入口或源观测；没有优化器/模型。

根实际CLI `--help`退出0，identity退出0，确认真实新private/public目录均尚不存在。方法代理审原协议无科学/信息预算阻断；能源代理审完整脚本/测试无字段或路径阻断。最后协议仅将“未授权下一矩阵”澄清为“本阶段未登记/未执行，用户自治授权仍有效”，读取范围、统计、预算和代码均未改变，根随后核最终identity为上表。

独立审查明确：D0不是储后即时放电、C_CV不是CV-only；5个描述量不等于预测增量；480槽并非独立电池；source绑定的全部旧工件哈希不等于解码未来标签；额外列容器mask=false，共同第三D不一致才触发合同停止。审查均没有新增真实数据读取、重测或模型调用。

下一步先提交上述代码/协议、prepare生成锁并推送核远端，之后才单次真实build。当前验收不预支实际字段支持或build成功。
