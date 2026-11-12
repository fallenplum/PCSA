# Mamba3 Direct十域实验与统一比较

30次正式训练、30份source复算和30份target评价全部完成，99,800次成功更新。与旧360单元合并后的390份数组已独立复算，最大native指标差为0。

[最终中文比较报告](comparison/FINAL_COMPARISON_REPORT_ZH.md)给出13个完整模型、实际最强五、逐域逐种子、六窗口、同电池近尾、anchor与变化量以及权重敏感性结果。[完整运行成本和归档说明](results/direct_execution/README_FINAL_RUN_ZH.md)记录本轮执行。

部署输入保持前100条加工记录VIQ及point mask。LODO划分、576电池、合法标签、scaler和31415/2024/1234三种子沿用原协议。100物理循环身份尚缺逐电池认证。

Direct全轨迹十域等权MAPE为6.061434%，原Mamba3-Flow为6.267302%，SR-111为5.547768%。Direct相对Flow改善五域、恶化五域；五个固定分窗的域等权MAPE均更高。全部576电池等权下TimeMixer++为5.801982%，SR-111为7.221329%。

原登记README保存在report/REGISTRATION_README_ZH.md。PUBLICATION_INITIAL_QA描述注册提交4f3d2a8的历史文件集合，当前文件身份以本目录PUBLISH_MANIFEST为准。原科学代码、SPEC、执行锁及回执保持各自认证版本。

比较评分的完整共享源码和固定合同已保存于comparison/shared_scoring，保持原字节。使用run_combined_scoring.ps1时可将其作为ScoringRoot。网络与数据恢复步骤见DEPENDENCIES_ZH.md，运行仍需本地私有数据和认证初始化。

完整checkpoint、逐电池标签、预测、mask、标识和日志均留私有E盘归档。十域电池材料、温控、工况与缺失来源见同仓库dataset_metadata_baseline_closure_v1交付。
