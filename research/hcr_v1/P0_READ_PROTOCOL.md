**HCR v1：源域缓存资格读取协议，2026-10-23**

本轮来自用户提供的《PCSA：健康坐标反馈残差网络研究方案v1.0》，是待验证结构。母仓固定 base 为 `0d7ced3792f555cec10cda69c512bce9ad008246`，独立分支 `codex/hcr-v1`。旧分支和旧 DONE/预测/结果不覆盖。P0/P1 与通过后的最多20次 source-only P2 是授权范围，P3/P4/Mamba/参考一致性不在范围。

数据定位为 **L-retrospective**：复用原 701 电池容器中的 576 节 Li-ion 子集，沿用 paper_lodo_v1 哈希成员和两套 HUST/Stanford_2 划分。本阶段不清洗、更换为C、不按结果删Tongji。旧报告仅证明终端缓存接口的有限不变性；Tongji修复函数存在可达未来依赖反例，未认证原始测量全过程因果性，也未证明所有真实缓存受影响。不得以共享风险推断风险抵消。

固定语义来自原源码：VIQ顺序 V/I/Q，舍弃第四合成坐标；stored SOH 与目标均为 `(SOH-.8)/.2`，新模型边界转native并重新mask；旧 CPTransformer 为每圈6个MLPBlock、1层历史attention，不是6层历史attention。历史head有闲置参数，HCR不以闲置head充容量。

旧入口 run_main 即使 validation_only 仍构造test_loader，run_paper_cell随后会自动打开outer。因此新入口独立实现，严禁调用旧训练主程序和整库Dataset加载。旧point reduction为有效点pooled encoded MSE；grad_clip虽有CLI flag但未实际调用，AMP为FP16；这些差异须写入正式锁，不能凭flag推断执行行为。

**本次唯一数值读取范围**：先核不透明容器SHA与两份实际split文件SHA，允许解析split身份元数据；读取三项字符串身份字段 battery_id/chemistry/canonical_dataset_id 用于验证角色，随后仅将这两折train/val行的 cycle_attn_mask、trajectory_mask 解释为数组。不读取 cycle_curve_data、soh_input、soh_trajectory、预测、权重，亦不做模型forward/训练/损失/风险评分。旧INDEX所列split文件SHA已滞后，使用实际文件身份，同时必须验证成员仍符合seed20260908原哈希规则。

压缩NPZ以逐成员、逐选择行方式读取：可遍历/解压跨过未选行的容器字节，但不把未选outer数值行转换为数组。容器整体字节哈希也会读取其字节，因此仅声明“outer数值行解码0”，不声明“outer文件字节读取0”。身份元数据可包含outer名单，不进入部署forward。

真实mask检查范围仅为本次两折source行：历史100个可见槽必须全有效；原corpus复制K100样本，因此stored目标mask应为 `[100,record_end)` 的连续真区间、终点>100，而不是从0为真。检查其内部有孔、非二值或缺前缀时记录具体私有失败成员并 **STOP_STORED_MASK_CONTRACT_INCONSISTENCY**，不修mask后仍称原合同。旧adapter在K<100会把支持扩展成 `[K,record_end)`；本次只读mask不能证明这些额外早期标签的有效性，后续源输入资格必须核验原目标前100与已观测SOH的一致性和有限性，否则停止。record_end不称真实EOL。本检查不代表重新完成全面数据审计。

本地保存源角色、失败成员、读取计数和完成身份；公开仅哈希、计数、合成测试和匿名结论。四个旧CPTransformer source-validation数组先只清点存在性与manifest；后续若要解析，必须先完成训练成员/重绑定证据及数组字段/身份的另行定向资格，绝不以缺数组重训180组。任何outer预测仅限路径存在性清点，不解码。

读取代码与合成边界测试冻结后，以一次独占claim执行，失败保留不自动重试。优势是使用最少字段确认旧训练mask合同能否复用；风险是只能验证现存缓存与源角色，不解决旧原始加工因果性。P0通过不证明模型有效，P1最多200次optimizer更新另有全局账本，正式P2启动前再冻结全部代码/初始化/数据/配置/预算。
