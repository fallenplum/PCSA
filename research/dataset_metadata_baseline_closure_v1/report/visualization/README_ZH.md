# 统一性能和轨迹可视化

## 计算合同

后端固定为Python/Matplotlib。`FIGURE_AND_SCORING_CONTRACT.json`登记候选资格、主指标顺序、六窗口、source-only范围诊断、anchor分解、选样和输出边界。

最终显示SR-111与完整有效baseline池中十域等权MAPE最低的五个模型。三个种子为31415、2024、1234。先对同电池种子风险平均，再域内电池平均，最后十域等权。全有效候选排序和不满足完整认证的候选原因同时保留。NORM、FUSE和SR结构消融使用独立角色，资格筛选会排除这些角色。

每个候选需要完整30个评价单元，逐单元核对预测归档、评价回执和原source选模链。允许直接验证原始seal到fit及selected权重的链，也允许复用已有独立认证manifest中的回执SHA。SambaMixer需要完整30个单元共同适用的最终数值实现认证。

独立评分复用原FP32 native解码，再以FP64累积。评分支持严格使用原mask、provided-record坐标大于等于101及真实SOH大于0.01。保持预测值原样，并核对同一fold的电池集合、标签、mask、scaler和anchor标签身份。

## 运行入口

1. `discover_paths.py`只在明确传入的实验根目录中查找已知路径模式。它读取回执JSON和NPZ成员名，不解码目标数组。结果含私人绝对路径，应保存在私有目录。
2. `prepare_manifest.py`按真实回执和SHA匹配预测文件，恢复source选模认证链。未被发现的路径列入pending，原研究有效性保持原审计结论。
3. `run_visualization.py`先认证清单，再读取正式预测并独立复算。`--manifest`指向私有清单，`--public-root`指向本轮公开汇总目录，`--private-root`指向授权私有归档目录。默认生成29例图册、576块完整图册与576张PNG。大图册可通过登记的`--skip-private-atlas`或`--skip-all-png`选项暂缓，仅用于工程调试。
4. `test_pipeline.py`运行有限合成验收。`probe_existing_unit.py`运行一个已认证正式单元的数组复算验收，结果明确标注为有限单元验收。

清单schema的主要字段如下。

```json
{
  "schema_version": 1,
  "final_candidate_pool_sealed": false,
  "domains": ["CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR"],
  "seeds": [31415, 2024, 1234],
  "cohort_manifest": {"path": "private manifest path", "sha256": "..."},
  "source_query_support": {"path": "source-only support metadata", "sha256": "..."},
  "models": [{
    "name": "SR-111",
    "role": "main",
    "status": "CERTIFIED_COMPLETE",
    "algorithm_identity": "bound protocol identity",
    "units": [{
      "fold": "CALCE", "seed": 31415,
      "archive": {"path": "private target archive", "sha256": "..."},
      "receipt": {"path": "original target receipt", "sha256": "..."},
      "output_role": "target",
      "algorithm_identity": "bound protocol identity",
      "source_selection_certificate": {"path": "existing independent authentication", "sha256": "..."}
    }]
  }]
}
```

`source_selection_certificate`也可替换为原始`source_selection_seal`和`fit_receipt`两个带SHA的路径。清单准备器保持`final_candidate_pool_sealed=false`，最终全部候选到齐后由总验收明确封存。

历史十种子导出的`status=PASS`认证也可复用，其每单元描述必须同时匹配原evaluation receipt、target archive、selected checkpoint和source seal的SHA。Samba新增数值规则的认证要求`status`为PASS或COMPLETE、30份目标回执SHA完整匹配，以及共同的`numerical_algorithm_sha256`。用户批准记录保留为授权证据。

## 图与统计含义

- 公开图包括全部有效候选排名、十域风险、六窗口风险、同电池近远端、source可监督范围内外及合法anchor/变化量分解。
- 真实anchor采用独立保存的`learned_anchor`与`anchor_label_encoded`，并要求`anchor_capacity_state==1`。第101条query不承担第100条anchor的角色。
- 误差分解同时保留起点误差、未来变化量误差、去均值轨迹误差及MSE交叉项。真实anchor或真实变化量替换属于离线oracle诊断。
- 次要范围阈值直接使用冻结source-train K100有监督query最大坐标。目标标签只参与对应原支持上的评分。
- 私有示例按固定salt与真实电池ID的SHA排序，每域前三块，UL_PUR两块，共29块。选样不读取误差。
- 私有轨迹画三个种子预测均值及最小到最大范围。阴影描述三个已训练模型的变化范围。真值的mask空洞保持断线，预测曲线在展示范围内连续绘制。
- 图中的横坐标始终为provided-record，纵坐标为native SOH。

## 当前验收与待接续

`SYNTHETIC_ACCEPTANCE.json`记录16项有限测试通过。`LIMITED_REAL_ARRAY_REPLAY.json`记录一个真实5电池单元的六窗口复算，最大指标差为0.0。

`existing_validated/`已完成12个现有模型、360个单元的全数组复算，最大指标差0.0，并保存17类公开图的51个SVG/PDF/PNG文件。E盘私有交付已包含29例5页图册、576块96页图册及576张PNG。新增source适配模型的目标结果将通过同一入口更新。

`public_trajectory_and_metadata.py`可单独重建十域聚合轨迹及元数据-风险并列表。主入口`run_visualization.py`也已接入该步骤。`PUBLIC_TRAJECTORY_ADDENDUM.json`登记n(h)≥2的均值展示规则与完整支持数保留，不改变主评分。

`draft_existing_aggregates/`中的三组图来自已经完成的历史聚合结果，明确标注最终扩展候选池尚待完成。它们没有替代最终统一数组验收。当前草图动态选中的五个模型为Mamba3-Flow、Vanilla-Mamba2-Flow、BatteryMFormer-VIQ、IC2ML-VIQ和iTransformer-VIQ，最终排序仍由完整新结果决定。

逐电池数据、预测、指标、选样真实标识及图册进入私有E盘归档。公开汇总只含模型、域、种子、支持数、聚合统计和认证哈希。

优势是候选筛选、评分和绘图共用一份机器可读合同，保留全候选、负向来源和不利时距。局限是历史目标域已有研发曝光，按目标成绩选图中五个baseline属于描述性展示，缺少独立泛化确认。种子范围和域间差异也不能直接说明某个物理因素的因果作用。
