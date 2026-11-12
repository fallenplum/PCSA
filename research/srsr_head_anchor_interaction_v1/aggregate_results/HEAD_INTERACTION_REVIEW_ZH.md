# SRSR × 预测头与anchor短路径结果解释审核

本审核读取认证后的270个评价单元公共聚合表及评分代码。审核过程新增训练为0，target预测数组解码为0。全轨迹主评分包含固定576块电池、十个LODO目标域和31415、2024、1234三个种子。

统一source-backend重放的私有归档receipt已实际读取并核验文件SHA。认证记录包含176/176单元逐位一致、额外优化器更新0、729个已验证归档成员。此次解释审核只读取该证书与聚合表，未解码strict预测数组。原270评分继续成立。

## 主结果与交互方向

先平均同一电池三个已拟合种子的风险，再做域内电池平均及十域等权。下表MAPE采用百分数，比较差值采用百分点。三种子风险平均独立于预测集成。

| 模型 | MAPE % | native MAE | mean-cell-seed RMSE |
|---|---:|---:|---:|
| SR000-FLOW | 6.298681 | 0.057685 | 0.061796 |
| SR000-DIRECT | 6.169506 | 0.056627 | 0.061548 |
| SR000-QUERY | 6.495710 | 0.059276 | 0.063466 |
| SR111-FLOW | 5.547768 | 0.050734 | 0.054560 |
| SR111-DIRECT | 5.990529 | 0.054992 | 0.059851 |
| SR111-QUERY | 6.084665 | 0.055508 | 0.059706 |
| SR111-AnchorRaw | 5.841269 | 0.053545 | 0.057283 |
| SR111-AnchorDeep | 5.728256 | 0.052451 | 0.056217 |
| RLinear-VIQ | 8.187245 | 0.073912 | 0.080653 |

当前登记交互统一定义为

`I(Flow, Head) = [R(SR000-Flow) − R(SR111-Flow)] − [R(SR000-Head) − R(SR111-Head)]`

正值表示SRSR带来的风险下降在Flow下更大。SRSR在Flow、Direct、Query下的平均MAPE增益分别为0.750913、0.178977、0.411045个百分点。

| 主交互 | 均值 pp | 95%条件区间 | 97.5%校正条件区间 |
|---|---:|---|---|
| interaction_flow_vs_direct | +0.571936 | [0.402342, 0.739216] | [0.386365, 0.756938] |
| interaction_flow_vs_query | +0.339868 | [0.184004, 0.474624] | [0.161313, 0.493248] |

两项主交互的校正区间均位于零以上。校正范围仅包含全轨迹MAPE的两项登记交互。区间使用固定各域内10,000次配对电池bootstrap，随机种子20261112，不覆盖完整训练随机性、历史种子选择或新来源的不确定性。

## 种子与来源反例

| 主交互 | seed31415 pp | seed2024 pp | seed1234 pp |
|---|---:|---:|---:|
| interaction_flow_vs_direct | +0.571902 | +0.662794 | +0.481113 |
| interaction_flow_vs_query | +0.800698 | +0.270785 | -0.051878 |

Direct交互的三个种子十域均值均为正。Query交互在seed1234为负，因此Query比较的重复性弱于Direct比较。总体上SR000的Direct优于Flow，而SR111的Flow优于Direct。这一排序翻转只描述三种子聚合均值。

| 来源 | Direct交互 pp | Query交互 pp | SR111 Flow优于Direct pp | SR111 Flow优于Query pp |
|---|---:|---:|---:|---:|
| CALCE | +0.339230 | +1.296134 | +0.345123 | +0.924501 |
| HUST | +1.806620 | -0.063865 | +1.842730 | +1.808898 |
| ISU_ILCC | -0.114017 | -0.260026 | -1.843113 | +0.343850 |
| MATR | +0.915366 | +0.631655 | +0.552361 | -0.189429 |
| MICH | +1.087929 | +1.303361 | +0.961699 | -0.244351 |
| RWTH | +0.502432 | -0.459956 | +0.569945 | +0.477303 |
| SNL | -0.059682 | +0.587482 | +0.472711 | +1.041964 |
| Stanford_2 | +0.032291 | +0.006903 | +1.168139 | +0.176646 |
| Tongji | -0.182615 | -0.056026 | +0.591890 | +0.941503 |
| UL_PUR | +1.391813 | +0.413022 | -0.233875 | +0.088088 |

Direct交互在7个来源均值为正，Query交互在6个来源均值为正。SR111-Flow相对Direct在ISU_ILCC恶化1.843113个百分点、UL_PUR恶化0.233875个百分点。相对Query在MATR与MICH分别恶化0.189429和0.244351个百分点。ISU_ILCC的两项交互、Tongji的Direct交互及RWTH的Query交互的逐域95%区间均处于负侧。

逐域三种子同向的范围更小。Direct交互仅HUST、MICH、UL_PUR三域在三个种子均为正。Query交互仅CALCE、MICH、UL_PUR三域均为正，ISU_ILCC三个种子均为负。CALCE仅5块电池，UL_PUR仅2块电池，须保留支持数。

描述性删一域后，两项交互的均值仍为正。这一检查与已使用的开发数据共享观测，不构成独立确认。

## 时距与共同电池支持

坐标沿用provided-record偏移。未来窗口的支持数随时距变化，因此不同窗口总体均值包含队列变化。

| 窗口 | 来源/电池 | Direct交互 pp及95%区间 | Query交互 pp及95%区间 |
|---|---|---|---|
| full | 10/576 | +0.571936 [0.402342, 0.739216] | +0.339868 [0.184004, 0.474624] |
| near | 10/576 | +0.571185 [0.375816, 0.760737] | +0.621412 [0.372244, 0.832747] |
| mid | 10/566 | +0.475777 [0.385906, 0.562600] | +0.359288 [0.225577, 0.472310] |
| far800 | 8/404 | +0.429558 [0.285581, 0.564438] | +0.111378 [-0.217814, 0.368335] |
| far1000 | 8/404 | +0.444739 [0.293405, 0.584712] | +0.078893 [-0.239367, 0.338839] |
| tail | 5/117 | +0.060417 [-0.366554, 0.495561] | -0.316761 [-0.683818, 0.019364] |

Direct交互在近、中、501–800及501–1000窗口保持正的95%区间，尾部区间跨零。Query交互的两种远端窗口及尾部区间跨零，尾部均值为负。由此可保留有限时距的交互证据。

近端与1001–5000尾部共同支持仅117块电池，来自HUST44、ISU_ILCC46、MATR15、SNL5、Stanford_2 7。所有九组使用这一相同集合。Flow对Direct的电池等权near MAE改善0.004849、tail MAE恶化0.023363，42/117块电池的近远端改善方向冲突。五个有支持来源等权后tail差值为−0.000983。该尾部比较不能代表全部十域。

全轨迹MAPE中，Flow对Direct改善476/576块电池，对Query改善356/576块电池。ISU_ILCC对Direct仍有81/142块改善，但域均值恶化，说明个别恶化幅度足以改变域均值。

## Anchor短路径与误差分解

AnchorRaw和AnchorDeep均端到端联合训练。相对原SR111-Flow，两个新增分支的全轨迹MAPE分别恶化0.293501和0.180489个百分点，其差值95%区间均位于恶化侧。两个方案在三个种子的总体MAPE均恶化。Raw也劣于同参数Deep控制0.113012个百分点。

Raw分支存在局部收益，RWTH改善47/48块电池并改善域均值0.279732个百分点。与此同时HUST 0/44、MICH 0/30、Stanford_2 1/101、MATR2/103改善。该来源异质性须与总体负结果共同保留。

以下分解只覆盖有合法anchor标签的564块电池，主评分继续保留576块。误差满足`trajectory MSE = anchor MSE + change MSE + 2 E(anchor_error × change_error)`，各分量按相同域及电池口径聚合。MAE不满足对应的可加恒等式。

| 模型 | anchor MAE | change MAE | anchor MSE | change MSE | cross项 | trajectory MSE |
|---|---:|---:|---:|---:|---:|---:|
| SR111-FLOW | 0.053139 | 0.028839 | 0.00466145 | 0.00253566 | -0.00206603 | 0.00513108 |
| SR111-DIRECT | 0.059064 | 0.030097 | 0.00530583 | 0.00208206 | -0.00183608 | 0.00555180 |
| SR111-QUERY | 0.057988 | 0.028148 | 0.00541922 | 0.00307851 | -0.00237399 | 0.00612374 |
| SR111-AnchorRaw | 0.054790 | 0.027716 | 0.00496208 | 0.00245319 | -0.00180856 | 0.00560672 |
| SR111-AnchorDeep | 0.053983 | 0.028201 | 0.00479161 | 0.00248169 | -0.00192438 | 0.00534893 |

Direct减Flow的trajectory MSE差为0.000420722。其中anchor MSE贡献+0.000644378，change MSE贡献−0.000453599，cross补偿贡献+0.000229943。Flow的change MAE较低，但change MSE较高，因此不能将其整体优势全部归因于更准的相对退化变化。

Raw的anchor MAE从原Flow的0.053139升至0.054790，Deep也升至0.053983。当前实现未支持短路径改善起点的假设。两个短路径的change MAE略降，与anchor及补偿变化共同决定最终轨迹风险。

## 可写结论

- 在固定576块电池、10LODO和三个已拟合种子的条件评价中，SRSR的平均收益依赖预测头，Flow对应的收益高于Direct和Query。
- 两项登记的全轨迹MAPE交互经两比较Bonferroni校正后仍为正。Direct交互的三个种子均值同向，Query交互在seed1234反向。
- SR111-Flow在本轮九组的全轨迹十域等权MAPE、MAE和RMSE均值最优。逐来源、逐时距及逐电池存在明确代价。
- 新增原始尺度anchor短路径与同参数Deep控制均未改善原SR111-Flow，当前不支持将该短路径作为主模型替代。
- 两个交互的描述性删一域均保留正均值，结果同时伴随来源异质性和长时距不确定性。

## 解释边界

- SRSR与解析Flow存在已证实的物理或Mamba专有协同机制。
- 解析Flow公式本身已被单变量因果隔离，或所有来源、种子、时距均受益。
- Flow比Direct更准完全来自未来变化量学习。MSE分解显示Flow的变化量MSE更高。
- 原始尺度anchor短路径已修复起点误差，或anchor误差足以唯一解释域间表现。
- 三个历史选择的种子和已开发曝光的十来源构成独立盲测或覆盖完整训练随机性的泛化证明。
- 尾部117电池的结果可外推到全部576电池，或把provided-record坐标称为已认证物理循环。
- 两项主交互的校正区间覆盖全部指标、窗口、域和辅助比较组成的检验族。
- 真anchor或真变化量替换必然给出误差上界。两类误差可能相互抵消，替换可破坏补偿。

## 工程与统计审核

源执行独立审查覆盖176个新增单元、593,200次成功更新、430对相同fold/seed公共更新前缀。全部17字段匹配，采样顺序及监督分母复核通过。Direct的60条原receipt含`direct_head_parameters=0`默认值缺口。实际头含16,512个参数且均有非零梯度，派生认证已保留原receipt身份。

Flow、Query、Direct总参数分别为100,525、100,517、114,285。Flow和Query利用16维状态及相关动力学参数，Direct读取128维summary并输出128个残差。头的输入、瓶颈、函数类与训练梯度路径同时存在差异。这套2×3设计支持预测头方案下的SRSR增益差异。对解析Flow公式的纯因果解释仍需额外证据。

条件统计交互的证据置信度为高。跨所有来源、种子及时距的一致性证据置信度为低。物理机制或纯Flow公式解释的证据置信度为低。十域存在历史研发曝光，三个种子经过历史结果选择，该限制适用于所有条件区间。

## 证据身份

原270 manifest SHA256为`06c61fde2c6693790089fdb000759f7775178eb0a7ed1ecbc97716b29a92f8e2`。评分代码SHA256为`2ad816dac9e4eeffc11c2401167608c151acf1684adb8124e464a8589e8a3d41`。下列路径均为本任务相对路径，文件SHA逐项保存在同目录JSON中。

- `analysis/original_backend/public/PUBLIC_SUMMARY.json`，SHA256 `a8a1e86ee6457b09e83af902e2c8f8cbd2c253a7bc69e99dd5a767e33c853926`。
- `analysis/original_backend/public/DOMAIN_EQUAL_WINDOW_METRICS.csv`，SHA256 `8195604887c649d23cc06bc1e49b976fb76c8d8a705f03c29895bf5a0526de8b`。
- `analysis/original_backend/public/REGISTERED_CONTRASTS.csv`，SHA256 `4a89aecef6d06389b454981bee6df013d721927a9be7f2429abaf7a712c9921f`。
- `analysis/original_backend/public/DOMAIN_REGISTERED_CONTRASTS.csv`，SHA256 `3c37135553eabbedf6af5487dd2993fafbeffdde80487e9c236c03dc015cbfbc`。
- `analysis/original_backend/public/SEED_REGISTERED_CONTRASTS.csv`，SHA256 `b34e0eb6c6381e37324e36a169e2f912d829c515de7a129b9df1736b6398050c`。
- `analysis/original_backend/public/DESCRIPTIVE_LEAVE_ONE_DOMAIN_OUT.csv`，SHA256 `8125da06c61d2fdaa960b14f46316bfde7fdec061f203e3d63ab2a74f60bab8a`。
- `analysis/original_backend/public/PAIRED_CELL_IMPROVEMENT.csv`，SHA256 `c588db91f466b9ce71aa0df2d0f3140fbdf556fa1b2a5038fd4241b98c469467`。
- `analysis/original_backend/public/PAIRED_NEAR_FAR_GLOBAL_GAINS.csv`，SHA256 `b109082e44838cc8474eef1b6c7d4b5ce3399082852c3e66b62683c1eff2b976`。
- `analysis/original_backend/public/PAIRED_NEAR_FAR_DOMAIN_GAINS.csv`，SHA256 `b74d765a32ea6cb2ebe15d4d74055474b6d014df92b9d0dd7f40c1c4bd0318ec`。
- `analysis/original_backend/public/DOMAIN_EQUAL_ANCHOR_CHANGE_COMPONENTS.csv`，SHA256 `a823a2a160e34bb99c7eb62a734cbb427792db0a19eec259ada0b0d1056d0ed1`。
- `analysis/original_backend/public/GLOBAL_CELL_EQUAL_WINDOW_METRICS.csv`，SHA256 `4a35729f6d9a0d652b18fb86379c9570fe564d5407a76208a7c98cfeda5e8fa6`。
- `analysis/execution_review/public/SOURCE_EXECUTION_REVIEW.json`，SHA256 `41ec93c821db4e3f1d567afa38ac101ec351d2383a83f1e92836ce0716119782`。
- `analysis/score_interactions.py`，SHA256 `2ad816dac9e4eeffc11c2401167608c151acf1684adb8124e464a8589e8a3d41`。
- `analysis/assemble_manifest.py`，SHA256 `4428fc65e73e1251ef6989634c380132ed050ad610c793cb77f73a0df457a652`。
- `private/backend_final.receipt.json`，SHA256 `6ec287391440f4e24be83d5f0417121a457d0ad2c578dcd63ca3796bd6fba7e3`。
