# N43 复现说明

本轮继承 PCSA N42 分支的 BatteryLife 数据依赖。运行环境为 Python 3.11、PyTorch 2.4.1+cu121、NumPy1.26.4、scikit-learn、SciPy、threadpoolctl、matplotlib，Windows RTX4060 Laptop8GiB；CPU/BLAS各使用约4/1线程。引用原始数据和已有source-fold corpus，不新增原始密集缓存。

## 输入

必须有 `cache/fold_corpora/HUST.npz`、`ISU_ILCC.npz`、`RWTH.npz`、`MATR.npz`，以及旧前缀工况包 `.cache/n42_inputs/prefix_operating_features.npz`，该包SHA为 `eb05b98f7bb0dbcb8e37058b70ec885fc14e29347098c57de3fe5273c50fc1f0`。原 N42 的 `report/n42/REPRODUCE.md` 说明其来源。完整数据并未提交到Git。

原始元数据已经交付于 `results/n43/ARCHIVED_METADATA.json`，可直接使用，不必重读576文件。需要重新核查原始内容时，`audit_n43_conditions.py` 使用旧manifest中的raw路径和SHA；迁移机器时须提供对应外部数据。该脚本只保留顶层真实材料/协议字段，不从文件名补值。

## 正式执行命令

在仓库根目录、Python环境就绪后：

```powershell
python scripts/audit_n43_conditions.py
python scripts/run_n43_simple_models.py
python scripts/run_n43_condition_subsets_fast.py
python scripts/supplement_n43_material_support.py
python scripts/finalize_n43.py
python scripts/verify_n43_results.py
python scripts/plot_n43_information.py
python scripts/report_n43.py
python scripts/package_n43.py
```

`N43_INFORMATION_CONDITIONS_LOCK.json` 已锁定，不重新生成它。`prepare_n43.py` 是原始冻结脚本，并拒绝覆盖已有锁。

## 结果复核与全新训练

既有主任务完成时，`run_n43_simple_models.py` 直接返回ALREADY_COMPLETE。`verify_n43_results.py` 按逐电池CSV重新核对512个结果、split IDs、source-val selection、MLP训练顺序、原始文件SHA、624个条件fit和复用条件cohort的原始输入/目标一致性；不依赖神经checkpoint。

全新训练应使用独立输出命名空间，例如通过下面的Python入口覆盖模块的OUT（原正式目录保持不变）：

```python
import sys
sys.path.insert(0, 'scripts')
import n43_common as common
import run_n43_simple_models as runner
from threadpoolctl import threadpool_limits
runner.OUT = common.ROOT / 'results/n43_reproduction'
with threadpool_limits(limits=1):
    runner.main()
```

该入口会按同一锁训练完整四任务四cutoff；它不会替换正式结果。条件子集复现使用同一 `ELIGIBLE_SOURCE_CONDITION_SUBSETS.json`、source-train ID 白名单和分层seed；可把相应module的OUT指向独立目录并预先复制输入元数据/eligible表。新训练目录应独立管理，正式代码不保存神经checkpoint。

## 数值优化的边界

`run_n43_condition_subsets_fast.py` 保留模型、初始化、训练order、loss、预算和相同全batch forward，只在每epoch对source-val子集插值。合成函数等价性检查证明最终预测、完整history、selected-state hash完全一致（最大预测差0）。实际主512fits用原runner，条件624fits用此快runner；两种时长不应作为相同实现性能benchmark直接比较。没有用额外source-validation exposure选择优化参数。

## 工件位置

- `CUTOFF_SUMMARY.csv`、`SIMPLE_RESULTS.csv`、`SIMPLE_BY_BATTERY.csv`：四域、四K、Ridge与MLP三种子。
- `SIMILAR_SOH_PAIRS.csv`：前缀caliper选择的pair及未来分歧误差。
- `CONDITION_COVERAGE.csv`、`CONDITION_SUPPORT.csv`：真实字段覆盖和原始类别支持。
- `CATHODE_FAMILY_ALIASES.csv`、`CATHODE_FAMILY_SUPPORT.csv`：化学家族语义归并补充；未改旧训练结果。
- `CONDITION_SUBSET_SUMMARY.csv`、`CONDITION_SUBSET_RESULTS.csv`：同域source-only条件和错配对照；重叠任务复用明确标记。
- `features/`：每任务每K的reference weights hash、marginal error、输入列数及特征hash。
- `fits/`、`condition_fits/`：真实fit配置、source split、epoch history、selected-state hash。
- `VERIFICATION.json`、`DONE.json`、`DELIVERY_MANIFEST.json`：验收及完整内容SHA。
- `report/n43/N43_MAIN_REPORT.md`、`PROTOCOL_AND_LIMITS.md`：结果与协议边界。
- `report/n43/figures/`：共同post100风险图，PNG/SVG/PDF及source CSV。

本轮未训练完整DITING、未改造CRDF、未覆盖此前六Baseline结果、未进行外层目标域模型选择。
