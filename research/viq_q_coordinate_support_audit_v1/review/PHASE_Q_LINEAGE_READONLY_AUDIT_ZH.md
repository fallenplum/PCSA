# 现有VIQ相位与Q来源的只读追溯

## 审阅范围与结论

本次读取现存代码、既有输入导出回执和纯前缀导出容器的中央目录，并重算该纯输入容器的完整SHA。模型前向、优化器更新、目标SOH数组解码、原始PKL解码、SSH调用和既有输入修改均为0。

**现有缓存可认证的是供应相位容量坐标及其加工依赖。真实SOC、仪器容量计数复位方式、每段是否覆盖完整电化学过程仍缺少逐电池原始身份链。**

## 1. 可直接复用的输入

既有纯前缀导出位于 [PREFIX_INPUTS.npz](<PRIVATE_ABSOLUTE_PATH> `6bc4cac9d11ff91cc829f8a3f155db9f498730b7db702552cc596b8c21eb6767`，与现存导出回执和E盘 `PREPARATION_ARCHIVE.json` 一致。

已检查ZIP中央目录恰有以下12个输入成员，本次没有解码其数组值。

```text
ids.npy
domains.npy
raw.npy
physical_viq.npy
point_mask.npy
phase_mask.npy
record_mask.npy
physical_source.npy
maximum_R_roundtrip_error.npy
provided_record_number.npy
storage_point_index.npy
storage_fractional_index.npy
```

原导出回执记录576块电池全部来自 `physical_cache_exact`，R回放最大误差0，未来标签成员解码数0。该导出回执中的全队列实际执行身份与本次完整容器SHA吻合。`physical_viq`在导出中使用FP64数组承载，原物理缓存数值精度为FP32。

队列构成为CALCE 5、HUST 44、ISU_ILCC 142、MATR 103、MICH 30、RWTH 48、SNL 32、Stanford_2 101、Tongji 69、UL_PUR 2。CALCE只是导出时认证scaler的上下文，原train/val/test三角色合起来覆盖全部576块，每块一次。用于本轮几何审计的物理VIQ可直接读取 `physical_viq`，跨方法比较不需要对该审计重新拟合scaler。

## 2. 当前缓存的实际相位定义

已逐行核对 [hcld_data.py](<PRIVATE_ABSOLUTE_PATH> `da7a31d2bc9e0611e588023cc1215c3f05e8122c4754820533ae6f97d4ce4817`，与旧合同审阅登记一致。

| 缓存相位 | 明确代码依赖 | 容量来源 | 本轮可用称呼 |
| --- | --- | --- | --- |
| phase0 | 第323行，`I > 0.01 * static_nominal_Ah` | 第315–322行，`charge_capacity_in_Ah` | 加工代码中的charge相位，正电流相位 |
| phase1 | 第323行，`I < -0.01 * static_nominal_Ah` | 第315–322行，`discharge_capacity_in_Ah` | 加工代码中的discharge相位，负电流相位 |

两相位的命名与电流符号在该加工函数中明确。仪器极性以及全部来源到这两个字段的历史转换仍缺少逐blob执行认证。建议主表保留phase0/1和符号定义，以代码中的充/放电命名作说明。

静态nominal_Ah通过阈值参与上游phase mask，当前部署数组没有另外加入该元数据。该既有依赖应继续披露。

## 3. Q、mask和150点坐标

第324–325行要求time、V、I和本相位Q共同有限，V>0、Q>=0，且电流符合相位阈值。mask因此描述共同VIQ支持。mask为假的原因可能来自V、电流、容量、时间或时间支持条件，单凭当前mask无法归因为Q缺失。

第329–353行按原索引相邻、时间严格增加及不超过该相位相邻正dt中位数10倍的条件划分连续run。相位网格使用首末合法相位样本时间之间150个等距位置，仅在run内部插值。当前Q直接由第356–357行的相位容量字段作线性插值。

该函数没有减去Q起点、按额定容量归一化或重新积分I。非负支持条件在进入缓存前已经过滤，缓存内Q负值少不能证明上游仪器从未产生负容量读数。无效槽数值为零，合法Q=0也可以存在，必须依赖mask区分。

缓存相位起点指首个受支持观测，其终点指最后受支持观测。0.01×nominal电流阈值会排除rest及较小电流观测，起终点尚不能认证为真正充放电过程的物理边界或完整容量。

原C缓存保存过 `grid_time/left/right/weight`，当前576块导出已经不包含这些字段。只能直接使用provided-record 1–100与storage index 0–149，时间秒数、独立原始测量点数、物理循环计数均尚未由该导出认证。

单个合法原始时间点会导致零跨度网格，150个槽可能全部命中同一时间并复制同一观测。mask有效点数、连续storage片段长度与独立测量点数需分别解释。

实际转置及清理路径已核对 [signal_only_4lodo_epo/data.py](<PRIVATE_ABSOLUTE_PATH> 的 `signal_inputs`，将RAW `[100,2,3,150]` 变为 `[100,2,150,3]`，只保留原point_valid支持。后续 [viq10lodo/data.py](<PRIVATE_ABSOLUTE_PATH> 的 `_physical` 会认证输入与mask数组SHA。

## 4. 十来源上游Q构造的现存实现线索

以下逐行读取 `<PRIVATE_ABSOLUTE_PATH> 下的当前源码。它们没有与历史576块PKL的生成版本逐blob绑定，因此证据级别为现存实现线索。该表适合解释本轮缓存现象和登记疑点。

| 来源 | 当前源码中的Q构造 | 精确代码位置 | 对本轮的含义 |
| --- | --- | --- | --- |
| CALCE | 每个记录以零数组起步，按I符号递推积分，除3600，另一符号期间保持上值 | `preprocess_CALCE.py` 73–84、140–149 | 当前实现的Q由电流积分生成，实际缓存的起点仍受相位筛选与裁切影响 |
| HUST | mA转A后积分，除3600；候选Q达到2时执行continue，预置零槽保留 | `preprocess_HUST.py` 57–69、219–240 | 当前实现可能产生零槽或重置样式，本轮需用缓存实测检验该现象，历史生成因果待认证 |
| ISU_ILCC | 拼接原QV_charge/QV_discharge的Q，另一相位容量填零，再写入Q字段 | `preprocess_ISU_ILCC.py` 99–112、144–151 | 原Q的计数起点与区间由原QV数组提供，当前拼接本身未作相位内起点平移 |
| MATR | 直接复制原MAT的Qc/Qd，原时间由分钟乘60后写time_in_s | `preprocess_MATR.py` 194–205 | 不同原始字段与其他域积分产生的Q需要分开解释 |
| MICH | 复制CSV的Charge_Capacity (Ah)/Discharge_Capacity (Ah) | `preprocess_MICH.py` 57–68 | Ah字段来源明确，仪器复位语义仍待原始记录认证 |
| RWTH | 从Programmdauer差分积分，分母36e5，同一t直接写为time_in_s | `preprocess_RWTH.py` 86–98、210–219 | 原Programmdauer单位与历史版本尚未认证，保留单位疑点；现有代码本身不足以判定Q单位错误 |
| SNL | 复制CSV的Charge_Capacity (Ah)/Discharge_Capacity (Ah) | `preprocess_SNL.py` 99–108 | 相位容量来自仪器CSV字段 |
| Stanford_2 | 复制charge_capacity/discharge_capacity，按电流符号将另一容量字段置零 | `preprocess_Stanford.py` 89–99、137–142 | 有相位外容量字段清零的实现依赖 |
| Tongji | Q charge/mA.h及Q discharge/mA.h均乘0.001，电流mA也乘0.001 | `preprocess_Tongji.py` 64–73 | 当前实现明确进行mAh到Ah转换 |
| UL_PUR | 复制Charge_Capacity (Ah)/Discharge_Capacity (Ah) | `preprocess_UL_PUR.py` 65–74 | 相位容量来自仪器CSV字段 |

HUST分支中达到阈值时留下零值是对当前源码的确定性运算解释。当前审阅没有对真实Q数组统计此类事件，因此没有给出事件发生率，也没有把它写成已证实的历史缓存错误。

RWTH的36e5积分分母可能对应毫秒时间单位，实际Programmdauer单位仍需来源证明。现存字段名time_in_s与该分母之间存在待核对事项，当前审阅没有运行单位修复或重建缓存。

这些上游脚本还包含记录裁切、RPT筛选、形成记录剔除或编号重建。它们限制了“前100条”等同“前100个物理循环”的解释范围。本轮只审计现存导出，不重新筛选或删除电池。

## 5. 三种Q坐标比较的解释边界

原始Q保留绝对容量水平与供应计数起点。相位起点平移 `Q-Q_first_valid` 删除观测起点偏移，仍保留Ah跨度。相对跨度坐标再删除一项观测尺度，具体分母必须事前写明。

- 分母若用 `Q_last_valid-Q_first_valid`，下降轨迹会发生符号翻转，净变化为零但内部Q范围非零时会不可定义。
- 分母若用 `Q_max-Q_min`，可以保留原始方向，但起点平移后的终点未必为1，非单调轨迹还可能跨过起点两侧。
- 分母为零或接近数值精度时应记录该坐标不可定义，保留电池及其原始Q和mask。
- 共同覆盖需要保留mask连续run。在Q最小最大包络之间存在缺失，包络覆盖长度会夸大真实支持。
- 相位内平台或Q回退可以使V(Q)出现多值，单一Q坐标范围重合不能证明存在同一可辨识曲线函数。
- 每个相位归一到相同跨度会形式上提高区间重合，形成的共同端点不提供相同电化学状态的认证。

全部三种坐标均应保持为观测容量或相对观测跨度坐标。真实SOC、电极化学计量、锂库存损失或活性物质损失尚缺少识别依据。

## 6. 本次证据的优势、风险与置信度

优势包括纯输入容器身份可复用，phase、mask与Q的计算依赖可逐行追溯，现有十来源上游实现差异有具体位置可查。

风险包括历史PKL生成版本缺少逐blob绑定，仪器极性与计数复位方式缺少统一原始证明，当前导出丢失时间和原始支持括号，FP32与重采样限制微小差分解释，历史队列形成及上游筛选不能由新审计抹除。

输入导出身份、C生产代码中的相位/Q/mask依赖，置信度高。十域现存上游脚本存在不同Q处理的判断，置信度高。将某项现存上游分支认定为某个历史缓存现象的唯一原因，目前证据不足。任何SOC或物理退化状态识别结论，目前均缺少认证。

## 源码SHA记录

以下为本次实际读取源码的SHA256。

| 文件 | SHA256 |
| --- | --- |
| hcld_data.py | `da7a31d2bc9e0611e588023cc1215c3f05e8122c4754820533ae6f97d4ce4817` |
| preprocess_CALCE.py | `1bbd067b780e26e98222ceab075a77bb518dfdfe6c49c53075aaa8b3fbbfc41b` |
| preprocess_HUST.py | `88c2dc696d20b1fe08d56aa0d3f13783567775e72b14bbbfc08f5fa71040bd5e` |
| preprocess_ISU_ILCC.py | `cc87257941753f43a63a07408ed0a27e66efb1b638066322bdb1baacc778aac9` |
| preprocess_MATR.py | `1834c209312f8b63e6f09c87ad2671e23befe3ec0d90afcafb4b417e462970ea` |
| preprocess_MICH.py | `84d887794dcb8c519333f064e2fc78c1f1ce938db9560ef0524ad3968bec4cba` |
| preprocess_RWTH.py | `400e90b07acd16ea8a357bc00e94b8639a1caf9ddbb8bddb7f1f356acf206fa3` |
| preprocess_SNL.py | `a0c6671d4f3717e6cf78eeba75737449f59670da446c2ced9c59e1cf857406c4` |
| preprocess_Stanford.py | `e8969b29ffded9f9443b05e4e30e6add65af57c06657a9c95bd215e743e7c056` |
| preprocess_Tongji.py | `8ea751a2eaa7d5c78e3b73e620616af48c54d5bde513e55146286f82fd02d5d7` |
| preprocess_UL_PUR.py | `122f34e6a650b3c8036696aec2a4d4f76b8d93b5778b9f4cf1a5cfae37a75060` |
