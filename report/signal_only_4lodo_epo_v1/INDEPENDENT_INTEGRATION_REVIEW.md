# 四 LODO 执行矩阵与目标隔离的独立集成验收

日期：2026-10-30。状态：**PASS，14项合成集成测试通过**。真实神经fit、真实Ridge fit、真实target评分及Git网络操作均为0。测试使用临时合成receipt与monkeypatch，验证执行顺序和拒绝条件，不伪造研究结果。

## 被核对版本

| 文件 | SHA256 |
|---|---|
| `scripts/signal_only_4lodo_epo/driver.py` | `fd247ae51a6c3b83e96f28278ede92cbbbd30ab09bd5b50c27b9b945db164640` |
| `scripts/signal_only_4lodo_epo/publication.py` | `9eebb61c079b56357f6c49f2061c5423383c56770ba82d258aa29c513f7f98c8` |
| `scripts/signal_only_4lodo_epo/preprocessing.py` | `abe47bc217d62839758f952aab9d1fc2b96e20bc6e6dec73e4c4f4b80988857f` |
| `scripts/signal_only_4lodo_epo/data.py` | `2ee6583470c81c812e592cea5b5101b7dca00e4aa09d13bf3245eaf1c0235aee` |
| `tests/test_epo_driver.py` | `cc774f633a45707a60550b939554f5ce85bb4c915a357426c159a4ecb7330d6e` |

## 验收内容

1. 注册矩阵精确为四context×五arm×seed42共20个首轮单元；Ridge四context×两摘要共8个网格。确认矩阵仅B1/B3/B4×四context×seed2024/3407，共24个额外单元；单元名不重复。
2. 对SKIP与RUN分别模拟完整driver。SKIP时必须20个神经和8个Ridge；RUN时必须44个神经和8个Ridge。每一次模拟target读取前，精确source清单和receipt SHA、lock SHA都已封存。gate只读取20个首轮source结果，未读取任何目标性能。
3. source单元失败会保存脱敏失败receipt，阻止gate/target，不发起新的自动从头重试。发布失败独立保存本地记录，不调用训练来修复网络传输。
4. 冻结config、数据manifest、代码及文档中任一字节改变都会被lock检查拒绝。driver在初始冻结中保存各臂多seed初值和源码、测试、输入/划分/scaler合同身份，并绑定最终合成性能工件。
5. 即使test预处理缓存已经存在，也须先验证source seal；不能通过缓存分支提前读取目标标签。seal明确核对28或52个精确单元名、完成状态、receipt SHA与实验lock身份。
6. K100 point-weighted native MAPE负责checkpoint/alpha选择；资源gate仍按source电池→来源macro及MAE、四context等权判断。独立例故意让point与macro方向冲突，gate仍只遵循预登记macro字段。
7. microbatch尾padding裁剪按最后有效token位置，包含中间mask洞的防御例不会丢失后面的有效token；没有借运行时裁剪改变观察支持。
8. 发布清单限定本研究代码、配置、测试和轻量报告/聚合；私有cache、权重、NPZ及无关文件不在清单。已stage无关文件时，在git add/commit/push前拒绝操作。真实提交前仍会运行文本/结构public guard，原始数据、逐电池标签、权重和私人绝对路径不得发布。

## 仍需真实执行建立的证据

本验收验证工程合同，不证明正式20/44个fit已经完成，也不证明真实checkpoint重放、目标泛化或EPO创新成立。正式结果必须以实际训练台账、selected工件、冻结后target档案及独立数值复算交付。历史目标曝光、上游mask的静态额定阈值来源、未认证物理电池别名和VIQ-only起点可识别性限制均继续保留。

本审查已完成；上述版本可进入父任务统一合成验收与执行锁。若核心文件改变，须按新哈希重新核验相应部分。
