# P0/P1 合同、桥接与执行说明

本轮名称：causal supplied-product prefix → legacy processed future bridge。canonical cycle是提供产品的正整数循环编号；ISU等产品曾删RPT/重编号，不认证前100个原始物理循环。causal只指已提供产品内部的计算依赖。所有四个inner均为已暴露legacy development，新增seed/分支/坐标合同不会恢复盲测身份。

原始数据、旧缓存、旧runner与旧报告未修改。C原语固定921a87d59ee269ad5fd4f47b1802ba434865ec06；N36 A2 active图固定f3527acbb669b2a9566500cbe1f45afd97535f03。本分支从326ce69a189aa29cd0f87a421eecfbd01530e99b创建。

## 输入及标签

按真实cycle→record索引将旧未标准化C逐记录原语结果重排为canonical1–100，保留缺槽；Tongji实际只有95–99条合法记录、SOH100来自原record94–98，不能使用域级offset或101之后补齐。没有向模型提供材料/工况/温度/ID/未来长度/终点。SOH=max(合法该记录Qd)/(静态额定Ah×静态DoD)，不是认证RPT SOH。source-train仅对合法SOH和各phase/channel合法RAW点拟合均值/总体std，floor1e-6；不拟合delta专属scaler。anchor=(合法本电池SOH100−.8)/.2，仅加一次。

576个当前processed SOH文件与原L对应encoded标签及旧mask精确一致，cycle_numbers唯一严格递增。新target按cycle_numbers精确映射，不按L行号硬拼；主mask=canonical101..5000、processed有限值且实际提供记录中有该cycle。明确无观测坐标的合成/外推/插值点排除；可定位观测记录但清洗细节未知的数值保留并标processed_unknown，不能称原始实测。旧ordinal<100但canonical>100的数值仅作为未来标签进入新mask，绝不用于输入或anchor。新anchor与同坐标processed origin的差额保留，不移未来标签贴合anchor。

旧endpoint是processed序列终点；数组长度与末cycle不同，部分末值高于.8，不能声称全部为完整80% EOL轨迹。全576份processed future的canonical末cycle均不超过5000，本轮processed目标超5000截断数为0；观测来源坐标复用C的至多5000条trace，未据此认证全部仪器后续寿命。

## 模型、监督与选模

N/A/D同一A2图、同seed逐tensor初值。先对绝对RAW source标准化；用canonical最早5槽带pointmask的25/75 winsor均值构造r。共同M*=M_current∧M_reference。N内容零，A内容X，D内容X−r；共同context=M*.float−1广播3通道，physical=[source-standardized SOH,0,0]。没有参考的点三臂均屏蔽，SOH/history mask独立。N仍有共同缺测信息和可学习常数，不称无RAW信息或严格同有效容量。D/A同时改变尺度/静态信息及优化条件，不作物理因果解释。

保留delta/context两个LocalEncoder(tcn,width32,hidden96)、fusion、4层128维history Transformer、masked pool、128位置Direct Head。注册803204参数，有效forward图686336；旧未执行基类模块116868原样披露，没有新增死参数凑数。原20点patch跨150点phase边界的局限保留。

统一q=rint(float64 linspace(101,5000,128))、query_indices=q−1、模型buffer=float32(query_indices)。loss、输出位置与插值只用这一个整数网格；dense插值统一FP64，不在网格范围外评分。loss为有效query点encoded MSE；空batch跳过AdamW更新并记账。AdamW lr3e-4/wd1e-4，batch32，40epoch上限/patience10/clip1；CUDA fp16 autocast+GradScaler训练、FP32 eval。数据顺序generator与formal seed一致。每epoch仅source-validation完整轨迹逐电池后等域MAPE严格下降选模，tie保留较早。

Ridge-S/A/D共用同target、mask、anchor、q。共同520列=100S+100SOHmask+200圈phase覆盖+120块bin支持；共同列仅source-train逐列mean/std，变换后缺失S再置0，缺测mask/覆盖的有效0保留。A/D加360列(4固定循环块×2phase×3channel×15时间存储bin均值)；两者共用source-train绝对摘要中心/尺度，缺摘要变换后0。每query含截距，0监督residual=0；固定9alpha仅source-validation同MAPE选一个用于全部query。Ridge摘要不等于完整RAW反证。

## 预算、评分及停止

首批4context×42/3407×N/A/D=24新神经配置，全部source模型和执行身份封存后才统一inner评分。第三seed2024只在任务书6.4各项全部满足时补全12，总上限36。P1b差分GO、neural_advantage_not_established/metric_tradeoff/neural_candidate_competitive严格按原阈值分开；没有自动P2/P3或outer入口。

MAPE_b=100 mean(|pred−truth|/max(|truth|,1e-6))，MAE和RMSE为SOH比例单位。先电池再域、再四inner域与seed等权。近端h1–100、中端101–400、远端401–4900；缺支持为NA并报告分母，不把seed当独立电池。source支持分类用每dense点不大于它的最近query对应的source域数，query点电池/各域支持另完整列出。origin offset边界仅source-train四分位点。level/shape沿原N36全future同一b：e=pred−truth，b=mean_full(e)，r=e−b；full MSE=b²+mean(r²)，窗口保留2b mean_window(r)交叉项。

## 实际入口

```text
python scripts/prepare_causal_delta_bridge.py --config configs/CAUSAL_DELTA_BRIDGE_20261028.json --resume
python scripts/run_causal_delta_bridge.py --config configs/CAUSAL_DELTA_BRIDGE_20261028.json --stage freeze
python scripts/run_causal_delta_bridge.py --config configs/CAUSAL_DELTA_BRIDGE_20261028.json --stage pipeline --resume
python scripts/finalize_causal_delta_bridge.py --config configs/CAUSAL_DELTA_BRIDGE_20261028.json --stage p1a --resume
```

freeze后、正式训练前必须发布代码/锁并核远端SHA；pipeline不会自动代为发布未冻结的锁。脚本中的独立source barrier与data accessor核全部24/36文件、真实退出0、selected SHA；inner prefix中没有target/future mask/provenance/origin offset。中断仅同配置checkpoint恢复，实际多余/重放成本单列。正式模型不因分数差而重训。Git传输至多重传同一commit三次，错误回执保留，绝不重复神经fit。每项完成推送匿名聚合；所有ID、预测/标签/mask、权重、scaler与provenance留在私有忽略目录。

P0实际数据检查已退出0：576 eligible、四队列未删改；10域固定source的raw SHA/cache-reindex=record-local重建/未来VIQ容量及EOL扰动/scaler/q不变性通过。这个真实测试仅覆盖10个固定代表的原始重建，完整576按已固定缓存逐点溯源重排；不冒称全部上游仪器流程已认证。source各任务无任何域监督query数为47/47/3/3，保留这些远端风险。最终还须完成source真实有限forward/backward(0optimizer)、工程验收与执行锁。
