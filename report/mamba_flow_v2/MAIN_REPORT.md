# Mamba真实内部状态延续：连续研究报告


**研究标签：**GENERIC_HEAD_GAIN；SSM_INTERNAL_CARRY_NOT_SUPPORTED；EXTERNAL_NOT_TESTED_SOURCE_VALIDATION_GATE；NOVELTY_NOT_YET_ESTABLISHED。

**主要后续决定：**本轮不支持把真实SSM终态接入未来头作为稳定收益来源，停止该候选晋级；保留通用Flow及所有正负对照，不推断全部Mamba无效。

## 执行身份、范围与数量


固定起点 `a78a43f3f04dd639e3e136b33baa89a15de3c695`，新分支 `codex/mamba-state-continuation-v2-20261029`；执行锁SHA256 `dd8bde3e6de928bd95b758b55fdad4ed760cc96f3dadec2712d9c1ccd32dba20`。旧分支、旧权重及负报告不覆盖。正式P1=8个GRU-B，P2=8个Carry/Bypass，条件P3最多8个MATR模型；不同划分不互用权重。

| 实际启动 | 完成 | 失败/受限 | 条件未启动 | 成功更新 | 实际计费更新 | 真实调试更新 | 新Ridge拟合 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 16 | 0 | 8 | 8975 | 8975 | 0 | 0 |

每阶段8单元各最多800成功更新/1000attempt，阶段成功上限6400、含恢复物理计费上限6600。三个阶段分账；实际废弃/恢复/AMP跳步均留账。固定每25步验证、minimum200、patience6、AdamW3e-4、wd1e-4、batch32、clip1、原masked Query MSE。BF16训练、FP32 SSD/状态流累积和评估，TF32关闭。合成恢复测试的toy优化不属于真实数据或完整模型科学拟合；本轮完整模型合成optimizer更新0。

## 问题拆解与信息合同


只问给定前100条provided VIQ/SOH及mask后，实际最后跨记录Mamba SSD记忆是否在未来预测中提供必要的独立增量。预算A不给协议；B另给已知计划C-rate。原V1.1容量支持、人口、G1/G2与MG1/MG2、scaler、128query及本电池anchor不变。未来VIQ、未来测量、寿命或未来有效长度不进入模型。provided记录不等于重新认证的仪器循环。

ISU仍为已暴露开发集合；MATR为同来源每模型协议留出重新训练，不是ISU到MATR零样本迁移。跨MG test均有另一MG source角色，不能称全局未见。完整私有角色身份与alias原件引用由DATA_MANIFEST绑定；公开仅统计和哈希。

## P0：支持失效边界与旧Flow路线


原all与B_joint评分复算最大差0。ISU各3/128、MATR各72/128 canonical节点无源训练监督；但四任务原test实际评分点均在source-train已观测dense支持内，最近canonical节点也有支持，超出最大受训query的评分点为0。MATR最大受训query2223，test最大观测仅878/1015。故72个无监督节点不能直接解释旧MATR主指标失败；不能用删除这些节点/电池来救援主表。

旧8个ISU Flow selected模型仅在source-train/val作预登记no_grad四路干预。对称代数分解中传播路线的绝对敏感度份额约89%、near约94%；不是纯显式time旁路。但它传播的是池化64维z，不是真实SSM缓存；份额依赖干预、尺度与分解，不能称因果贡献或生物解释，也未据此调整新模型。完整分位与逐query结果见 [FLOW_STATE_ROLE](FLOW_STATE_ROLE.md)、[SOURCE_SUPPORT_VS_FAILURE](SOURCE_SUPPORT_VS_FAILURE.md)。

## P2理论与实际替换位置


实际S100为[B,8,16,16]，从最后history层同次in_proj、causal conv、Delta/x/B/C提取，观测输出仍走旧dense SSD。缺失槽原本仍可能通过bias/norm/conv更新缓存，保留该语义，没有暗改成无效槽no-update。

固定rank1因子化P(z)、Sinf(z)；Lambda=softplus(g(z))*exp(A_log)，正scale初bias−2。Carry=S100+P，Bypass=P。两者总参数153616（ISU），新增driver19240，结构与初值完全相同。未来增量与固定C100收缩后经同层out_proj得到64维修正，旧common rate/drift、time和anchor-subtraction readout共同保留。没有future x/z/C/B输入，不是完整官方未来token selective update。

精确代数：`(S(t)-Sinit)C100=(1-exp(-Lambda*t))*[(Sinf-Sinit)C100]`。因此未来只看128维C100投影、最多8个指数模式；全2048维state并非都可观测。自由正scale可补偿A_log，不证明物理同谱；latent半群不推出SOH单调、有界或物理状态可识别。完整层替换地图、零空间和证明见 [SSM_MECHANISM_AND_LAYER_MAP](SSM_MECHANISM_AND_LAYER_MAP.md)。这属于可核验边界，不是新定理主张。

P1原GRU-B直接复用旧core；P2同容量Bypass是新增状态头容量控制。对旧pooled Flow的差异同时包含新增driver与函数类，不称纯缓存因果。Mamba/GRU总参数不同，不能把B的模型间差称纯容量排除。

## P3源验证准入（先于任何新test评分）


**P3准入：**NOT_APPROVED。只用P2选中source-val预测，与Bypass及旧pooled Flow按两seed风险配对后在每G比较full>0且near恶化≤5%。这是任务第5节进入条件；第6节2%/0.0005/60%组资源规则单独评价，不拿test决定P3，也不添加CI排零门槛。

| 预登记源验证条件 | 结果 |
| --- | --- |
| Mamba_SSMBypass_A/G1/full_direction | 通过 |
| Mamba_SSMBypass_A/G1/near_at_most_5_percent | 通过 |
| Mamba_SSMBypass_A/G2/full_direction | 通过 |
| Mamba_SSMBypass_A/G2/near_at_most_5_percent | 通过 |
| HierMamba_Flow_A/G1/full_direction | 未通过 |
| HierMamba_Flow_A/G1/near_at_most_5_percent | 通过 |
| HierMamba_Flow_A/G2/full_direction | 未通过 |
| HierMamba_Flow_A/G2/near_at_most_5_percent | 通过 |

## P1：原人口、两种子及同电池近远端


结果标签：GENERIC_HEAD_GAIN。MAE/RMSE单位为真实SOH比例；误差=.2*(encoded_pred−target)。先电池再协议组等权、再G与seed平均风险，不集成预测。RMSE逐电池开方后同层级平均。near101–200、mid201–500、far501–5000；B_joint固定同电池同时有near/far支持。

| 模型 | 窗口 | 人口 | MAE | RMSE | bias | 电池 | 组 | 评分点 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HierGRU_Direct_B | far | B_joint | 0.032612616570380504 | 0.03456735587004432 | 0.00945914361229053 | 40 | 17 | 24492 |
| HierGRU_Direct_B | full | B_joint | 0.022428946799505224 | 0.025868326768907015 | -0.0011929073148958676 | 40 | 17 | 39212 |
| HierGRU_Direct_B | mid | B_joint | 0.02304594993866664 | 0.024772076952123984 | -0.006263931424934759 | 40 | 17 | 11047 |
| HierGRU_Direct_B | near | B_joint | 0.012866542655214098 | 0.015591543546121153 | -0.003738905247322513 | 40 | 17 | 3673 |
| HierGRU_Direct_B | far | all | 0.032612616570380504 | 0.03456735587004432 | 0.00945914361229053 | 40 | 17 | 24492 |
| HierGRU_Direct_B | full | all | 0.021162751662089606 | 0.02502035783611802 | 0.0035945693419112833 | 57 | 18 | 43483 |
| HierGRU_Direct_B | mid | all | 0.023569374873099375 | 0.025673432468663146 | 0.0025671906179269665 | 57 | 18 | 13789 |
| HierGRU_Direct_B | near | all | 0.011770065296233236 | 0.014283598399206093 | -0.0016991567500409767 | 57 | 18 | 5202 |
| HierGRU_Flow_B | far | B_joint | 0.028016817883729922 | 0.03026286573995378 | 0.006662806483014179 | 40 | 17 | 24492 |
| HierGRU_Flow_B | full | B_joint | 0.020965711590526955 | 0.024271597068494417 | -0.005073261865506219 | 40 | 17 | 39212 |
| HierGRU_Flow_B | mid | B_joint | 0.021481436904161738 | 0.023206477666519298 | -0.01080081066712794 | 40 | 17 | 11047 |
| HierGRU_Flow_B | near | B_joint | 0.012867485604751159 | 0.015567087608376311 | -0.0052580960986623754 | 40 | 17 | 3673 |
| HierGRU_Flow_B | far | all | 0.028016817883729922 | 0.03026286573995378 | 0.006662806483014179 | 40 | 17 | 24492 |
| HierGRU_Flow_B | full | all | 0.019748275875899245 | 0.023532112680956778 | 0.00011357979275874726 | 57 | 18 | 43483 |
| HierGRU_Flow_B | mid | all | 0.02160079334393964 | 0.023787817248663138 | -0.001675740778894411 | 57 | 18 | 13789 |
| HierGRU_Flow_B | near | all | 0.011643527956995818 | 0.014112589195768722 | -0.0031617099534580833 | 57 | 18 | 5202 |
| HierMamba_Direct_A | far | B_joint | 0.03658775518992172 | 0.0385750482796884 | 0.01785389592958313 | 40 | 17 | 24492 |
| HierMamba_Direct_A | full | B_joint | 0.023479294121077646 | 0.02763206536911518 | 0.0033895199527393485 | 40 | 17 | 39212 |
| HierMamba_Direct_A | mid | B_joint | 0.02443843469078645 | 0.02656409046195461 | -0.0019145646351008045 | 40 | 17 | 11047 |
| HierMamba_Direct_A | near | B_joint | 0.012847445378230436 | 0.01559643150308406 | -0.002869098207585981 | 40 | 17 | 3673 |
| HierMamba_Direct_A | far | all | 0.03658775518992172 | 0.0385750482796884 | 0.01785389592958313 | 40 | 17 | 24492 |
| HierMamba_Direct_A | full | all | 0.02284204996693997 | 0.02733964365465669 | 0.007932701401084263 | 57 | 18 | 43483 |
| HierMamba_Direct_A | mid | all | 0.02632618900359633 | 0.028762189186137307 | 0.007077649535963173 | 57 | 18 | 13789 |
| HierMamba_Direct_A | near | all | 0.01198698864460137 | 0.014576610414736194 | -0.0006769882872003782 | 57 | 18 | 5202 |
| HierMamba_Direct_B | far | B_joint | 0.06842709229203797 | 0.07018452809632222 | 0.05040216904933454 | 40 | 17 | 24492 |
| HierMamba_Direct_B | full | B_joint | 0.04051826872863634 | 0.04715729178595102 | 0.022449500914602474 | 40 | 17 | 39212 |
| HierMamba_Direct_B | mid | B_joint | 0.03922936377103005 | 0.04222242508329345 | 0.015935149060236745 | 40 | 17 | 11047 |
| HierMamba_Direct_B | near | B_joint | 0.015127037975420327 | 0.018170870868842188 | 0.0008720798796539773 | 40 | 17 | 3673 |
| HierMamba_Direct_B | far | all | 0.06842709229203797 | 0.07018452809632222 | 0.05040216904933454 | 40 | 17 | 24492 |
| HierMamba_Direct_B | full | all | 0.038915786457572044 | 0.04534201102121192 | 0.024788337442378204 | 57 | 18 | 43483 |
| HierMamba_Direct_B | mid | all | 0.04156464728428578 | 0.04454525397965152 | 0.023680063223709226 | 57 | 18 | 13789 |
| HierMamba_Direct_B | near | all | 0.014834590488991542 | 0.017817109302451326 | 0.0030728845798197596 | 57 | 18 | 5202 |
| HierMamba_Flow_A | far | B_joint | 0.027783311553955088 | 0.03022244818793397 | 0.0046660531421855184 | 40 | 17 | 24492 |
| HierMamba_Flow_A | full | B_joint | 0.021165230092451547 | 0.024523394668723296 | -0.006357197324188674 | 40 | 17 | 39212 |
| HierMamba_Flow_A | mid | B_joint | 0.021820749472205553 | 0.02333832870357179 | -0.013244534396829164 | 40 | 17 | 11047 |
| HierMamba_Flow_A | near | B_joint | 0.012911018452903872 | 0.01564005192298392 | -0.005821612690442944 | 40 | 17 | 3673 |
| HierMamba_Flow_A | far | all | 0.027783311553955088 | 0.03022244818793397 | 0.0046660531421855184 | 40 | 17 | 24492 |
| HierMamba_Flow_A | full | all | 0.01959056322860304 | 0.02339395773352264 | -0.0009896593001772272 | 57 | 18 | 43483 |
| HierMamba_Flow_A | mid | all | 0.021315083012161277 | 0.02331503645208472 | -0.003966181471858073 | 57 | 18 | 13789 |
| HierMamba_Flow_A | near | all | 0.011575042393237938 | 0.014039259823326926 | -0.0036946748216499193 | 57 | 18 | 5202 |
| HierMamba_Flow_B | far | B_joint | 0.026343940536347726 | 0.02880505926319399 | 0.005058296036485927 | 40 | 17 | 24492 |
| HierMamba_Flow_B | full | B_joint | 0.020083316890240226 | 0.023440609293731575 | -0.005700471990187504 | 40 | 17 | 39212 |
| HierMamba_Flow_B | mid | B_joint | 0.021082845251172797 | 0.022673789134477318 | -0.01269296890019242 | 40 | 17 | 11047 |
| HierMamba_Flow_B | near | B_joint | 0.012754999068336917 | 0.015495507301718617 | -0.005662383546576905 | 40 | 17 | 3673 |
| HierMamba_Flow_B | far | all | 0.026343940536347726 | 0.02880505926319399 | 0.005058296036485927 | 40 | 17 | 24492 |
| HierMamba_Flow_B | full | all | 0.018527706957860296 | 0.022281991506465985 | -0.0006556250913878549 | 57 | 18 | 43483 |
| HierMamba_Flow_B | mid | all | 0.020509947365291825 | 0.022567744501858614 | -0.003669284293167225 | 57 | 18 | 13789 |
| HierMamba_Flow_B | near | all | 0.011444590125213061 | 0.013918942980160795 | -0.003607512232668674 | 57 | 18 | 5202 |
| Ridge_RAW_A | far | B_joint | 0.02788561923411519 | 0.030447739045583105 | 0.0019137609991794306 | 40 | 17 | 24492 |
| Ridge_RAW_A | full | B_joint | 0.022879629234307947 | 0.02664207953681693 | -0.003949152922680603 | 40 | 17 | 39212 |
| Ridge_RAW_A | mid | B_joint | 0.02318525741680483 | 0.025005819792035956 | -0.011446236207451837 | 40 | 17 | 11047 |
| Ridge_RAW_A | near | B_joint | 0.012619653435763871 | 0.015488292612944623 | -0.003286084082959641 | 40 | 17 | 3673 |
| Ridge_RAW_A | far | all | 0.02788561923411519 | 0.030447739045583105 | 0.0019137609991794306 | 40 | 17 | 24492 |
| Ridge_RAW_A | full | all | 0.021356059099578058 | 0.025364057990829837 | 0.0012839148924479755 | 57 | 18 | 43483 |
| Ridge_RAW_A | mid | all | 0.022855602709522915 | 0.02491826900148223 | -0.0028053603170703724 | 57 | 18 | 13789 |
| Ridge_RAW_A | near | all | 0.012174835705870746 | 0.014807238371026057 | -0.00174699795153545 | 57 | 18 | 5202 |
| Ridge_RAW_B | far | B_joint | 0.027861669812900575 | 0.03042239822319045 | 0.0018008736616074157 | 40 | 17 | 24492 |
| Ridge_RAW_B | full | B_joint | 0.022869187805049672 | 0.02663318246928302 | -0.004029136740205485 | 40 | 17 | 39212 |
| Ridge_RAW_B | mid | B_joint | 0.023219039693082023 | 0.02503727614942622 | -0.011516382166277372 | 40 | 17 | 11047 |
| Ridge_RAW_B | near | B_joint | 0.012610765705544976 | 0.015492482046446073 | -0.0033487575334899132 | 40 | 17 | 3673 |
| Ridge_RAW_B | far | all | 0.027861669812900575 | 0.03042239822319045 | 0.0018008736616074157 | 40 | 17 | 24492 |
| Ridge_RAW_B | full | all | 0.021354037849395612 | 0.025363292804208702 | 0.0011922957290298637 | 57 | 18 | 43483 |
| Ridge_RAW_B | mid | all | 0.022894472005713644 | 0.02495280604152294 | -0.002887377443886389 | 57 | 18 | 13789 |
| Ridge_RAW_B | near | all | 0.012178335476562156 | 0.014823518726462988 | -0.0018312193412609687 | 57 | 18 | 5202 |
| Ridge_S_A | far | B_joint | 0.05290379593478087 | 0.05777691754436213 | 0.03512425583669028 | 40 | 17 | 24492 |
| Ridge_S_A | full | B_joint | 0.03571951500385741 | 0.043633446425503236 | 0.01191149656866279 | 40 | 17 | 39212 |
| Ridge_S_A | mid | B_joint | 0.03331835927525728 | 0.03531878169497079 | -0.006461751350948293 | 40 | 17 | 11047 |
| Ridge_S_A | near | B_joint | 0.014463364449038518 | 0.017831422833213623 | -0.0029631793536077367 | 40 | 17 | 3673 |
| Ridge_S_A | far | all | 0.05290379593478087 | 0.05777691754436213 | 0.03512425583669028 | 40 | 17 | 24492 |
| Ridge_S_A | full | all | 0.03481081253050594 | 0.04263363364122164 | 0.015921423105279556 | 57 | 18 | 43483 |
| Ridge_S_A | mid | all | 0.03534293926709092 | 0.037779804924978566 | 0.004238540145044599 | 57 | 18 | 13789 |
| Ridge_S_A | near | all | 0.01379226208825953 | 0.0169891034529866 | -0.0004977415721138878 | 57 | 18 | 5202 |
| Ridge_S_B | far | B_joint | 0.05163929880769757 | 0.056415654053575535 | 0.03581318213167811 | 40 | 17 | 24492 |
| Ridge_S_B | full | B_joint | 0.034804645752250556 | 0.0425360461416233 | 0.013110753912717606 | 40 | 17 | 39212 |
| Ridge_S_B | mid | B_joint | 0.03229436052962132 | 0.03434773136760975 | -0.0042111966930272774 | 40 | 17 | 11047 |
| Ridge_S_B | near | B_joint | 0.013878849134168668 | 0.017209483611463135 | -0.002196480535387236 | 40 | 17 | 3673 |
| Ridge_S_B | far | all | 0.05163929880769757 | 0.056415654053575535 | 0.03581318213167811 | 40 | 17 | 24492 |
| Ridge_S_B | full | all | 0.034035118716523496 | 0.041613350010352504 | 0.016725661152749198 | 57 | 18 | 43483 |
| Ridge_S_B | mid | all | 0.03442731920959089 | 0.036890835301765706 | 0.005659465898638867 | 57 | 18 | 13789 |
| Ridge_S_B | near | all | 0.013484216473821423 | 0.016624117133299754 | 0.00024863140107762556 | 57 | 18 | 5202 |

| candidate−baseline | 人口 | 窗口 | 绝对收益 | 相对收益 | 改善电池比例 | 改善组比例 | 电池 | 组 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HierMamba_Flow_B - HierMamba_Direct_B | all | full | 0.020388079499711748 | 0.5239025433018002 | 0.8245614035087719 | 0.9444444444444444 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | all | near | 0.00339000036377848 | 0.22851998282622854 | 0.6842105263157895 | 0.8333333333333334 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | all | mid | 0.021054699918993953 | 0.5065530756218889 | 0.8245614035087719 | 0.9444444444444444 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | all | far | 0.042083151755690246 | 0.6150071608491677 | 0.85 | 0.8823529411764706 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | B_joint | full | 0.020434951838396116 | 0.5043392148676304 | 0.8 | 0.9411764705882353 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | B_joint | near | 0.00237203890708341 | 0.15680789001374207 | 0.725 | 0.7647058823529411 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | B_joint | mid | 0.01814651851985725 | 0.46257488716291706 | 0.8 | 0.8823529411764706 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Direct_B | B_joint | far | 0.042083151755690246 | 0.6150071608491677 | 0.85 | 0.8823529411764706 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - HierGRU_Direct_B | all | full | 0.0014144757861903612 | 0.06683799010523833 | 0.5964912280701754 | 0.6111111111111112 | 57 | 18 | COMPLETE |
| HierGRU_Flow_B - HierGRU_Direct_B | all | near | 0.00012653733923741715 | 0.010750776317095947 | 0.5964912280701754 | 0.7222222222222222 | 57 | 18 | COMPLETE |
| HierGRU_Flow_B - HierGRU_Direct_B | all | mid | 0.001968581529159734 | 0.08352285708716657 | 0.5964912280701754 | 0.7777777777777778 | 57 | 18 | COMPLETE |
| HierGRU_Flow_B - HierGRU_Direct_B | all | far | 0.004595798686650582 | 0.14092088185357649 | 0.675 | 0.7058823529411765 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - HierGRU_Direct_B | B_joint | full | 0.001463235208978269 | 0.06523869453426799 | 0.575 | 0.5882352941176471 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - HierGRU_Direct_B | B_joint | near | -9.429495370603946e-07 | -7.328693980416482e-05 | 0.6 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - HierGRU_Direct_B | B_joint | mid | 0.0015645130345049024 | 0.0678866802483135 | 0.55 | 0.7058823529411765 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - HierGRU_Direct_B | B_joint | far | 0.004595798686650582 | 0.14092088185357649 | 0.675 | 0.7058823529411765 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - HierGRU_Flow_B | all | full | 0.0012205689180389487 | 0.06180635341075666 | 0.6491228070175439 | 0.6666666666666666 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - HierGRU_Flow_B | all | near | 0.00019893783178275698 | 0.017085700529728923 | 0.5614035087719298 | 0.6666666666666666 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - HierGRU_Flow_B | all | mid | 0.0010908459786478156 | 0.05050027382229761 | 0.6140350877192983 | 0.6111111111111112 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - HierGRU_Flow_B | all | far | 0.0016728773473821956 | 0.05970975555913072 | 0.45 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - HierGRU_Flow_B | B_joint | full | 0.0008823947002867295 | 0.04208751496350004 | 0.55 | 0.5882352941176471 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - HierGRU_Flow_B | B_joint | near | 0.00011248653641424133 | 0.008741920517300371 | 0.5 | 0.7058823529411765 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - HierGRU_Flow_B | B_joint | mid | 0.0003985916529889409 | 0.018555167178398536 | 0.5 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - HierGRU_Flow_B | B_joint | far | 0.0016728773473821956 | 0.05970975555913072 | 0.45 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| HierMamba_Direct_B - HierGRU_Direct_B | all | full | -0.017753034795482438 | -0.8388812135089576 | 0.22807017543859648 | 0.2222222222222222 | 57 | 18 | COMPLETE |
| HierMamba_Direct_B - HierGRU_Direct_B | all | near | -0.003064525192758306 | -0.260366031591944 | 0.3684210526315789 | 0.16666666666666666 | 57 | 18 | COMPLETE |
| HierMamba_Direct_B - HierGRU_Direct_B | all | mid | -0.017995272411186404 | -0.7635023206205225 | 0.17543859649122806 | 0.1111111111111111 | 57 | 18 | COMPLETE |
| HierMamba_Direct_B - HierGRU_Direct_B | all | far | -0.03581447572165747 | -1.0981785421714663 | 0.25 | 0.23529411764705882 | 40 | 17 | COMPLETE |
| HierMamba_Direct_B - HierGRU_Direct_B | B_joint | full | -0.018089321929131118 | -0.806516779001418 | 0.275 | 0.23529411764705882 | 40 | 17 | COMPLETE |
| HierMamba_Direct_B - HierGRU_Direct_B | B_joint | near | -0.002260495320206229 | -0.17568785809684279 | 0.375 | 0.29411764705882354 | 40 | 17 | COMPLETE |
| HierMamba_Direct_B - HierGRU_Direct_B | B_joint | mid | -0.016183413832363408 | -0.7022237692710932 | 0.2 | 0.17647058823529413 | 40 | 17 | COMPLETE |
| HierMamba_Direct_B - HierGRU_Direct_B | B_joint | far | -0.03581447572165747 | -1.0981785421714663 | 0.25 | 0.23529411764705882 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | all | full | 0.0028263308915353162 | 0.13235580602922414 | 0.6140350877192983 | 0.7222222222222222 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | all | near | 0.0007337453513490948 | 0.06025005246088237 | 0.5614035087719298 | 0.5555555555555556 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | all | mid | 0.0023845246404218187 | 0.1041528557560413 | 0.6666666666666666 | 0.6111111111111112 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | all | far | 0.001517729276552849 | 0.054473737099924514 | 0.575 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | B_joint | full | 0.0027858709148094463 | 0.12181765870121138 | 0.55 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | B_joint | near | -0.00014423336279194114 | -0.011437319997827053 | 0.5 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | B_joint | mid | 0.0021361944419092255 | 0.09200184289041428 | 0.65 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - Ridge_RAW_B | B_joint | far | 0.001517729276552849 | 0.054473737099924514 | 0.575 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - Ridge_S_B | all | full | 0.0155074117586632 | 0.4556297243392486 | 0.7719298245614035 | 0.7777777777777778 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - Ridge_S_B | all | near | 0.002039626348608362 | 0.15126027919887972 | 0.5614035087719298 | 0.5555555555555556 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - Ridge_S_B | all | mid | 0.013917371844299066 | 0.40425371954090206 | 0.7719298245614035 | 0.7222222222222222 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - Ridge_S_B | all | far | 0.025295358271349842 | 0.48984705167180176 | 0.775 | 0.8235294117647058 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - Ridge_S_B | B_joint | full | 0.01472132886201033 | 0.4229702254923371 | 0.75 | 0.7058823529411765 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - Ridge_S_B | B_joint | near | 0.0011238500658317507 | 0.0809757390520888 | 0.55 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - Ridge_S_B | B_joint | mid | 0.011211515278448523 | 0.34716635024139886 | 0.725 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - Ridge_S_B | B_joint | far | 0.025295358271349842 | 0.48984705167180176 | 0.775 | 0.8235294117647058 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - Ridge_RAW_B | all | full | 0.0016057619734963675 | 0.07519711189150186 | 0.5789473684210527 | 0.5555555555555556 | 57 | 18 | COMPLETE |
| HierGRU_Flow_B - Ridge_RAW_B | all | near | 0.0005348075195663379 | 0.04391466474179521 | 0.5263157894736842 | 0.5 | 57 | 18 | COMPLETE |
| HierGRU_Flow_B - Ridge_RAW_B | all | mid | 0.0012936786617740031 | 0.05650615840588711 | 0.5964912280701754 | 0.6111111111111112 | 57 | 18 | COMPLETE |
| HierGRU_Flow_B - Ridge_RAW_B | all | far | -0.00015514807082934665 | -0.005568513009852325 | 0.475 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - Ridge_RAW_B | B_joint | full | 0.0019034762145227167 | 0.08323322326744005 | 0.525 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - Ridge_RAW_B | B_joint | near | -0.0002567198992061825 | -0.02035720155305893 | 0.475 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - Ridge_RAW_B | B_joint | mid | 0.0017376027889202846 | 0.07483525640545734 | 0.575 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - Ridge_RAW_B | B_joint | far | -0.00015514807082934665 | -0.005568513009852325 | 0.475 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - Ridge_S_B | all | full | 0.014286842840624252 | 0.4197676805425163 | 0.7368421052631579 | 0.7777777777777778 | 57 | 18 | COMPLETE |
| HierGRU_Flow_B - Ridge_S_B | all | near | 0.001840688516825605 | 0.13650689459036505 | 0.543859649122807 | 0.5555555555555556 | 57 | 18 | COMPLETE |
| HierGRU_Flow_B - Ridge_S_B | all | mid | 0.01282652586565125 | 0.372568244061187 | 0.7719298245614035 | 0.7222222222222222 | 57 | 18 | COMPLETE |
| HierGRU_Flow_B - Ridge_S_B | all | far | 0.023622480923967647 | 0.4574516205562106 | 0.775 | 0.8823529411764706 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - Ridge_S_B | B_joint | full | 0.0138389341617236 | 0.3976174405058767 | 0.7 | 0.7058823529411765 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - Ridge_S_B | B_joint | near | 0.0010113635294175093 | 0.07287084971099005 | 0.525 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - Ridge_S_B | B_joint | mid | 0.010812923625459582 | 0.33482389643670624 | 0.725 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| HierGRU_Flow_B - Ridge_S_B | B_joint | far | 0.023622480923967647 | 0.4574516205562106 | 0.775 | 0.8823529411764706 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | all | full | 0.001062856270742745 | 0.0542534820637995 | 0.5263157894736842 | 0.6111111111111112 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | all | near | 0.00013045226802487625 | 0.011270133066733785 | 0.45614035087719296 | 0.5 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | all | mid | 0.0008051356468694523 | 0.03777304767755696 | 0.543859649122807 | 0.5555555555555556 | 57 | 18 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | all | far | 0.0014393710176073618 | 0.05180703584639681 | 0.525 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | B_joint | full | 0.001081913202211321 | 0.05111747887858677 | 0.45 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | B_joint | near | 0.00015601938456695497 | 0.012084204289233588 | 0.45 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | B_joint | mid | 0.0007379042210327556 | 0.03381663044950267 | 0.475 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| HierMamba_Flow_B - HierMamba_Flow_A | B_joint | far | 0.0014393710176073618 | 0.05180703584639681 | 0.525 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | all | full | -0.016073736490632075 | -0.7036906282008887 | 0.42105263157894735 | 0.2777777777777778 | 57 | 18 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | all | near | -0.0028476018443901723 | -0.23755773270650912 | 0.3508771929824561 | 0.3333333333333333 | 57 | 18 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | all | mid | -0.015238458280689447 | -0.5788326703347672 | 0.38596491228070173 | 0.3333333333333333 | 57 | 18 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | all | far | -0.031839337102116255 | -0.8702183814460025 | 0.375 | 0.23529411764705882 | 40 | 17 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | B_joint | full | -0.017038974607558696 | -0.7257021663297195 | 0.375 | 0.23529411764705882 | 40 | 17 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | B_joint | near | -0.0022795925971898917 | -0.1774354768655086 | 0.375 | 0.4117647058823529 | 40 | 17 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | B_joint | mid | -0.014790929080243598 | -0.6052322608788007 | 0.325 | 0.29411764705882354 | 40 | 17 | COMPLETE |
| HierMamba_Direct_B - HierMamba_Direct_A | B_joint | far | -0.031839337102116255 | -0.8702183814460025 | 0.375 | 0.23529411764705882 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | all | full | 0.0017654958709750167 | 0.08266955353246323 | 0.6491228070175439 | 0.6666666666666666 | 57 | 18 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | all | near | 0.000599793312632808 | 0.04926500259412829 | 0.5614035087719298 | 0.5555555555555556 | 57 | 18 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | all | mid | 0.0015405196973616378 | 0.06740227842338944 | 0.6666666666666666 | 0.6111111111111112 | 57 | 18 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | all | far | 0.00010230768016010125 | 0.0036688330031752823 | 0.5 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | full | 0.0017143991418564 | 0.07493124666922761 | 0.625 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | near | -0.00029136501714000125 | -0.023088194824295097 | 0.5 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | mid | 0.0013645079445992782 | 0.05885239573015366 | 0.65 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | far | 0.00010230768016010125 | 0.0036688330031752823 | 0.5 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | all | full | 0.0152202493019029 | 0.4372276369178358 | 0.7543859649122807 | 0.7777777777777778 | 57 | 18 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | all | near | 0.002217219695021592 | 0.16075823391646313 | 0.5614035087719298 | 0.7222222222222222 | 57 | 18 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | all | mid | 0.014027856254929645 | 0.3969068941583895 | 0.7719298245614035 | 0.7222222222222222 | 57 | 18 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | all | far | 0.02512048438082578 | 0.4748333070805353 | 0.775 | 0.8823529411764706 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | B_joint | full | 0.014554284911405861 | 0.40746031713572034 | 0.7 | 0.7058823529411765 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | B_joint | near | 0.0015523459961346454 | 0.10732952222868454 | 0.55 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | B_joint | mid | 0.011497609803051728 | 0.3450833130186584 | 0.725 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | B_joint | far | 0.02512048438082578 | 0.4748333070805353 | 0.775 | 0.8823529411764706 | 40 | 17 | COMPLETE |

正收益=baseline MAE−candidate MAE。逐G/seed/组、全部未改善组与预测范围见同阶段CSV，不挑最好域/seed。bootstrap2000次、seed20261029，先平均配对seed风险再在G内重采样协议组；不把seed当独立电池，不包含重训/选模不确定性，CI不作额外门槛。所有主比较及B_joint CI见该阶段BOOTSTRAP.json。

结构/资源判定：

```json
{
  "Mamba_B_predictive_advantage": false,
  "P3_entry_depends_on_new_test": false,
  "additional_training_authorized": false,
  "bootstrap_CI_is_gate": false,
  "execution_flags": {
    "complete_units": 8,
    "effective_successful_updates": 5700,
    "new_neural_units": 8,
    "readout_failures": [],
    "real_data_debug_updates": 0
  },
  "finding": "GENERIC_HEAD_GAIN",
  "gru_flow_direction": true,
  "gru_head_gain": {
    "baseline": "HierGRU_Direct_B",
    "baseline_mae": 0.021162751662089606,
    "by_seed": {
      "3407": {
        "baseline_mae": 0.021589775037732815,
        "candidate_mae": 0.020666923997470613,
        "gain_abs": 0.0009228510402622021,
        "gain_rel": 0.04274481964954798
      },
      "42": {
        "baseline_mae": 0.020735728286446396,
        "candidate_mae": 0.01882962775432788,
        "gain_abs": 0.0019061005321185168,
        "gain_rel": 0.0919234909807538
      }
    },
    "by_source": {
      "ISU_ILCC": {
        "baseline_mae": 0.021162751662089606,
        "candidate_mae": 0.019748275875899245,
        "gain_abs": 0.0014144757861903612,
        "gain_rel": 0.06683799010523833
      }
    },
    "by_split": {
      "G1": {
        "baseline_mae": 0.018734471815962047,
        "candidate_mae": 0.0175643288688407,
        "gain_abs": 0.0011701429471213456,
        "gain_rel": 0.062459350795487416
      },
      "G2": {
        "baseline_mae": 0.023591031508217168,
        "candidate_mae": 0.02193222288295779,
        "gain_abs": 0.0016588086252593767,
        "gain_rel": 0.07031522232004077
      }
    },
    "candidate": "HierGRU_Flow_B",
    "candidate_mae": 0.019748275875899245,
    "candidate_minus_baseline": -0.0014144757861903612,
    "contrast": "HierGRU_Flow_B - HierGRU_Direct_B",
    "deterministic_baseline_reused_across_seeds": false,
    "gain_abs": 0.0014144757861903612,
    "gain_rel": 0.06683799010523833,
    "improved_batteries": 34,
    "improved_battery_fraction": 0.5964912280701754,
    "improved_battery_fraction_by_seed": {
      "3407": 0.5614035087719298,
      "42": 0.6140350877192983
    },
    "improved_battery_fraction_by_split": {
      "G1": 0.5172413793103449,
      "G2": 0.6785714285714286
    },
    "improved_group_fraction": 0.6111111111111112,
    "improved_groups": 11,
    "missing": [],
    "paired_batteries": 57,
    "points": 43483,
    "population": "all",
    "scope": "G",
    "status": "COMPLETE",
    "subset": "all",
    "tested_groups": 18,
    "window": "full"
  },
  "head_gain_interaction": [
    {
      "bootstrap_ci95": [
        0.011714956690113734,
        0.026299765250112767
      ],
      "budget": "B",
      "by_seed": {
        "3407": 0.019745624349310372,
        "42": 0.01820158307773241
      },
      "by_split": {
        "G1": 0.0337445170624972,
        "G2": 0.004202690364545583
      },
      "causal_or_pure_capacity_claim": false,
      "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
      "interaction": 0.018973603713521386,
      "paired_batteries": 57,
      "points": 43483,
      "population": "all",
      "resamples": 2000,
      "seed": 20261029,
      "seeds_paired_and_averaged_before_resampling": true,
      "source": "ISU_ILCC",
      "status": "COMPLETE",
      "tested_groups": 18,
      "window": "full"
    },
    {
      "bootstrap_ci95": [
        0.0015607246196441995,
        0.00504691810850783
      ],
      "budget": "B",
      "by_seed": {
        "3407": 0.003466389197270223,
        "42": 0.003060536851811905
      },
      "by_split": {
        "G1": 0.00623615695011326,
        "G2": 0.0002907690989688641
      },
      "causal_or_pure_capacity_claim": false,
      "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
      "interaction": 0.003263463024541063,
      "paired_batteries": 57,
      "points": 5202,
      "population": "all",
      "resamples": 2000,
      "seed": 20261029,
      "seeds_paired_and_averaged_before_resampling": true,
      "source": "ISU_ILCC",
      "status": "COMPLETE",
      "tested_groups": 18,
      "window": "near"
    },
    {
      "bootstrap_ci95": [
        0.013213171945282364,
        0.026021850022663034
      ],
      "budget": "B",
      "by_seed": {
        "3407": 0.0189218654005818,
        "42": 0.01925037137908664
      },
      "by_split": {
        "G1": 0.03420921530731251,
        "G2": 0.003963021472355929
      },
      "causal_or_pure_capacity_claim": false,
      "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
      "interaction": 0.01908611838983422,
      "paired_batteries": 57,
      "points": 13789,
      "population": "all",
      "resamples": 2000,
      "seed": 20261029,
      "seeds_paired_and_averaged_before_resampling": true,
      "source": "ISU_ILCC",
      "status": "COMPLETE",
      "tested_groups": 18,
      "window": "mid"
    },
    {
      "bootstrap_ci95": [
        0.02285447084134792,
        0.050484657045806326
      ],
      "budget": "B",
      "by_seed": {
        "3407": 0.036909450181834245,
        "42": 0.03806525595624509
      },
      "by_split": {
        "G1": 0.06607737043474268,
        "G2": 0.008897335703336645
      },
      "causal_or_pure_capacity_claim": false,
      "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
      "interaction": 0.037487353069039664,
      "paired_batteries": 40,
      "points": 24492,
      "population": "all",
      "resamples": 2000,
      "seed": 20261029,
      "seeds_paired_and_averaged_before_resampling": true,
      "source": "ISU_ILCC",
      "status": "COMPLETE",
      "tested_groups": 17,
      "window": "far"
    },
    {
      "bootstrap_ci95": [
        0.010656376820672329,
        0.02754817828042429
      ],
      "budget": "B",
      "by_seed": {
        "3407": 0.020560367488111023,
        "42": 0.017383065770724668
      },
      "by_split": {
        "G1": 0.0346948347036542,
        "G2": 0.0032485985551814894
      },
      "causal_or_pure_capacity_claim": false,
      "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
      "interaction": 0.018971716629417847,
      "paired_batteries": 40,
      "points": 39212,
      "population": "B_joint",
      "resamples": 2000,
      "seed": 20261029,
      "seeds_paired_and_averaged_before_resampling": true,
      "source": "ISU_ILCC",
      "status": "COMPLETE",
      "tested_groups": 17,
      "window": "full"
    },
    {
      "bootstrap_ci95": [
        0.00048295408384887414,
        0.004407088218895485
      ],
      "budget": "B",
      "by_seed": {
        "3407": 0.002808328421312449,
        "42": 0.0019376352919284901
      },
      "by_split": {
        "G1": 0.004792088818029023,
        "G2": -4.6125104788082016e-05
      },
      "causal_or_pure_capacity_claim": false,
      "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
      "interaction": 0.0023729818566204704,
      "paired_batteries": 40,
      "points": 3673,
      "population": "B_joint",
      "resamples": 2000,
      "seed": 20261029,
      "seeds_paired_and_averaged_before_resampling": true,
      "source": "ISU_ILCC",
      "status": "COMPLETE",
      "tested_groups": 17,
      "window": "near"
    },
    {
      "bootstrap_ci95": [
        0.009381070126194326,
        0.024301662451562456
      ],
      "budget": "B",
      "by_seed": {
        "3407": 0.017926430697819743,
        "42": 0.015237580272884948
      },
      "by_split": {
        "G1": 0.03154208560964844,
        "G2": 0.0016219253610562506
      },
      "causal_or_pure_capacity_claim": false,
      "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
      "interaction": 0.01658200548535235,
      "paired_batteries": 40,
      "points": 11047,
      "population": "B_joint",
      "resamples": 2000,
      "seed": 20261029,
      "seeds_paired_and_averaged_before_resampling": true,
      "source": "ISU_ILCC",
      "status": "COMPLETE",
      "tested_groups": 17,
      "window": "mid"
    },
    {
      "bootstrap_ci95": [
        0.02391926668006461,
        0.0509161104266153
      ],
      "budget": "B",
      "by_seed": {
        "3407": 0.036909450181834245,
        "42": 0.03806525595624509
      },
      "by_split": {
        "G1": 0.06607737043474268,
        "G2": 0.008897335703336645
      },
      "causal_or_pure_capacity_claim": false,
      "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
      "interaction": 0.037487353069039664,
      "paired_batteries": 40,
      "points": 24492,
      "population": "B_joint",
      "resamples": 2000,
      "seed": 20261029,
      "seeds_paired_and_averaged_before_resampling": true,
      "source": "ISU_ILCC",
      "status": "COMPLETE",
      "tested_groups": 17,
      "window": "far"
    }
  ],
  "historical_development_exposure": true,
  "main_followup_decision": "完成已冻结P2，不因P1正负结果改架构/预算；B不能弥补A的外部反例。",
  "mamba_flow_direction": true,
  "mamba_head_gain": {
    "baseline": "HierMamba_Direct_B",
    "baseline_mae": 0.038915786457572044,
    "by_seed": {
      "3407": {
        "baseline_mae": 0.038131664451168626,
        "candidate_mae": 0.01746318906159605,
        "gain_abs": 0.020668475389572574,
        "gain_rel": 0.54202919508118
      },
      "42": {
        "baseline_mae": 0.03969990846397547,
        "candidate_mae": 0.01959222485412454,
        "gain_abs": 0.020107683609850928,
        "gain_rel": 0.5064919388440672
      }
    },
    "by_source": {
      "ISU_ILCC": {
        "baseline_mae": 0.038915786457572044,
        "candidate_mae": 0.018527706957860296,
        "gain_abs": 0.020388079499711748,
        "gain_rel": 0.5239025433018002
      }
    },
    "by_split": {
      "G1": {
        "baseline_mae": 0.05222248335507688,
        "candidate_mae": 0.017307823345458332,
        "gain_abs": 0.03491466000961854,
        "gain_rel": 0.66857525277423
      },
      "G2": {
        "baseline_mae": 0.025609089560067223,
        "candidate_mae": 0.019747590570262263,
        "gain_abs": 0.00586149898980496,
        "gain_rel": 0.22888353668554134
      }
    },
    "candidate": "HierMamba_Flow_B",
    "candidate_mae": 0.018527706957860296,
    "candidate_minus_baseline": -0.020388079499711748,
    "contrast": "HierMamba_Flow_B - HierMamba_Direct_B",
    "deterministic_baseline_reused_across_seeds": false,
    "gain_abs": 0.020388079499711748,
    "gain_rel": 0.5239025433018002,
    "improved_batteries": 47,
    "improved_battery_fraction": 0.8245614035087719,
    "improved_battery_fraction_by_seed": {
      "3407": 0.7894736842105263,
      "42": 0.7192982456140351
    },
    "improved_battery_fraction_by_split": {
      "G1": 0.896551724137931,
      "G2": 0.75
    },
    "improved_group_fraction": 0.9444444444444444,
    "improved_groups": 17,
    "missing": [],
    "paired_batteries": 57,
    "points": 43483,
    "population": "all",
    "scope": "G",
    "status": "COMPLETE",
    "subset": "all",
    "tested_groups": 18,
    "window": "full"
  },
  "mamba_vs_gru_flow": {
    "baseline": "HierGRU_Flow_B",
    "baseline_mae": 0.019748275875899245,
    "by_seed": {
      "3407": {
        "baseline_mae": 0.020666923997470613,
        "candidate_mae": 0.01746318906159605,
        "gain_abs": 0.0032037349358745616,
        "gain_rel": 0.15501750218206933
      },
      "42": {
        "baseline_mae": 0.01882962775432788,
        "candidate_mae": 0.01959222485412454,
        "gain_abs": -0.0007625970997966608,
        "gain_rel": -0.040499850010119416
      }
    },
    "by_source": {
      "ISU_ILCC": {
        "baseline_mae": 0.019748275875899245,
        "candidate_mae": 0.018527706957860296,
        "gain_abs": 0.0012205689180389487,
        "gain_rel": 0.06180635341075666
      }
    },
    "by_split": {
      "G1": {
        "baseline_mae": 0.0175643288688407,
        "candidate_mae": 0.017307823345458332,
        "gain_abs": 0.0002565055233823693,
        "gain_rel": 0.014603775942581713
      },
      "G2": {
        "baseline_mae": 0.02193222288295779,
        "candidate_mae": 0.019747590570262263,
        "gain_abs": 0.002184632312695528,
        "gain_rel": 0.09960833994592834
      }
    },
    "candidate": "HierMamba_Flow_B",
    "candidate_mae": 0.018527706957860296,
    "candidate_minus_baseline": -0.0012205689180389487,
    "contrast": "HierMamba_Flow_B - HierGRU_Flow_B",
    "deterministic_baseline_reused_across_seeds": false,
    "gain_abs": 0.0012205689180389487,
    "gain_rel": 0.06180635341075666,
    "improved_batteries": 37,
    "improved_battery_fraction": 0.6491228070175439,
    "improved_battery_fraction_by_seed": {
      "3407": 0.6842105263157895,
      "42": 0.6140350877192983
    },
    "improved_battery_fraction_by_split": {
      "G1": 0.6551724137931034,
      "G2": 0.6428571428571429
    },
    "improved_group_fraction": 0.6666666666666666,
    "improved_groups": 12,
    "missing": [],
    "paired_batteries": 57,
    "points": 43483,
    "population": "all",
    "scope": "G",
    "status": "COMPLETE",
    "subset": "all",
    "tested_groups": 18,
    "window": "full"
  },
  "novelty": "NOVELTY_NOT_YET_ESTABLISHED",
  "phase": "P1",
  "physical_state_identification": false,
  "resource": {
    "HierGRU_Flow_B": {
      "CI_is_gate": false,
      "baseline": "Ridge_RAW_B",
      "bootstrap": {
        "all_arms_paired": true,
        "baseline": "Ridge_RAW_B",
        "candidate": "HierGRU_Flow_B",
        "candidate_minus_baseline_ci95": [
          -0.004243148958311338,
          0.0011066481440165817
        ],
        "gain_abs_ci95": [
          -0.0011066481440165817,
          0.004243148958311338
        ],
        "gain_rel_ci95": [
          -0.05565286092093895,
          0.19552156173717636
        ],
        "interval_unstable": false,
        "new_blind_test": false,
        "population": "all",
        "resamples": 2000,
        "sampling_unit": "protocol_pair_within_source_G",
        "scope": "G",
        "seed": 20261029,
        "seed_risks_averaged_before_resampling": true,
        "subset": "all",
        "support": [
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "training_selection_uncertainty_included": false,
        "window": "full"
      },
      "candidate": "HierGRU_Flow_B",
      "full": {
        "baseline": "Ridge_RAW_B",
        "baseline_mae": 0.021354037849395612,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.021354037849395612,
            "candidate_mae": 0.020666923997470613,
            "gain_abs": 0.0006871138519249989,
            "gain_rel": 0.03217723302595188
          },
          "42": {
            "baseline_mae": 0.021354037849395612,
            "candidate_mae": 0.01882962775432788,
            "gain_abs": 0.0025244100950677327,
            "gain_rel": 0.11821699075705168
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.021354037849395612,
            "candidate_mae": 0.019748275875899245,
            "gain_abs": 0.0016057619734963675,
            "gain_rel": 0.07519711189150186
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.01807258707941662,
            "candidate_mae": 0.0175643288688407,
            "gain_abs": 0.0005082582105759188,
            "gain_rel": 0.02812315737323454
          },
          "G2": {
            "baseline_mae": 0.024635488619374604,
            "candidate_mae": 0.02193222288295779,
            "gain_abs": 0.0027032657364168128,
            "gain_rel": 0.10973055084001163
          }
        },
        "candidate": "HierGRU_Flow_B",
        "candidate_mae": 0.019748275875899245,
        "candidate_minus_baseline": -0.0016057619734963675,
        "contrast": "HierGRU_Flow_B - Ridge_RAW_B",
        "deterministic_baseline_reused_across_seeds": true,
        "gain_abs": 0.0016057619734963675,
        "gain_rel": 0.07519711189150186,
        "improved_batteries": 33,
        "improved_battery_fraction": 0.5789473684210527,
        "improved_battery_fraction_by_seed": {
          "3407": 0.49122807017543857,
          "42": 0.6491228070175439
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.5172413793103449,
          "G2": 0.6428571428571429
        },
        "improved_group_fraction": 0.5555555555555556,
        "improved_groups": 10,
        "missing": [],
        "paired_batteries": 57,
        "points": 43483,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "full"
      },
      "gates": {
        "full_absolute_gain_at_least_0_0005": true,
        "full_relative_gain_at_least_2_percent": true,
        "near_worsening_at_most_5_percent": true,
        "positive_each_split_and_seed_overall": true,
        "protocol_group_improvement_at_least_0_60": false
      },
      "near": {
        "baseline": "Ridge_RAW_B",
        "baseline_mae": 0.012178335476562156,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.012178335476562156,
            "candidate_mae": 0.011742015527814781,
            "gain_abs": 0.00043631994874737505,
            "gain_rel": 0.03582755209750098
          },
          "42": {
            "baseline_mae": 0.012178335476562156,
            "candidate_mae": 0.011545040386176856,
            "gain_abs": 0.0006332950903853007,
            "gain_rel": 0.05200177738608944
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.012178335476562156,
            "candidate_mae": 0.011643527956995818,
            "gain_abs": 0.0005348075195663379,
            "gain_rel": 0.04391466474179521
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.009440137113721502,
            "candidate_mae": 0.00935039191417246,
            "gain_abs": 8.974519954904267e-05,
            "gain_rel": 0.00950676864837011
          },
          "G2": {
            "baseline_mae": 0.01491653383940281,
            "candidate_mae": 0.013936663999819177,
            "gain_abs": 0.000979869839583633,
            "gain_rel": 0.0656901831305645
          }
        },
        "candidate": "HierGRU_Flow_B",
        "candidate_mae": 0.011643527956995818,
        "candidate_minus_baseline": -0.0005348075195663379,
        "contrast": "HierGRU_Flow_B - Ridge_RAW_B",
        "deterministic_baseline_reused_across_seeds": true,
        "gain_abs": 0.0005348075195663379,
        "gain_rel": 0.04391466474179521,
        "improved_batteries": 30,
        "improved_battery_fraction": 0.5263157894736842,
        "improved_battery_fraction_by_seed": {
          "3407": 0.5614035087719298,
          "42": 0.5087719298245614
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.4482758620689655,
          "G2": 0.6071428571428571
        },
        "improved_group_fraction": 0.5,
        "improved_groups": 9,
        "missing": [],
        "paired_batteries": 57,
        "points": 5202,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "near"
      },
      "pass": false,
      "reference_family_registered_before_training": true,
      "status": "NO_GO"
    },
    "HierMamba_Flow_B": {
      "CI_is_gate": false,
      "baseline": "Ridge_RAW_B",
      "bootstrap": {
        "all_arms_paired": true,
        "baseline": "Ridge_RAW_B",
        "candidate": "HierMamba_Flow_B",
        "candidate_minus_baseline_ci95": [
          -0.005330938615550952,
          -0.0003564038496443254
        ],
        "gain_abs_ci95": [
          0.0003564038496443254,
          0.005330938615550952
        ],
        "gain_rel_ci95": [
          0.016299556580220188,
          0.24096053622669159
        ],
        "interval_unstable": false,
        "new_blind_test": false,
        "population": "all",
        "resamples": 2000,
        "sampling_unit": "protocol_pair_within_source_G",
        "scope": "G",
        "seed": 20261029,
        "seed_risks_averaged_before_resampling": true,
        "subset": "all",
        "support": [
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "training_selection_uncertainty_included": false,
        "window": "full"
      },
      "candidate": "HierMamba_Flow_B",
      "full": {
        "baseline": "Ridge_RAW_B",
        "baseline_mae": 0.021354037849395612,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.021354037849395612,
            "candidate_mae": 0.01746318906159605,
            "gain_abs": 0.0038908487877995605,
            "gain_rel": 0.18220670091720775
          },
          "42": {
            "baseline_mae": 0.021354037849395612,
            "candidate_mae": 0.01959222485412454,
            "gain_abs": 0.001761812995271072,
            "gain_rel": 0.08250491114124052
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.021354037849395612,
            "candidate_mae": 0.018527706957860296,
            "gain_abs": 0.0028263308915353162,
            "gain_rel": 0.13235580602922414
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.01807258707941662,
            "candidate_mae": 0.017307823345458332,
            "gain_abs": 0.0007647637339582881,
            "gain_rel": 0.04231622902673957
          },
          "G2": {
            "baseline_mae": 0.024635488619374604,
            "candidate_mae": 0.019747590570262263,
            "gain_abs": 0.004887898049112341,
            "gain_rel": 0.1984088127754141
          }
        },
        "candidate": "HierMamba_Flow_B",
        "candidate_mae": 0.018527706957860296,
        "candidate_minus_baseline": -0.0028263308915353162,
        "contrast": "HierMamba_Flow_B - Ridge_RAW_B",
        "deterministic_baseline_reused_across_seeds": true,
        "gain_abs": 0.0028263308915353162,
        "gain_rel": 0.13235580602922414,
        "improved_batteries": 35,
        "improved_battery_fraction": 0.6140350877192983,
        "improved_battery_fraction_by_seed": {
          "3407": 0.631578947368421,
          "42": 0.6140350877192983
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.5862068965517241,
          "G2": 0.6428571428571429
        },
        "improved_group_fraction": 0.7222222222222222,
        "improved_groups": 13,
        "missing": [],
        "paired_batteries": 57,
        "points": 43483,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "full"
      },
      "gates": {
        "full_absolute_gain_at_least_0_0005": true,
        "full_relative_gain_at_least_2_percent": true,
        "near_worsening_at_most_5_percent": true,
        "positive_each_split_and_seed_overall": true,
        "protocol_group_improvement_at_least_0_60": true
      },
      "near": {
        "baseline": "Ridge_RAW_B",
        "baseline_mae": 0.012178335476562156,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.012178335476562156,
            "candidate_mae": 0.011207137132647427,
            "gain_abs": 0.0009711983439147295,
            "gain_rel": 0.07974803664949545
          },
          "42": {
            "baseline_mae": 0.012178335476562156,
            "candidate_mae": 0.011682043117778696,
            "gain_abs": 0.0004962923587834601,
            "gain_rel": 0.04075206827226929
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.012178335476562156,
            "candidate_mae": 0.011444590125213061,
            "gain_abs": 0.0007337453513490948,
            "gain_rel": 0.06025005246088237
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.009440137113721502,
            "candidate_mae": 0.009101593594013769,
            "gain_abs": 0.0003385435197077336,
            "gain_rel": 0.035862140097059736
          },
          "G2": {
            "baseline_mae": 0.01491653383940281,
            "candidate_mae": 0.013787586656412356,
            "gain_abs": 0.0011289471829904543,
            "gain_rel": 0.07568428397274712
          }
        },
        "candidate": "HierMamba_Flow_B",
        "candidate_mae": 0.011444590125213061,
        "candidate_minus_baseline": -0.0007337453513490948,
        "contrast": "HierMamba_Flow_B - Ridge_RAW_B",
        "deterministic_baseline_reused_across_seeds": true,
        "gain_abs": 0.0007337453513490948,
        "gain_rel": 0.06025005246088237,
        "improved_batteries": 32,
        "improved_battery_fraction": 0.5614035087719298,
        "improved_battery_fraction_by_seed": {
          "3407": 0.5964912280701754,
          "42": 0.5263157894736842
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.4827586206896552,
          "G2": 0.6428571428571429
        },
        "improved_group_fraction": 0.5555555555555556,
        "improved_groups": 10,
        "missing": [],
        "paired_batteries": 57,
        "points": 5202,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "near"
      },
      "pass": true,
      "reference_family_registered_before_training": true,
      "status": "PASS"
    }
  },
  "scope": {
    "P3_gate_source_validation_only": true,
    "frozen_weights_reused_only_same_split_and_seed": true,
    "historically_exposed_development": true,
    "same_V1_1_and_population": true
  },
  "source": "ISU_ILCC",
  "status": "COMPLETE"
}
```

## P2：原人口、两种子及同电池近远端


结果标签：SSM_INTERNAL_CARRY_NOT_SUPPORTED。MAE/RMSE单位为真实SOH比例；误差=.2*(encoded_pred−target)。先电池再协议组等权、再G与seed平均风险，不集成预测。RMSE逐电池开方后同层级平均。near101–200、mid201–500、far501–5000；B_joint固定同电池同时有near/far支持。

| 模型 | 窗口 | 人口 | MAE | RMSE | bias | 电池 | 组 | 评分点 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HierGRU_Flow_A | far | B_joint | 0.027426558922243896 | 0.02990472261771326 | 0.010409562360607125 | 40 | 17 | 24492 |
| HierGRU_Flow_A | full | B_joint | 0.020229915443241934 | 0.02374977453037689 | -0.002455431930214773 | 40 | 17 | 39212 |
| HierGRU_Flow_A | mid | B_joint | 0.02078323155989066 | 0.022557464558143774 | -0.009830645917566232 | 40 | 17 | 11047 |
| HierGRU_Flow_A | near | B_joint | 0.01276004045850284 | 0.015433102756480275 | -0.005137538835194761 | 40 | 17 | 3673 |
| HierGRU_Flow_A | far | all | 0.027426558922243896 | 0.02990472261771326 | 0.010409562360607125 | 40 | 17 | 24492 |
| HierGRU_Flow_A | full | all | 0.019073671421851773 | 0.02301722676768957 | 0.0022643941301301175 | 57 | 18 | 43483 |
| HierGRU_Flow_A | mid | all | 0.021081525051704596 | 0.023299233403621365 | -0.000858430536229852 | 57 | 18 | 13789 |
| HierGRU_Flow_A | near | all | 0.011525360554255366 | 0.013967352623556858 | -0.003053635481448404 | 57 | 18 | 5202 |
| HierMamba_Flow_A | far | B_joint | 0.027783311553955088 | 0.03022244818793397 | 0.0046660531421855184 | 40 | 17 | 24492 |
| HierMamba_Flow_A | full | B_joint | 0.021165230092451547 | 0.024523394668723296 | -0.006357197324188674 | 40 | 17 | 39212 |
| HierMamba_Flow_A | mid | B_joint | 0.021820749472205553 | 0.02333832870357179 | -0.013244534396829164 | 40 | 17 | 11047 |
| HierMamba_Flow_A | near | B_joint | 0.012911018452903872 | 0.01564005192298392 | -0.005821612690442944 | 40 | 17 | 3673 |
| HierMamba_Flow_A | far | all | 0.027783311553955088 | 0.03022244818793397 | 0.0046660531421855184 | 40 | 17 | 24492 |
| HierMamba_Flow_A | full | all | 0.01959056322860304 | 0.02339395773352264 | -0.0009896593001772272 | 57 | 18 | 43483 |
| HierMamba_Flow_A | mid | all | 0.021315083012161277 | 0.02331503645208472 | -0.003966181471858073 | 57 | 18 | 13789 |
| HierMamba_Flow_A | near | all | 0.011575042393237938 | 0.014039259823326926 | -0.0036946748216499193 | 57 | 18 | 5202 |
| Mamba_SSMBypass_A | far | B_joint | 0.030607360266021972 | 0.03331176932392563 | 0.008621379023079398 | 40 | 17 | 24492 |
| Mamba_SSMBypass_A | full | B_joint | 0.023124007492502423 | 0.026769595105954242 | -0.004996760145788816 | 40 | 17 | 39212 |
| Mamba_SSMBypass_A | mid | B_joint | 0.02254305993074384 | 0.02421344560581329 | -0.013486689231454106 | 40 | 17 | 11047 |
| Mamba_SSMBypass_A | near | B_joint | 0.013467666730227285 | 0.016136402771132777 | -0.006682410931318327 | 40 | 17 | 3673 |
| Mamba_SSMBypass_A | far | all | 0.030607360266021972 | 0.03331176932392563 | 0.008621379023079398 | 40 | 17 | 24492 |
| Mamba_SSMBypass_A | full | all | 0.02122102554267194 | 0.02524751546891457 | -0.0002252588167002017 | 57 | 18 | 43483 |
| Mamba_SSMBypass_A | mid | all | 0.021835045457515717 | 0.023946548450348853 | -0.004373637216551821 | 57 | 18 | 13789 |
| Mamba_SSMBypass_A | near | all | 0.0120434597490163 | 0.014431073430372756 | -0.004563308468317852 | 57 | 18 | 5202 |
| Mamba_SSMCarry_A | far | B_joint | 0.030653008167602393 | 0.03326466467711982 | 0.009171125781819554 | 40 | 17 | 24492 |
| Mamba_SSMCarry_A | full | B_joint | 0.02265527616693691 | 0.026319590768351546 | -0.00470013074970552 | 40 | 17 | 39212 |
| Mamba_SSMCarry_A | mid | B_joint | 0.022193955534598082 | 0.023878024046011317 | -0.012036301712129514 | 40 | 17 | 11047 |
| Mamba_SSMCarry_A | near | B_joint | 0.013190479427527808 | 0.015878690619892687 | -0.006196583801003658 | 40 | 17 | 3673 |
| Mamba_SSMCarry_A | far | all | 0.030653008167602393 | 0.03326466467711982 | 0.009171125781819554 | 40 | 17 | 24492 |
| Mamba_SSMCarry_A | full | all | 0.021100514655667247 | 0.0251709785819111 | 7.503849749799477e-05 | 57 | 18 | 43483 |
| Mamba_SSMCarry_A | mid | all | 0.02210917102618992 | 0.024203685334715196 | -0.003075081556116922 | 57 | 18 | 13789 |
| Mamba_SSMCarry_A | near | all | 0.0118938799662102 | 0.01434073021130795 | -0.004103588315395815 | 57 | 18 | 5202 |
| Ridge_RAW_A | far | B_joint | 0.02788561923411519 | 0.030447739045583105 | 0.0019137609991794306 | 40 | 17 | 24492 |
| Ridge_RAW_A | full | B_joint | 0.022879629234307947 | 0.02664207953681693 | -0.003949152922680603 | 40 | 17 | 39212 |
| Ridge_RAW_A | mid | B_joint | 0.02318525741680483 | 0.025005819792035956 | -0.011446236207451837 | 40 | 17 | 11047 |
| Ridge_RAW_A | near | B_joint | 0.012619653435763871 | 0.015488292612944623 | -0.003286084082959641 | 40 | 17 | 3673 |
| Ridge_RAW_A | far | all | 0.02788561923411519 | 0.030447739045583105 | 0.0019137609991794306 | 40 | 17 | 24492 |
| Ridge_RAW_A | full | all | 0.021356059099578058 | 0.025364057990829837 | 0.0012839148924479755 | 57 | 18 | 43483 |
| Ridge_RAW_A | mid | all | 0.022855602709522915 | 0.02491826900148223 | -0.0028053603170703724 | 57 | 18 | 13789 |
| Ridge_RAW_A | near | all | 0.012174835705870746 | 0.014807238371026057 | -0.00174699795153545 | 57 | 18 | 5202 |
| Ridge_S_A | far | B_joint | 0.05290379593478087 | 0.05777691754436213 | 0.03512425583669028 | 40 | 17 | 24492 |
| Ridge_S_A | full | B_joint | 0.03571951500385741 | 0.043633446425503236 | 0.01191149656866279 | 40 | 17 | 39212 |
| Ridge_S_A | mid | B_joint | 0.03331835927525728 | 0.03531878169497079 | -0.006461751350948293 | 40 | 17 | 11047 |
| Ridge_S_A | near | B_joint | 0.014463364449038518 | 0.017831422833213623 | -0.0029631793536077367 | 40 | 17 | 3673 |
| Ridge_S_A | far | all | 0.05290379593478087 | 0.05777691754436213 | 0.03512425583669028 | 40 | 17 | 24492 |
| Ridge_S_A | full | all | 0.03481081253050594 | 0.04263363364122164 | 0.015921423105279556 | 57 | 18 | 43483 |
| Ridge_S_A | mid | all | 0.03534293926709092 | 0.037779804924978566 | 0.004238540145044599 | 57 | 18 | 13789 |
| Ridge_S_A | near | all | 0.01379226208825953 | 0.0169891034529866 | -0.0004977415721138878 | 57 | 18 | 5202 |

| candidate−baseline | 人口 | 窗口 | 绝对收益 | 相对收益 | 改善电池比例 | 改善组比例 | 电池 | 组 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mamba_SSMCarry_A - Mamba_SSMBypass_A | all | full | 0.00012051088700469267 | 0.005678843690299764 | 0.45614035087719296 | 0.5 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - Mamba_SSMBypass_A | all | near | 0.00014957978280609983 | 0.01242000105645036 | 0.5614035087719298 | 0.6666666666666666 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - Mamba_SSMBypass_A | all | mid | -0.00027412556867420154 | -0.012554385069065489 | 0.40350877192982454 | 0.4444444444444444 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - Mamba_SSMBypass_A | all | far | -4.5647901580420785e-05 | -0.0014914027601098194 | 0.475 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - Mamba_SSMBypass_A | B_joint | full | 0.00046873132556551206 | 0.020270332714495548 | 0.4 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - Mamba_SSMBypass_A | B_joint | near | 0.0002771873026994765 | 0.02058168710674641 | 0.5 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - Mamba_SSMBypass_A | B_joint | mid | 0.00034910439614575794 | 0.015486114006628502 | 0.375 | 0.4117647058823529 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - Mamba_SSMBypass_A | B_joint | far | -4.5647901580420785e-05 | -0.0014914027601098194 | 0.475 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - HierMamba_Flow_A | all | full | -0.0015099514270642059 | -0.07707544747154658 | 0.3684210526315789 | 0.3888888888888889 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - HierMamba_Flow_A | all | near | -0.0003188375729722623 | -0.02754526179174299 | 0.43859649122807015 | 0.4444444444444444 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - HierMamba_Flow_A | all | mid | -0.0007940880140286412 | -0.03725474648987179 | 0.42105263157894735 | 0.4444444444444444 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - HierMamba_Flow_A | all | far | -0.0028696966136473046 | -0.10328850137516417 | 0.325 | 0.35294117647058826 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - HierMamba_Flow_A | B_joint | full | -0.0014900460744853641 | -0.0704006556024534 | 0.4 | 0.35294117647058826 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - HierMamba_Flow_A | B_joint | near | -0.00027946097462393585 | -0.021645153373712443 | 0.45 | 0.4117647058823529 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - HierMamba_Flow_A | B_joint | mid | -0.00037320606239252957 | -0.017103265076568765 | 0.5 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - HierMamba_Flow_A | B_joint | far | -0.0028696966136473046 | -0.10328850137516417 | 0.325 | 0.35294117647058826 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - HierGRU_Flow_A | all | full | -0.0020268432338154743 | -0.10626392732619999 | 0.24561403508771928 | 0.2222222222222222 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - HierGRU_Flow_A | all | near | -0.00036851941195483427 | -0.03197465365357012 | 0.3684210526315789 | 0.3333333333333333 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - HierGRU_Flow_A | all | mid | -0.001027645974485323 | -0.048746282442324075 | 0.3333333333333333 | 0.3333333333333333 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - HierGRU_Flow_A | all | far | -0.0032264492453584967 | -0.11763959359632731 | 0.25 | 0.23529411764705882 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - HierGRU_Flow_A | B_joint | full | -0.002425360723694977 | -0.11988981024165378 | 0.175 | 0.11764705882352941 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - HierGRU_Flow_A | B_joint | near | -0.0004304389690249679 | -0.03373335456300521 | 0.35 | 0.4117647058823529 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - HierGRU_Flow_A | B_joint | mid | -0.0014107239747074216 | -0.06787798955336488 | 0.275 | 0.29411764705882354 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - HierGRU_Flow_A | B_joint | far | -0.0032264492453584967 | -0.11763959359632731 | 0.25 | 0.23529411764705882 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_RAW_A | all | full | 0.0002555444439108108 | 0.011965898891704215 | 0.5087719298245614 | 0.4444444444444444 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_RAW_A | all | near | 0.00028095573966054575 | 0.023076758196011463 | 0.5263157894736842 | 0.5 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_RAW_A | all | mid | 0.0007464316833329966 | 0.032658586729020785 | 0.5614035087719298 | 0.5 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_RAW_A | all | far | -0.0027673889334872033 | -0.09924072010929516 | 0.45 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_RAW_A | B_joint | full | 0.00022435306737103589 | 0.009805799957396994 | 0.475 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_RAW_A | B_joint | near | -0.0005708259917639371 | -0.04523309571610156 | 0.475 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_RAW_A | B_joint | mid | 0.0009913018822067486 | 0.04275569877814884 | 0.55 | 0.5882352941176471 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_RAW_A | B_joint | far | -0.0027673889334872033 | -0.09924072010929516 | 0.45 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_S_A | all | full | 0.013710297874838694 | 0.3938517052086583 | 0.7543859649122807 | 0.7777777777777778 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_S_A | all | near | 0.0018983821220493295 | 0.13764109976312738 | 0.5263157894736842 | 0.6666666666666666 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_S_A | all | mid | 0.013233768240901004 | 0.3744388133904709 | 0.7894736842105263 | 0.7222222222222222 | 57 | 18 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_S_A | all | far | 0.022250787767178475 | 0.42058962639673275 | 0.825 | 0.8235294117647058 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_S_A | B_joint | full | 0.013064238836920497 | 0.36574513499160527 | 0.725 | 0.7058823529411765 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_S_A | B_joint | near | 0.0012728850215107095 | 0.08800753282513926 | 0.525 | 0.5882352941176471 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_S_A | B_joint | mid | 0.011124403740659199 | 0.3338820993181483 | 0.75 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| Mamba_SSMCarry_A - Ridge_S_A | B_joint | far | 0.022250787767178475 | 0.42058962639673275 | 0.825 | 0.8235294117647058 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - HierMamba_Flow_A | all | full | -0.0016304623140688985 | -0.08322692385323335 | 0.47368421052631576 | 0.3888888888888889 | 57 | 18 | COMPLETE |
| Mamba_SSMBypass_A - HierMamba_Flow_A | all | near | -0.0004684173557783621 | -0.04046787388459228 | 0.40350877192982454 | 0.2777777777777778 | 57 | 18 | COMPLETE |
| Mamba_SSMBypass_A - HierMamba_Flow_A | all | mid | -0.0005199624453544396 | -0.024394108390653518 | 0.49122807017543857 | 0.5 | 57 | 18 | COMPLETE |
| Mamba_SSMBypass_A - HierMamba_Flow_A | all | far | -0.0028240487120668838 | -0.10164550422949373 | 0.475 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - HierMamba_Flow_A | B_joint | full | -0.001958777400050876 | -0.09254694569795688 | 0.5 | 0.4117647058823529 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - HierMamba_Flow_A | B_joint | near | -0.0005566482773234124 | -0.043114203527314626 | 0.375 | 0.23529411764705882 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - HierMamba_Flow_A | B_joint | mid | -0.0007223104585382875 | -0.033102000435793436 | 0.55 | 0.5882352941176471 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - HierMamba_Flow_A | B_joint | far | -0.0028240487120668838 | -0.10164550422949373 | 0.475 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_RAW_A | all | full | 0.00013503355690611812 | 0.0063229623160569945 | 0.5087719298245614 | 0.5555555555555556 | 57 | 18 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_RAW_A | all | near | 0.00013137595685444592 | 0.010790778621439302 | 0.543859649122807 | 0.5 | 57 | 18 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_RAW_A | all | mid | 0.0010205572520071982 | 0.0446523885183731 | 0.6140350877192983 | 0.5555555555555556 | 57 | 18 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_RAW_A | all | far | -0.0027217410319067825 | -0.09760375084577688 | 0.375 | 0.35294117647058826 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_RAW_A | B_joint | full | -0.00024437825819447617 | -0.010681041012152049 | 0.475 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_RAW_A | B_joint | near | -0.0008480132944634136 | -0.06719782748234268 | 0.5 | 0.4117647058823529 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_RAW_A | B_joint | mid | 0.0006421974860609907 | 0.027698527323467264 | 0.625 | 0.5882352941176471 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_RAW_A | B_joint | far | -0.0027217410319067825 | -0.09760375084577688 | 0.375 | 0.35294117647058826 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_S_A | all | full | 0.013589786987834002 | 0.3903898243088923 | 0.7719298245614035 | 0.7777777777777778 | 57 | 18 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_S_A | all | near | 0.0017488023392432297 | 0.12679590396791207 | 0.5263157894736842 | 0.6111111111111112 | 57 | 18 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_S_A | all | mid | 0.013507893809575205 | 0.3821949755648334 | 0.7543859649122807 | 0.7222222222222222 | 57 | 18 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_S_A | all | far | 0.022296435668758895 | 0.42145247377420064 | 0.8 | 0.8823529411764706 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_S_A | B_joint | full | 0.012595507511354985 | 0.3526225792817953 | 0.725 | 0.7058823529411765 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_S_A | B_joint | near | 0.000995697718811233 | 0.06884274556722686 | 0.525 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_S_A | B_joint | mid | 0.01077529934451344 | 0.32340426056079363 | 0.7 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| Mamba_SSMBypass_A - Ridge_S_A | B_joint | far | 0.022296435668758895 | 0.42145247377420064 | 0.8 | 0.8823529411764706 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | all | full | 0.0017654958709750167 | 0.08266955353246323 | 0.6491228070175439 | 0.6666666666666666 | 57 | 18 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | all | near | 0.000599793312632808 | 0.04926500259412829 | 0.5614035087719298 | 0.5555555555555556 | 57 | 18 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | all | mid | 0.0015405196973616378 | 0.06740227842338944 | 0.6666666666666666 | 0.6111111111111112 | 57 | 18 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | all | far | 0.00010230768016010125 | 0.0036688330031752823 | 0.5 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | full | 0.0017143991418564 | 0.07493124666922761 | 0.625 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | near | -0.00029136501714000125 | -0.023088194824295097 | 0.5 | 0.47058823529411764 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | mid | 0.0013645079445992782 | 0.05885239573015366 | 0.65 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_RAW_A | B_joint | far | 0.00010230768016010125 | 0.0036688330031752823 | 0.5 | 0.5294117647058824 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | all | full | 0.0152202493019029 | 0.4372276369178358 | 0.7543859649122807 | 0.7777777777777778 | 57 | 18 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | all | near | 0.002217219695021592 | 0.16075823391646313 | 0.5614035087719298 | 0.7222222222222222 | 57 | 18 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | all | mid | 0.014027856254929645 | 0.3969068941583895 | 0.7719298245614035 | 0.7222222222222222 | 57 | 18 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | all | far | 0.02512048438082578 | 0.4748333070805353 | 0.775 | 0.8823529411764706 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | B_joint | full | 0.014554284911405861 | 0.40746031713572034 | 0.7 | 0.7058823529411765 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | B_joint | near | 0.0015523459961346454 | 0.10732952222868454 | 0.55 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | B_joint | mid | 0.011497609803051728 | 0.3450833130186584 | 0.725 | 0.6470588235294118 | 40 | 17 | COMPLETE |
| HierMamba_Flow_A - Ridge_S_A | B_joint | far | 0.02512048438082578 | 0.4748333070805353 | 0.775 | 0.8823529411764706 | 40 | 17 | COMPLETE |

正收益=baseline MAE−candidate MAE。逐G/seed/组、全部未改善组与预测范围见同阶段CSV，不挑最好域/seed。bootstrap2000次、seed20261029，先平均配对seed风险再在G内重采样协议组；不把seed当独立电池，不包含重训/选模不确定性，CI不作额外门槛。所有主比较及B_joint CI见该阶段BOOTSTRAP.json。

结构/资源判定：

```json
{
  "P3_entry_depends_on_new_test": false,
  "Ridge_RAW_resource": {
    "CI_is_gate": false,
    "baseline": "Ridge_RAW_A",
    "bootstrap": {
      "all_arms_paired": true,
      "baseline": "Ridge_RAW_A",
      "candidate": "Mamba_SSMCarry_A",
      "candidate_minus_baseline_ci95": [
        -0.0038440914235901434,
        0.0032250239319738267
      ],
      "gain_abs_ci95": [
        -0.0032250239319738267,
        0.0038440914235901434
      ],
      "gain_rel_ci95": [
        -0.15299511058765547,
        0.17812479688801364
      ],
      "interval_unstable": false,
      "new_blind_test": false,
      "population": "all",
      "resamples": 2000,
      "sampling_unit": "protocol_pair_within_source_G",
      "scope": "G",
      "seed": 20261029,
      "seed_risks_averaged_before_resampling": true,
      "subset": "all",
      "support": [
        {
          "groups": 9,
          "interval_unstable": false,
          "source_dataset": "ISU_ILCC",
          "split": "G1"
        },
        {
          "groups": 9,
          "interval_unstable": false,
          "source_dataset": "ISU_ILCC",
          "split": "G2"
        }
      ],
      "training_selection_uncertainty_included": false,
      "window": "full"
    },
    "candidate": "Mamba_SSMCarry_A",
    "full": {
      "baseline": "Ridge_RAW_A",
      "baseline_mae": 0.021356059099578058,
      "by_seed": {
        "3407": {
          "baseline_mae": 0.021356059099578058,
          "candidate_mae": 0.020202607263793568,
          "gain_abs": 0.00115345183578449,
          "gain_rel": 0.054010519001011725
        },
        "42": {
          "baseline_mae": 0.021356059099578058,
          "candidate_mae": 0.021998422047540926,
          "gain_abs": -0.0006423629479628684,
          "gain_rel": -0.030078721217603292
        }
      },
      "by_source": {
        "ISU_ILCC": {
          "baseline_mae": 0.021356059099578058,
          "candidate_mae": 0.021100514655667247,
          "gain_abs": 0.0002555444439108108,
          "gain_rel": 0.011965898891704215
        }
      },
      "by_split": {
        "G1": {
          "baseline_mae": 0.018062177347778326,
          "candidate_mae": 0.018651808805094858,
          "gain_abs": -0.000589631457316532,
          "gain_rel": -0.0326445392470392
        },
        "G2": {
          "baseline_mae": 0.02464994085137779,
          "candidate_mae": 0.023549220506239636,
          "gain_abs": 0.0011007203451381536,
          "gain_rel": 0.04465407652597388
        }
      },
      "candidate": "Mamba_SSMCarry_A",
      "candidate_mae": 0.021100514655667247,
      "candidate_minus_baseline": -0.0002555444439108108,
      "contrast": "Mamba_SSMCarry_A - Ridge_RAW_A",
      "deterministic_baseline_reused_across_seeds": true,
      "gain_abs": 0.0002555444439108108,
      "gain_rel": 0.011965898891704215,
      "improved_batteries": 29,
      "improved_battery_fraction": 0.5087719298245614,
      "improved_battery_fraction_by_seed": {
        "3407": 0.49122807017543857,
        "42": 0.5263157894736842
      },
      "improved_battery_fraction_by_split": {
        "G1": 0.4827586206896552,
        "G2": 0.5357142857142857
      },
      "improved_group_fraction": 0.4444444444444444,
      "improved_groups": 8,
      "missing": [],
      "paired_batteries": 57,
      "points": 43483,
      "population": "all",
      "scope": "G",
      "status": "COMPLETE",
      "subset": "all",
      "tested_groups": 18,
      "window": "full"
    },
    "gates": {
      "full_absolute_gain_at_least_0_0005": false,
      "full_relative_gain_at_least_2_percent": false,
      "near_worsening_at_most_5_percent": true,
      "positive_each_split_and_seed_overall": false,
      "protocol_group_improvement_at_least_0_60": false
    },
    "near": {
      "baseline": "Ridge_RAW_A",
      "baseline_mae": 0.012174835705870746,
      "by_seed": {
        "3407": {
          "baseline_mae": 0.012174835705870746,
          "candidate_mae": 0.011860374253947384,
          "gain_abs": 0.00031446145192336183,
          "gain_rel": 0.025828804553947902
        },
        "42": {
          "baseline_mae": 0.012174835705870746,
          "candidate_mae": 0.011927385678473016,
          "gain_abs": 0.00024745002739772967,
          "gain_rel": 0.02032471183807503
        }
      },
      "by_source": {
        "ISU_ILCC": {
          "baseline_mae": 0.012174835705870746,
          "candidate_mae": 0.0118938799662102,
          "gain_abs": 0.00028095573966054575,
          "gain_rel": 0.023076758196011463
        }
      },
      "by_split": {
        "G1": {
          "baseline_mae": 0.009453893854302101,
          "candidate_mae": 0.009770616664499172,
          "gain_abs": -0.0003167228101970711,
          "gain_rel": -0.03350183692330571
        },
        "G2": {
          "baseline_mae": 0.01489577755743939,
          "candidate_mae": 0.014017143267921226,
          "gain_abs": 0.0008786342895181643,
          "gain_rel": 0.05898545988150504
        }
      },
      "candidate": "Mamba_SSMCarry_A",
      "candidate_mae": 0.0118938799662102,
      "candidate_minus_baseline": -0.00028095573966054575,
      "contrast": "Mamba_SSMCarry_A - Ridge_RAW_A",
      "deterministic_baseline_reused_across_seeds": true,
      "gain_abs": 0.00028095573966054575,
      "gain_rel": 0.023076758196011463,
      "improved_batteries": 30,
      "improved_battery_fraction": 0.5263157894736842,
      "improved_battery_fraction_by_seed": {
        "3407": 0.5614035087719298,
        "42": 0.5087719298245614
      },
      "improved_battery_fraction_by_split": {
        "G1": 0.41379310344827586,
        "G2": 0.6428571428571429
      },
      "improved_group_fraction": 0.5,
      "improved_groups": 9,
      "missing": [],
      "paired_batteries": 57,
      "points": 5202,
      "population": "all",
      "scope": "G",
      "status": "COMPLETE",
      "subset": "all",
      "tested_groups": 18,
      "window": "near"
    },
    "pass": false,
    "reference_family_registered_before_training": true,
    "status": "NO_GO"
  },
  "additional_training_authorized": false,
  "bootstrap_CI_is_gate": false,
  "carry_finding": "SSM_INTERNAL_CARRY_NOT_SUPPORTED",
  "development_resource_pass": false,
  "execution_flags": {
    "complete_units": 8,
    "effective_successful_updates": 3275,
    "new_neural_units": 8,
    "readout_failures": [],
    "real_data_debug_updates": 0
  },
  "finding": "SSM_INTERNAL_CARRY_NOT_SUPPORTED",
  "historical_development_exposure": true,
  "internal_carry_direction_supported": false,
  "internal_carry_effect": {
    "baseline": "Mamba_SSMBypass_A",
    "baseline_mae": 0.02122102554267194,
    "by_seed": {
      "3407": {
        "baseline_mae": 0.020422045225889796,
        "candidate_mae": 0.020202607263793568,
        "gain_abs": 0.00021943796209622848,
        "gain_rel": 0.010745151118265017
      },
      "42": {
        "baseline_mae": 0.02202000585945408,
        "candidate_mae": 0.021998422047540926,
        "gain_abs": 2.1583811913153395e-05,
        "gain_rel": 0.0009801910158841575
      }
    },
    "by_source": {
      "ISU_ILCC": {
        "baseline_mae": 0.02122102554267194,
        "candidate_mae": 0.021100514655667247,
        "gain_abs": 0.00012051088700469267,
        "gain_rel": 0.005678843690299764
      }
    },
    "by_split": {
      "G1": {
        "baseline_mae": 0.019709592421274964,
        "candidate_mae": 0.018651808805094858,
        "gain_abs": 0.0010577836161801066,
        "gain_rel": 0.05366846729099846
      },
      "G2": {
        "baseline_mae": 0.022732458664068908,
        "candidate_mae": 0.023549220506239636,
        "gain_abs": -0.0008167618421707282,
        "gain_rel": -0.035929322658868744
      }
    },
    "candidate": "Mamba_SSMCarry_A",
    "candidate_mae": 0.021100514655667247,
    "candidate_minus_baseline": -0.00012051088700469267,
    "contrast": "Mamba_SSMCarry_A - Mamba_SSMBypass_A",
    "deterministic_baseline_reused_across_seeds": false,
    "gain_abs": 0.00012051088700469267,
    "gain_rel": 0.005678843690299764,
    "improved_batteries": 26,
    "improved_battery_fraction": 0.45614035087719296,
    "improved_battery_fraction_by_seed": {
      "3407": 0.5087719298245614,
      "42": 0.5087719298245614
    },
    "improved_battery_fraction_by_split": {
      "G1": 0.5172413793103449,
      "G2": 0.39285714285714285
    },
    "improved_group_fraction": 0.5,
    "improved_groups": 9,
    "missing": [],
    "paired_batteries": 57,
    "points": 43483,
    "population": "all",
    "scope": "G",
    "status": "COMPLETE",
    "subset": "all",
    "tested_groups": 18,
    "window": "full"
  },
  "internal_carry_effect_CI": {
    "all_arms_paired": true,
    "baseline": "Mamba_SSMBypass_A",
    "candidate": "Mamba_SSMCarry_A",
    "candidate_minus_baseline_ci95": [
      -0.001611937220313524,
      0.001255976366029018
    ],
    "gain_abs_ci95": [
      -0.001255976366029018,
      0.001611937220313524
    ],
    "gain_rel_ci95": [
      -0.07461620504226796,
      0.06894544112098033
    ],
    "interval_unstable": false,
    "new_blind_test": false,
    "population": "all",
    "resamples": 2000,
    "sampling_unit": "protocol_pair_within_source_G",
    "scope": "G",
    "seed": 20261029,
    "seed_risks_averaged_before_resampling": true,
    "subset": "all",
    "support": [
      {
        "groups": 9,
        "interval_unstable": false,
        "source_dataset": "ISU_ILCC",
        "split": "G1"
      },
      {
        "groups": 9,
        "interval_unstable": false,
        "source_dataset": "ISU_ILCC",
        "split": "G2"
      }
    ],
    "training_selection_uncertainty_included": false,
    "window": "full"
  },
  "main_followup_decision": "按源验证预登记门槛决定P3并完成全部报告；本轮不追加变体或种子。",
  "novelty": "NOVELTY_NOT_YET_ESTABLISHED",
  "old_pooled_flow_comparison": {
    "baseline": "HierMamba_Flow_A",
    "baseline_mae": 0.01959056322860304,
    "by_seed": {
      "3407": {
        "baseline_mae": 0.018334451718719804,
        "candidate_mae": 0.020202607263793568,
        "gain_abs": -0.0018681555450737637,
        "gain_rel": -0.10189317759452514
      },
      "42": {
        "baseline_mae": 0.020846674738486278,
        "candidate_mae": 0.021998422047540926,
        "gain_abs": -0.001151747309054648,
        "gain_rel": -0.05524849039488966
      }
    },
    "by_source": {
      "ISU_ILCC": {
        "baseline_mae": 0.01959056322860304,
        "candidate_mae": 0.021100514655667247,
        "gain_abs": -0.0015099514270642059,
        "gain_rel": -0.07707544747154658
      }
    },
    "by_split": {
      "G1": {
        "baseline_mae": 0.01747861666287765,
        "candidate_mae": 0.018651808805094858,
        "gain_abs": -0.0011731921422172067,
        "gain_rel": -0.06712156716091365
      },
      "G2": {
        "baseline_mae": 0.02170250979432843,
        "candidate_mae": 0.023549220506239636,
        "gain_abs": -0.001846710711911205,
        "gain_rel": -0.08509203448873966
      }
    },
    "candidate": "Mamba_SSMCarry_A",
    "candidate_mae": 0.021100514655667247,
    "candidate_minus_baseline": 0.0015099514270642059,
    "contrast": "Mamba_SSMCarry_A - HierMamba_Flow_A",
    "deterministic_baseline_reused_across_seeds": false,
    "gain_abs": -0.0015099514270642059,
    "gain_rel": -0.07707544747154658,
    "improved_batteries": 21,
    "improved_battery_fraction": 0.3684210526315789,
    "improved_battery_fraction_by_seed": {
      "3407": 0.3684210526315789,
      "42": 0.42105263157894735
    },
    "improved_battery_fraction_by_split": {
      "G1": 0.5172413793103449,
      "G2": 0.21428571428571427
    },
    "improved_group_fraction": 0.3888888888888889,
    "improved_groups": 7,
    "missing": [],
    "paired_batteries": 57,
    "points": 43483,
    "population": "all",
    "scope": "G",
    "status": "COMPLETE",
    "subset": "all",
    "tested_groups": 18,
    "window": "full"
  },
  "phase": "P2",
  "physical_state_identification": false,
  "registered_reference_resources": {
    "HierGRU_Flow_A": {
      "CI_is_gate": false,
      "baseline": "HierGRU_Flow_A",
      "bootstrap": {
        "all_arms_paired": true,
        "baseline": "HierGRU_Flow_A",
        "candidate": "Mamba_SSMCarry_A",
        "candidate_minus_baseline_ci95": [
          5.508247921569515e-05,
          0.004152879971870335
        ],
        "gain_abs_ci95": [
          -0.004152879971870335,
          -5.508247921569515e-05
        ],
        "gain_rel_ci95": [
          -0.20101427902926905,
          -0.002971262389474486
        ],
        "interval_unstable": false,
        "new_blind_test": false,
        "population": "all",
        "resamples": 2000,
        "sampling_unit": "protocol_pair_within_source_G",
        "scope": "G",
        "seed": 20261029,
        "seed_risks_averaged_before_resampling": true,
        "subset": "all",
        "support": [
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "training_selection_uncertainty_included": false,
        "window": "full"
      },
      "candidate": "Mamba_SSMCarry_A",
      "full": {
        "baseline": "HierGRU_Flow_A",
        "baseline_mae": 0.019073671421851773,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.019330985735741227,
            "candidate_mae": 0.020202607263793568,
            "gain_abs": -0.0008716215280523409,
            "gain_rel": -0.04508934722561987
          },
          "42": {
            "baseline_mae": 0.01881635710796232,
            "candidate_mae": 0.021998422047540926,
            "gain_abs": -0.0031820649395786077,
            "gain_rel": -0.16911163629181372
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.019073671421851773,
            "candidate_mae": 0.021100514655667247,
            "gain_abs": -0.0020268432338154743,
            "gain_rel": -0.10626392732619999
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.01724063527189111,
            "candidate_mae": 0.018651808805094858,
            "gain_abs": -0.0014111735332037467,
            "gain_rel": -0.08185159716849322
          },
          "G2": {
            "baseline_mae": 0.020906707571812434,
            "candidate_mae": 0.023549220506239636,
            "gain_abs": -0.002642512934427202,
            "gain_rel": -0.12639546066019416
          }
        },
        "candidate": "Mamba_SSMCarry_A",
        "candidate_mae": 0.021100514655667247,
        "candidate_minus_baseline": 0.0020268432338154743,
        "contrast": "Mamba_SSMCarry_A - HierGRU_Flow_A",
        "deterministic_baseline_reused_across_seeds": false,
        "gain_abs": -0.0020268432338154743,
        "gain_rel": -0.10626392732619999,
        "improved_batteries": 14,
        "improved_battery_fraction": 0.24561403508771928,
        "improved_battery_fraction_by_seed": {
          "3407": 0.38596491228070173,
          "42": 0.2631578947368421
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.3103448275862069,
          "G2": 0.17857142857142858
        },
        "improved_group_fraction": 0.2222222222222222,
        "improved_groups": 4,
        "missing": [],
        "paired_batteries": 57,
        "points": 43483,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "full"
      },
      "gates": {
        "full_absolute_gain_at_least_0_0005": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent": true,
        "positive_each_split_and_seed_overall": false,
        "protocol_group_improvement_at_least_0_60": false
      },
      "near": {
        "baseline": "HierGRU_Flow_A",
        "baseline_mae": 0.011525360554255366,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.011468021146663314,
            "candidate_mae": 0.011860374253947384,
            "gain_abs": -0.0003923531072840703,
            "gain_rel": -0.03421279942426926
          },
          "42": {
            "baseline_mae": 0.011582699961847416,
            "candidate_mae": 0.011927385678473016,
            "gain_abs": -0.00034468571662559996,
            "gain_rel": -0.029758667474852153
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.011525360554255366,
            "candidate_mae": 0.0118938799662102,
            "gain_abs": -0.00036851941195483427,
            "gain_rel": -0.03197465365357012
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.009282296444062896,
            "candidate_mae": 0.009770616664499172,
            "gain_abs": -0.0004883202204362756,
            "gain_rel": -0.052607695022346856
          },
          "G2": {
            "baseline_mae": 0.013768424664447835,
            "candidate_mae": 0.014017143267921226,
            "gain_abs": -0.00024871860347339125,
            "gain_rel": -0.018064419825430028
          }
        },
        "candidate": "Mamba_SSMCarry_A",
        "candidate_mae": 0.0118938799662102,
        "candidate_minus_baseline": 0.00036851941195483427,
        "contrast": "Mamba_SSMCarry_A - HierGRU_Flow_A",
        "deterministic_baseline_reused_across_seeds": false,
        "gain_abs": -0.00036851941195483427,
        "gain_rel": -0.03197465365357012,
        "improved_batteries": 21,
        "improved_battery_fraction": 0.3684210526315789,
        "improved_battery_fraction_by_seed": {
          "3407": 0.42105263157894735,
          "42": 0.43859649122807015
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.4482758620689655,
          "G2": 0.2857142857142857
        },
        "improved_group_fraction": 0.3333333333333333,
        "improved_groups": 6,
        "missing": [],
        "paired_batteries": 57,
        "points": 5202,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "near"
      },
      "pass": false,
      "reference_family_registered_before_training": true,
      "status": "NO_GO"
    },
    "HierMamba_Flow_A": {
      "CI_is_gate": false,
      "baseline": "HierMamba_Flow_A",
      "bootstrap": {
        "all_arms_paired": true,
        "baseline": "HierMamba_Flow_A",
        "candidate": "Mamba_SSMCarry_A",
        "candidate_minus_baseline_ci95": [
          0.0003014015115599665,
          0.002785384153126104
        ],
        "gain_abs_ci95": [
          -0.002785384153126104,
          -0.0003014015115599665
        ],
        "gain_rel_ci95": [
          -0.15582494763351262,
          -0.014528096723984266
        ],
        "interval_unstable": false,
        "new_blind_test": false,
        "population": "all",
        "resamples": 2000,
        "sampling_unit": "protocol_pair_within_source_G",
        "scope": "G",
        "seed": 20261029,
        "seed_risks_averaged_before_resampling": true,
        "subset": "all",
        "support": [
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "training_selection_uncertainty_included": false,
        "window": "full"
      },
      "candidate": "Mamba_SSMCarry_A",
      "full": {
        "baseline": "HierMamba_Flow_A",
        "baseline_mae": 0.01959056322860304,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.018334451718719804,
            "candidate_mae": 0.020202607263793568,
            "gain_abs": -0.0018681555450737637,
            "gain_rel": -0.10189317759452514
          },
          "42": {
            "baseline_mae": 0.020846674738486278,
            "candidate_mae": 0.021998422047540926,
            "gain_abs": -0.001151747309054648,
            "gain_rel": -0.05524849039488966
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.01959056322860304,
            "candidate_mae": 0.021100514655667247,
            "gain_abs": -0.0015099514270642059,
            "gain_rel": -0.07707544747154658
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.01747861666287765,
            "candidate_mae": 0.018651808805094858,
            "gain_abs": -0.0011731921422172067,
            "gain_rel": -0.06712156716091365
          },
          "G2": {
            "baseline_mae": 0.02170250979432843,
            "candidate_mae": 0.023549220506239636,
            "gain_abs": -0.001846710711911205,
            "gain_rel": -0.08509203448873966
          }
        },
        "candidate": "Mamba_SSMCarry_A",
        "candidate_mae": 0.021100514655667247,
        "candidate_minus_baseline": 0.0015099514270642059,
        "contrast": "Mamba_SSMCarry_A - HierMamba_Flow_A",
        "deterministic_baseline_reused_across_seeds": false,
        "gain_abs": -0.0015099514270642059,
        "gain_rel": -0.07707544747154658,
        "improved_batteries": 21,
        "improved_battery_fraction": 0.3684210526315789,
        "improved_battery_fraction_by_seed": {
          "3407": 0.3684210526315789,
          "42": 0.42105263157894735
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.5172413793103449,
          "G2": 0.21428571428571427
        },
        "improved_group_fraction": 0.3888888888888889,
        "improved_groups": 7,
        "missing": [],
        "paired_batteries": 57,
        "points": 43483,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "full"
      },
      "gates": {
        "full_absolute_gain_at_least_0_0005": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent": true,
        "positive_each_split_and_seed_overall": false,
        "protocol_group_improvement_at_least_0_60": false
      },
      "near": {
        "baseline": "HierMamba_Flow_A",
        "baseline_mae": 0.011575042393237938,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.011391299686610463,
            "candidate_mae": 0.011860374253947384,
            "gain_abs": -0.0004690745673369204,
            "gain_rel": -0.04117831856256744
          },
          "42": {
            "baseline_mae": 0.011758785099865412,
            "candidate_mae": 0.011927385678473016,
            "gain_abs": -0.0001686005786076042,
            "gain_rel": -0.014338265150328664
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.011575042393237938,
            "candidate_mae": 0.0118938799662102,
            "gain_abs": -0.0003188375729722623,
            "gain_rel": -0.02754526179174299
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.009177646872553919,
            "candidate_mae": 0.009770616664499172,
            "gain_abs": -0.0005929697919452529,
            "gain_rel": -0.06461022091823453
          },
          "G2": {
            "baseline_mae": 0.013972437913921956,
            "candidate_mae": 0.014017143267921226,
            "gain_abs": -4.470535399926992e-05,
            "gain_rel": -0.0031995385683357435
          }
        },
        "candidate": "Mamba_SSMCarry_A",
        "candidate_mae": 0.0118938799662102,
        "candidate_minus_baseline": 0.0003188375729722623,
        "contrast": "Mamba_SSMCarry_A - HierMamba_Flow_A",
        "deterministic_baseline_reused_across_seeds": false,
        "gain_abs": -0.0003188375729722623,
        "gain_rel": -0.02754526179174299,
        "improved_batteries": 25,
        "improved_battery_fraction": 0.43859649122807015,
        "improved_battery_fraction_by_seed": {
          "3407": 0.40350877192982454,
          "42": 0.42105263157894735
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.4827586206896552,
          "G2": 0.39285714285714285
        },
        "improved_group_fraction": 0.4444444444444444,
        "improved_groups": 8,
        "missing": [],
        "paired_batteries": 57,
        "points": 5202,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "near"
      },
      "pass": false,
      "reference_family_registered_before_training": true,
      "status": "NO_GO"
    },
    "Mamba_SSMBypass_A": {
      "CI_is_gate": false,
      "baseline": "Mamba_SSMBypass_A",
      "bootstrap": {
        "all_arms_paired": true,
        "baseline": "Mamba_SSMBypass_A",
        "candidate": "Mamba_SSMCarry_A",
        "candidate_minus_baseline_ci95": [
          -0.001611937220313524,
          0.001255976366029018
        ],
        "gain_abs_ci95": [
          -0.001255976366029018,
          0.001611937220313524
        ],
        "gain_rel_ci95": [
          -0.07461620504226796,
          0.06894544112098033
        ],
        "interval_unstable": false,
        "new_blind_test": false,
        "population": "all",
        "resamples": 2000,
        "sampling_unit": "protocol_pair_within_source_G",
        "scope": "G",
        "seed": 20261029,
        "seed_risks_averaged_before_resampling": true,
        "subset": "all",
        "support": [
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "training_selection_uncertainty_included": false,
        "window": "full"
      },
      "candidate": "Mamba_SSMCarry_A",
      "full": {
        "baseline": "Mamba_SSMBypass_A",
        "baseline_mae": 0.02122102554267194,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.020422045225889796,
            "candidate_mae": 0.020202607263793568,
            "gain_abs": 0.00021943796209622848,
            "gain_rel": 0.010745151118265017
          },
          "42": {
            "baseline_mae": 0.02202000585945408,
            "candidate_mae": 0.021998422047540926,
            "gain_abs": 2.1583811913153395e-05,
            "gain_rel": 0.0009801910158841575
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.02122102554267194,
            "candidate_mae": 0.021100514655667247,
            "gain_abs": 0.00012051088700469267,
            "gain_rel": 0.005678843690299764
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.019709592421274964,
            "candidate_mae": 0.018651808805094858,
            "gain_abs": 0.0010577836161801066,
            "gain_rel": 0.05366846729099846
          },
          "G2": {
            "baseline_mae": 0.022732458664068908,
            "candidate_mae": 0.023549220506239636,
            "gain_abs": -0.0008167618421707282,
            "gain_rel": -0.035929322658868744
          }
        },
        "candidate": "Mamba_SSMCarry_A",
        "candidate_mae": 0.021100514655667247,
        "candidate_minus_baseline": -0.00012051088700469267,
        "contrast": "Mamba_SSMCarry_A - Mamba_SSMBypass_A",
        "deterministic_baseline_reused_across_seeds": false,
        "gain_abs": 0.00012051088700469267,
        "gain_rel": 0.005678843690299764,
        "improved_batteries": 26,
        "improved_battery_fraction": 0.45614035087719296,
        "improved_battery_fraction_by_seed": {
          "3407": 0.5087719298245614,
          "42": 0.5087719298245614
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.5172413793103449,
          "G2": 0.39285714285714285
        },
        "improved_group_fraction": 0.5,
        "improved_groups": 9,
        "missing": [],
        "paired_batteries": 57,
        "points": 43483,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "full"
      },
      "gates": {
        "full_absolute_gain_at_least_0_0005": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent": true,
        "positive_each_split_and_seed_overall": false,
        "protocol_group_improvement_at_least_0_60": false
      },
      "near": {
        "baseline": "Mamba_SSMBypass_A",
        "baseline_mae": 0.0120434597490163,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.011890231579913809,
            "candidate_mae": 0.011860374253947384,
            "gain_abs": 2.985732596642518e-05,
            "gain_rel": 0.00251108027339545
          },
          "42": {
            "baseline_mae": 0.01219668791811879,
            "candidate_mae": 0.011927385678473016,
            "gain_abs": 0.0002693022396457745,
            "gain_rel": 0.02207994838055277
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.0120434597490163,
            "candidate_mae": 0.0118938799662102,
            "gain_abs": 0.00014957978280609983,
            "gain_rel": 0.01242000105645036
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.009797105249574457,
            "candidate_mae": 0.009770616664499172,
            "gain_abs": 2.6488585075284954e-05,
            "gain_rel": 0.0027037154751844176
          },
          "G2": {
            "baseline_mae": 0.014289814248458143,
            "candidate_mae": 0.014017143267921226,
            "gain_abs": 0.00027267098053691645,
            "gain_rel": 0.019081492299057517
          }
        },
        "candidate": "Mamba_SSMCarry_A",
        "candidate_mae": 0.0118938799662102,
        "candidate_minus_baseline": -0.00014957978280609983,
        "contrast": "Mamba_SSMCarry_A - Mamba_SSMBypass_A",
        "deterministic_baseline_reused_across_seeds": false,
        "gain_abs": 0.00014957978280609983,
        "gain_rel": 0.01242000105645036,
        "improved_batteries": 32,
        "improved_battery_fraction": 0.5614035087719298,
        "improved_battery_fraction_by_seed": {
          "3407": 0.5789473684210527,
          "42": 0.5614035087719298
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.5172413793103449,
          "G2": 0.6071428571428571
        },
        "improved_group_fraction": 0.6666666666666666,
        "improved_groups": 12,
        "missing": [],
        "paired_batteries": 57,
        "points": 5202,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "near"
      },
      "pass": false,
      "reference_family_registered_before_training": true,
      "status": "NO_GO"
    },
    "Ridge_RAW_A": {
      "CI_is_gate": false,
      "baseline": "Ridge_RAW_A",
      "bootstrap": {
        "all_arms_paired": true,
        "baseline": "Ridge_RAW_A",
        "candidate": "Mamba_SSMCarry_A",
        "candidate_minus_baseline_ci95": [
          -0.0038440914235901434,
          0.0032250239319738267
        ],
        "gain_abs_ci95": [
          -0.0032250239319738267,
          0.0038440914235901434
        ],
        "gain_rel_ci95": [
          -0.15299511058765547,
          0.17812479688801364
        ],
        "interval_unstable": false,
        "new_blind_test": false,
        "population": "all",
        "resamples": 2000,
        "sampling_unit": "protocol_pair_within_source_G",
        "scope": "G",
        "seed": 20261029,
        "seed_risks_averaged_before_resampling": true,
        "subset": "all",
        "support": [
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "training_selection_uncertainty_included": false,
        "window": "full"
      },
      "candidate": "Mamba_SSMCarry_A",
      "full": {
        "baseline": "Ridge_RAW_A",
        "baseline_mae": 0.021356059099578058,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.021356059099578058,
            "candidate_mae": 0.020202607263793568,
            "gain_abs": 0.00115345183578449,
            "gain_rel": 0.054010519001011725
          },
          "42": {
            "baseline_mae": 0.021356059099578058,
            "candidate_mae": 0.021998422047540926,
            "gain_abs": -0.0006423629479628684,
            "gain_rel": -0.030078721217603292
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.021356059099578058,
            "candidate_mae": 0.021100514655667247,
            "gain_abs": 0.0002555444439108108,
            "gain_rel": 0.011965898891704215
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.018062177347778326,
            "candidate_mae": 0.018651808805094858,
            "gain_abs": -0.000589631457316532,
            "gain_rel": -0.0326445392470392
          },
          "G2": {
            "baseline_mae": 0.02464994085137779,
            "candidate_mae": 0.023549220506239636,
            "gain_abs": 0.0011007203451381536,
            "gain_rel": 0.04465407652597388
          }
        },
        "candidate": "Mamba_SSMCarry_A",
        "candidate_mae": 0.021100514655667247,
        "candidate_minus_baseline": -0.0002555444439108108,
        "contrast": "Mamba_SSMCarry_A - Ridge_RAW_A",
        "deterministic_baseline_reused_across_seeds": true,
        "gain_abs": 0.0002555444439108108,
        "gain_rel": 0.011965898891704215,
        "improved_batteries": 29,
        "improved_battery_fraction": 0.5087719298245614,
        "improved_battery_fraction_by_seed": {
          "3407": 0.49122807017543857,
          "42": 0.5263157894736842
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.4827586206896552,
          "G2": 0.5357142857142857
        },
        "improved_group_fraction": 0.4444444444444444,
        "improved_groups": 8,
        "missing": [],
        "paired_batteries": 57,
        "points": 43483,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "full"
      },
      "gates": {
        "full_absolute_gain_at_least_0_0005": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent": true,
        "positive_each_split_and_seed_overall": false,
        "protocol_group_improvement_at_least_0_60": false
      },
      "near": {
        "baseline": "Ridge_RAW_A",
        "baseline_mae": 0.012174835705870746,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.012174835705870746,
            "candidate_mae": 0.011860374253947384,
            "gain_abs": 0.00031446145192336183,
            "gain_rel": 0.025828804553947902
          },
          "42": {
            "baseline_mae": 0.012174835705870746,
            "candidate_mae": 0.011927385678473016,
            "gain_abs": 0.00024745002739772967,
            "gain_rel": 0.02032471183807503
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.012174835705870746,
            "candidate_mae": 0.0118938799662102,
            "gain_abs": 0.00028095573966054575,
            "gain_rel": 0.023076758196011463
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.009453893854302101,
            "candidate_mae": 0.009770616664499172,
            "gain_abs": -0.0003167228101970711,
            "gain_rel": -0.03350183692330571
          },
          "G2": {
            "baseline_mae": 0.01489577755743939,
            "candidate_mae": 0.014017143267921226,
            "gain_abs": 0.0008786342895181643,
            "gain_rel": 0.05898545988150504
          }
        },
        "candidate": "Mamba_SSMCarry_A",
        "candidate_mae": 0.0118938799662102,
        "candidate_minus_baseline": -0.00028095573966054575,
        "contrast": "Mamba_SSMCarry_A - Ridge_RAW_A",
        "deterministic_baseline_reused_across_seeds": true,
        "gain_abs": 0.00028095573966054575,
        "gain_rel": 0.023076758196011463,
        "improved_batteries": 30,
        "improved_battery_fraction": 0.5263157894736842,
        "improved_battery_fraction_by_seed": {
          "3407": 0.5614035087719298,
          "42": 0.5087719298245614
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.41379310344827586,
          "G2": 0.6428571428571429
        },
        "improved_group_fraction": 0.5,
        "improved_groups": 9,
        "missing": [],
        "paired_batteries": 57,
        "points": 5202,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "near"
      },
      "pass": false,
      "reference_family_registered_before_training": true,
      "status": "NO_GO"
    },
    "Ridge_S_A": {
      "CI_is_gate": false,
      "baseline": "Ridge_S_A",
      "bootstrap": {
        "all_arms_paired": true,
        "baseline": "Ridge_S_A",
        "candidate": "Mamba_SSMCarry_A",
        "candidate_minus_baseline_ci95": [
          -0.02048775049549252,
          -0.007381605883545849
        ],
        "gain_abs_ci95": [
          0.007381605883545849,
          0.02048775049549252
        ],
        "gain_rel_ci95": [
          0.24319496111072333,
          0.5341056628674237
        ],
        "interval_unstable": false,
        "new_blind_test": false,
        "population": "all",
        "resamples": 2000,
        "sampling_unit": "protocol_pair_within_source_G",
        "scope": "G",
        "seed": 20261029,
        "seed_risks_averaged_before_resampling": true,
        "subset": "all",
        "support": [
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "training_selection_uncertainty_included": false,
        "window": "full"
      },
      "candidate": "Mamba_SSMCarry_A",
      "full": {
        "baseline": "Ridge_S_A",
        "baseline_mae": 0.03481081253050594,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.03481081253050594,
            "candidate_mae": 0.020202607263793568,
            "gain_abs": 0.014608205266712374,
            "gain_rel": 0.41964562745872963
          },
          "42": {
            "baseline_mae": 0.03481081253050594,
            "candidate_mae": 0.021998422047540926,
            "gain_abs": 0.012812390482965015,
            "gain_rel": 0.368057782958587
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.03481081253050594,
            "candidate_mae": 0.021100514655667247,
            "gain_abs": 0.013710297874838694,
            "gain_rel": 0.3938517052086583
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.03134969253901913,
            "candidate_mae": 0.018651808805094858,
            "gain_abs": 0.012697883733924276,
            "gain_rel": 0.40504013613913314
          },
          "G2": {
            "baseline_mae": 0.03827193252199274,
            "candidate_mae": 0.023549220506239636,
            "gain_abs": 0.014722712015753106,
            "gain_rel": 0.3846869244789974
          }
        },
        "candidate": "Mamba_SSMCarry_A",
        "candidate_mae": 0.021100514655667247,
        "candidate_minus_baseline": -0.013710297874838694,
        "contrast": "Mamba_SSMCarry_A - Ridge_S_A",
        "deterministic_baseline_reused_across_seeds": true,
        "gain_abs": 0.013710297874838694,
        "gain_rel": 0.3938517052086583,
        "improved_batteries": 43,
        "improved_battery_fraction": 0.7543859649122807,
        "improved_battery_fraction_by_seed": {
          "3407": 0.7368421052631579,
          "42": 0.7894736842105263
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.7931034482758621,
          "G2": 0.7142857142857143
        },
        "improved_group_fraction": 0.7777777777777778,
        "improved_groups": 14,
        "missing": [],
        "paired_batteries": 57,
        "points": 43483,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "full"
      },
      "gates": {
        "full_absolute_gain_at_least_0_0005": true,
        "full_relative_gain_at_least_2_percent": true,
        "near_worsening_at_most_5_percent": true,
        "positive_each_split_and_seed_overall": true,
        "protocol_group_improvement_at_least_0_60": true
      },
      "near": {
        "baseline": "Ridge_S_A",
        "baseline_mae": 0.01379226208825953,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.01379226208825953,
            "candidate_mae": 0.011860374253947384,
            "gain_abs": 0.0019318878343121456,
            "gain_rel": 0.14007041208683513
          },
          "42": {
            "baseline_mae": 0.01379226208825953,
            "candidate_mae": 0.011927385678473016,
            "gain_abs": 0.0018648764097865134,
            "gain_rel": 0.13521178743941964
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.01379226208825953,
            "candidate_mae": 0.0118938799662102,
            "gain_abs": 0.0018983821220493295,
            "gain_rel": 0.13764109976312738
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.010487173669007512,
            "candidate_mae": 0.009770616664499172,
            "gain_abs": 0.0007165570045083395,
            "gain_rel": 0.06832698943719821
          },
          "G2": {
            "baseline_mae": 0.017097350507511547,
            "candidate_mae": 0.014017143267921226,
            "gain_abs": 0.0030802072395903213,
            "gain_rel": 0.18015699205774974
          }
        },
        "candidate": "Mamba_SSMCarry_A",
        "candidate_mae": 0.0118938799662102,
        "candidate_minus_baseline": -0.0018983821220493295,
        "contrast": "Mamba_SSMCarry_A - Ridge_S_A",
        "deterministic_baseline_reused_across_seeds": true,
        "gain_abs": 0.0018983821220493295,
        "gain_rel": 0.13764109976312738,
        "improved_batteries": 30,
        "improved_battery_fraction": 0.5263157894736842,
        "improved_battery_fraction_by_seed": {
          "3407": 0.5263157894736842,
          "42": 0.543859649122807
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.5172413793103449,
          "G2": 0.5357142857142857
        },
        "improved_group_fraction": 0.6666666666666666,
        "improved_groups": 12,
        "missing": [],
        "paired_batteries": 57,
        "points": 5202,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "near"
      },
      "pass": true,
      "reference_family_registered_before_training": true,
      "status": "PASS"
    }
  },
  "scope": {
    "P3_gate_source_validation_only": true,
    "frozen_weights_reused_only_same_split_and_seed": true,
    "historically_exposed_development": true,
    "same_V1_1_and_population": true
  },
  "source": "ISU_ILCC",
  "status": "COMPLETE",
  "strongest_matching_reference": "HierGRU_Flow_A",
  "strongest_reference_resource": {
    "CI_is_gate": false,
    "baseline": "HierGRU_Flow_A",
    "bootstrap": {
      "all_arms_paired": true,
      "baseline": "HierGRU_Flow_A",
      "candidate": "Mamba_SSMCarry_A",
      "candidate_minus_baseline_ci95": [
        5.508247921569515e-05,
        0.004152879971870335
      ],
      "gain_abs_ci95": [
        -0.004152879971870335,
        -5.508247921569515e-05
      ],
      "gain_rel_ci95": [
        -0.20101427902926905,
        -0.002971262389474486
      ],
      "interval_unstable": false,
      "new_blind_test": false,
      "population": "all",
      "resamples": 2000,
      "sampling_unit": "protocol_pair_within_source_G",
      "scope": "G",
      "seed": 20261029,
      "seed_risks_averaged_before_resampling": true,
      "subset": "all",
      "support": [
        {
          "groups": 9,
          "interval_unstable": false,
          "source_dataset": "ISU_ILCC",
          "split": "G1"
        },
        {
          "groups": 9,
          "interval_unstable": false,
          "source_dataset": "ISU_ILCC",
          "split": "G2"
        }
      ],
      "training_selection_uncertainty_included": false,
      "window": "full"
    },
    "candidate": "Mamba_SSMCarry_A",
    "full": {
      "baseline": "HierGRU_Flow_A",
      "baseline_mae": 0.019073671421851773,
      "by_seed": {
        "3407": {
          "baseline_mae": 0.019330985735741227,
          "candidate_mae": 0.020202607263793568,
          "gain_abs": -0.0008716215280523409,
          "gain_rel": -0.04508934722561987
        },
        "42": {
          "baseline_mae": 0.01881635710796232,
          "candidate_mae": 0.021998422047540926,
          "gain_abs": -0.0031820649395786077,
          "gain_rel": -0.16911163629181372
        }
      },
      "by_source": {
        "ISU_ILCC": {
          "baseline_mae": 0.019073671421851773,
          "candidate_mae": 0.021100514655667247,
          "gain_abs": -0.0020268432338154743,
          "gain_rel": -0.10626392732619999
        }
      },
      "by_split": {
        "G1": {
          "baseline_mae": 0.01724063527189111,
          "candidate_mae": 0.018651808805094858,
          "gain_abs": -0.0014111735332037467,
          "gain_rel": -0.08185159716849322
        },
        "G2": {
          "baseline_mae": 0.020906707571812434,
          "candidate_mae": 0.023549220506239636,
          "gain_abs": -0.002642512934427202,
          "gain_rel": -0.12639546066019416
        }
      },
      "candidate": "Mamba_SSMCarry_A",
      "candidate_mae": 0.021100514655667247,
      "candidate_minus_baseline": 0.0020268432338154743,
      "contrast": "Mamba_SSMCarry_A - HierGRU_Flow_A",
      "deterministic_baseline_reused_across_seeds": false,
      "gain_abs": -0.0020268432338154743,
      "gain_rel": -0.10626392732619999,
      "improved_batteries": 14,
      "improved_battery_fraction": 0.24561403508771928,
      "improved_battery_fraction_by_seed": {
        "3407": 0.38596491228070173,
        "42": 0.2631578947368421
      },
      "improved_battery_fraction_by_split": {
        "G1": 0.3103448275862069,
        "G2": 0.17857142857142858
      },
      "improved_group_fraction": 0.2222222222222222,
      "improved_groups": 4,
      "missing": [],
      "paired_batteries": 57,
      "points": 43483,
      "population": "all",
      "scope": "G",
      "status": "COMPLETE",
      "subset": "all",
      "tested_groups": 18,
      "window": "full"
    },
    "gates": {
      "full_absolute_gain_at_least_0_0005": false,
      "full_relative_gain_at_least_2_percent": false,
      "near_worsening_at_most_5_percent": true,
      "positive_each_split_and_seed_overall": false,
      "protocol_group_improvement_at_least_0_60": false
    },
    "near": {
      "baseline": "HierGRU_Flow_A",
      "baseline_mae": 0.011525360554255366,
      "by_seed": {
        "3407": {
          "baseline_mae": 0.011468021146663314,
          "candidate_mae": 0.011860374253947384,
          "gain_abs": -0.0003923531072840703,
          "gain_rel": -0.03421279942426926
        },
        "42": {
          "baseline_mae": 0.011582699961847416,
          "candidate_mae": 0.011927385678473016,
          "gain_abs": -0.00034468571662559996,
          "gain_rel": -0.029758667474852153
        }
      },
      "by_source": {
        "ISU_ILCC": {
          "baseline_mae": 0.011525360554255366,
          "candidate_mae": 0.0118938799662102,
          "gain_abs": -0.00036851941195483427,
          "gain_rel": -0.03197465365357012
        }
      },
      "by_split": {
        "G1": {
          "baseline_mae": 0.009282296444062896,
          "candidate_mae": 0.009770616664499172,
          "gain_abs": -0.0004883202204362756,
          "gain_rel": -0.052607695022346856
        },
        "G2": {
          "baseline_mae": 0.013768424664447835,
          "candidate_mae": 0.014017143267921226,
          "gain_abs": -0.00024871860347339125,
          "gain_rel": -0.018064419825430028
        }
      },
      "candidate": "Mamba_SSMCarry_A",
      "candidate_mae": 0.0118938799662102,
      "candidate_minus_baseline": 0.00036851941195483427,
      "contrast": "Mamba_SSMCarry_A - HierGRU_Flow_A",
      "deterministic_baseline_reused_across_seeds": false,
      "gain_abs": -0.00036851941195483427,
      "gain_rel": -0.03197465365357012,
      "improved_batteries": 21,
      "improved_battery_fraction": 0.3684210526315789,
      "improved_battery_fraction_by_seed": {
        "3407": 0.42105263157894735,
        "42": 0.43859649122807015
      },
      "improved_battery_fraction_by_split": {
        "G1": 0.4482758620689655,
        "G2": 0.2857142857142857
      },
      "improved_group_fraction": 0.3333333333333333,
      "improved_groups": 6,
      "missing": [],
      "paired_batteries": 57,
      "points": 5202,
      "population": "all",
      "scope": "G",
      "status": "COMPLETE",
      "subset": "all",
      "tested_groups": 18,
      "window": "near"
    },
    "pass": false,
    "reference_family_registered_before_training": true,
    "status": "NO_GO"
  },
  "strongest_reference_rule": "minimum full risk among preregistered matching comparator family; benchmark only, never model routing"
}
```

## 工程验收、限制与机制解释


真实S100与串行递推/逐token读出/梯度、full-state与128维收缩等价、S(0)、固定context组合、乱序重复query、single-anchor、mask/NaN、CPU/CUDA与BF16路径均按固定合成验收；源训练固定样本内部context验证通过原容差。源码、测试、参数/梯度路径和资源测量身份见MODEL_ACCEPTANCE_AND_PROFILE与SOURCE_TRAIN_INTERFACE_CHECK。原旧模型40项查询检查39通过、1项严格容差FAIL继续保留，不改阈值或声称所有旧检查通过。

本实现仍为纯PyTorch密集SSD O(L²)，不引用官方融合线性scan效率来为其背书。解析forward FLOPs不包含所有非线性/反向，合成两次计时不能推断精度方案速度优劣。正式耗时、训练/总峰VRAM、晚best与选中身份如下：

| phase | G | 模型 | seed | 状态 | 有效更新 | 物理计费 | best | late-best | 参数 | 有梯度张量参数 | 非零梯度张量参数 | 训练秒 | 训练峰VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | G1 | HierGRU_Direct_B | 42 | COMPLETE | 800 | 800 | 800 | 通过 | 124992 | 124992 | 124992 | 111.719 | 525257216 |
| P1 | G1 | HierGRU_Direct_B | 3407 | COMPLETE | 800 | 800 | 725 | 未通过 | 124992 | 124992 | 124992 | 74.984 | 525257216 |
| P1 | G1 | HierGRU_Flow_B | 42 | COMPLETE | 550 | 550 | 400 | 未通过 | 124992 | 124992 | 124992 | 40.953 | 525257216 |
| P1 | G1 | HierGRU_Flow_B | 3407 | COMPLETE | 550 | 550 | 400 | 未通过 | 124992 | 124992 | 124992 | 69.891 | 525257216 |
| P1 | G2 | HierGRU_Direct_B | 42 | COMPLETE | 800 | 800 | 775 | 通过 | 124992 | 124992 | 124992 | 130.203 | 525257216 |
| P1 | G2 | HierGRU_Direct_B | 3407 | COMPLETE | 800 | 800 | 800 | 通过 | 124992 | 124992 | 124992 | 116.312 | 525257216 |
| P1 | G2 | HierGRU_Flow_B | 42 | COMPLETE | 800 | 800 | 750 | 通过 | 124992 | 124992 | 124992 | 114.844 | 525257216 |
| P1 | G2 | HierGRU_Flow_B | 3407 | COMPLETE | 600 | 600 | 450 | 未通过 | 124992 | 124992 | 124992 | 90.391 | 525257216 |
| P2 | G1 | Mamba_SSMCarry_A | 42 | COMPLETE | 375 | 375 | 225 | 未通过 | 153616 | 153616 | 153616 | 78.438 | 878506496 |
| P2 | G1 | Mamba_SSMCarry_A | 3407 | COMPLETE | 475 | 475 | 325 | 未通过 | 153616 | 153616 | 153616 | 91.203 | 878506496 |
| P2 | G1 | Mamba_SSMBypass_A | 42 | COMPLETE | 400 | 400 | 250 | 未通过 | 153616 | 153616 | 153616 | 76.219 | 878506496 |
| P2 | G1 | Mamba_SSMBypass_A | 3407 | COMPLETE | 475 | 475 | 325 | 未通过 | 153616 | 153616 | 153616 | 92.14 | 878506496 |
| P2 | G2 | Mamba_SSMCarry_A | 42 | COMPLETE | 525 | 525 | 375 | 未通过 | 153616 | 153616 | 153616 | 109.828 | 878506496 |
| P2 | G2 | Mamba_SSMCarry_A | 3407 | COMPLETE | 350 | 350 | 200 | 未通过 | 153616 | 153616 | 153616 | 68.656 | 878506496 |
| P2 | G2 | Mamba_SSMBypass_A | 42 | COMPLETE | 325 | 325 | 175 | 未通过 | 153616 | 153616 | 153616 | 62.219 | 878506496 |
| P2 | G2 | Mamba_SSMBypass_A | 3407 | COMPLETE | 350 | 350 | 200 | 未通过 | 153616 | 153616 | 153616 | 65.016 | 878506496 |

优势：区分pooled与实际SSD state、真同初值同容量Bypass、GRU-B缺失对照补齐、源验证外部准入、支持审计与完整负结果。风险：固定C读出可观测性窄、状态/时间/pooled上下文联合优化仍有多种解释、缺失模式可编码来源、协议组/两seed与开发暴露限制外推，尚缺同合同现代强基线和未暴露验证。

可以写：本轮条件下缓存终态投影的实际配对增量及范围、通用/特定head信号、源验证门槛与外部正负结果、精确代数可观测性。不能写：首次电池Mamba/状态延续、已反解物理退化、latent稳定等于SOH稳定、不同合同数字混排、已达到CCF标准。Mamba2官方已有state cache，PhyMamba已有老化特征调Delta；更多近邻见METHOD_AND_PRIOR_ART。

## 最终研究决定与停止


本轮不支持把真实SSM终态接入未来头作为稳定收益来源，停止该候选晋级；保留通用Flow及所有正负对照，不推断全部Mamba无效。

执行身份/数值重放的置信度由验收与独立核验确定；有符号模型增量不是物理因果。若资源或外部未通过，如实停止；若全部通过，也只成为下一步候选，仍须更强同信息现代基线与未暴露验证。本轮不自动增加种子、骨干、非线性动力学、mask修复、校准或outer。

拓展思考：可更新位置应由可观测性、选择性写入/读取或预测函数失效证据指向，而不是以更复杂模块命名替代问题。

你可能想知道：本轮的完整状态/收缩计算等价不增加训练臂；它说明哪些内部自由度未来无法看见，并不证明未观测方向在其他任务无用。
