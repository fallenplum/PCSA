# PCSA Population Prior Specificity R3

鐘舵€侊細**P1 瀹屾垚锛孏ate A/B 鍧囧け璐?*銆傚叡 30 涓?cells锛屽け璐?0锛沷uter-test 淇濇寔灏佸瓨銆傝瘎浼拌寖鍥翠负 CALCE/MICH development validation锛孠=100銆?
鏁堝簲瀹氫箟涓?`control MAPE - ADM MAPE`锛屾鍊艰〃绀?aligned dynamic mean prior锛圓DM锛変紭浜庢帶鍒躲€?
| 瀵规瘮 | Mean effect (pp) | SD (pp) | CALCE mean | MICH mean | Positive cells |
|---|---:|---:|---:|---:|---:|
| ZERO 鈭?ADM | -0.03916094 | 0.03689577 | -0.03340317 | -0.04491871 | 1/6 |
| GLOBAL 鈭?ADM | -0.04777695 | 0.09586468 | -0.05534622 | -0.04020768 | 2/6 |
| PERM 鈭?ADM | -0.05063838 | 0.07665379 | -0.07306158 | -0.02821517 | 1/6 |
| FROZEN 鈭?ADM | -0.02921266 | 0.04020742 | -0.03421978 | -0.02420553 | 1/6 |

Gate A 瑕佹眰 ZERO鈭扐DM 鐨勫潎鍊煎ぇ浜?`+0.03 pp`銆佽嚦灏?`5/6` 涓鍚?cells锛屽苟婊¤冻 fold 鍐?seed 鏉′欢锛涘疄闄呯粨鏋滀笉婊¤冻銆侴ate B 瑕佹眰 ADM 鐩稿浜?GLOBAL 鎴?PERM 鑷冲皯鏈変竴涓瘮杈冭揪鍒板潎鍊?`+0.03 pp`銆佽嚦灏?`4/6` 涓鍚?cells 鍜?fold 涓€鑷存€э紱瀹為檯涓や釜姣旇緝鍧囦笉婊¤冻銆?
缁撹锛氬綋鍓嶆暟鎹笉鏀寔灏?population prior 瀹ｇО涓哄凡纭鏈哄埗锛孭2 Prior 脳 Anchor factorial 鍙婁箣鍚庨樁娈垫寜 prompt 鍋滄銆傜粨鏋滃彧鑳芥爣璁颁负 `HYPOTHESIS_ONLY`锛屼笉鑳界敓鎴?architecture lock锛屼篃涓嶄骇鐢?outer-test 缁撹銆?
璇︾粏缁撹瑙?`report/PCSA_POPULATION_PRIOR_FINAL_R3.md`锛涘師濮嬪垎鏋愯 `results/pcsa_population_prior_specificity_r3/P1_ANALYSIS.json` 鍜?`per_cell_k100.csv`銆
