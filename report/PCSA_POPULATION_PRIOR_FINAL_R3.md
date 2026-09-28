# PCSA Population Prior R3锛氭渶缁堝璁℃姤鍛?
## 鐘舵€?
- **P1 specificity controls锛氬畬鎴愶紝30/30 cells锛屽け璐?0**
- outer test锛歚sealed`
- evaluation scope锛欳ALCE/MICH development validation锛孠=100
- reference锛歚NoExplicitODS-Ref`
- **Gate A锛氭湭閫氳繃**
- **Gate B锛氭湭閫氳繃**
- P2 鍙婂悗缁墿灞曪細鎸夊崗璁仠姝紝鏈墽琛?
鏈姤鍛婁笉鎶?R3 缁撴灉鍐欐垚宸茬‘璁ょ殑 Population Degradation Prior 鏈哄埗銆?
## P1 缁撴灉

鏁堝簲瀹氫箟涓?`control MAPE - ADM MAPE`锛屾鍊艰〃绀?ADM 浼樹簬瀵瑰簲鎺у埗銆?
| 瀵规瘮 | mean effect (pp) | SD (pp) | CALCE mean | MICH mean | 姝ｅ悜 cells |
|---|---:|---:|---:|---:|---:|
| ZERO 鈭?ADM | -0.03916094 | 0.03689577 | -0.03340317 | -0.04491871 | 1/6 |
| GLOBAL 鈭?ADM | -0.04777695 | 0.09586468 | -0.05534622 | -0.04020768 | 2/6 |
| PERM 鈭?ADM | -0.05063838 | 0.07665379 | -0.07306158 | -0.02821517 | 1/6 |
| FROZEN 鈭?ADM | -0.02921266 | 0.04020742 | -0.03421978 | -0.02420553 | 1/6 |

## Gate 鍒ゅ畾

### Gate A锛欰DM 浼樹簬 ZERO

鍗忚瑕佹眰 mean effect `> +0.03 pp`銆乷verall 鑷冲皯 `5/6` 涓鍚?cells锛屽苟涓斾袱涓?fold 婊¤冻 seed 鏉′欢銆傚疄闄?mean effect 涓?`-0.03916094 pp`锛屾鍚?cells 涓?`1/6`锛屼袱涓?fold 鐨勫潎鍊煎潎涓鸿礋锛屽洜姝?Gate A 鏈€氳繃銆?
### Gate B锛氱粨鏋?specificity

鍗忚瑕佹眰 ADM 鐩稿浜?GLOBAL 鎴?PERM 鑷冲皯鏈変竴涓瘮杈冩弧瓒虫鍚戝潎鍊笺€乣>=4/6` 姝ｅ悜 cells 鍜?fold 涓€鑷存€с€傚疄闄?GLOBAL 鍜?PERM 鐨勫潎鍊煎潎涓鸿礋锛屾鍚?cells 鍒嗗埆涓?`2/6` 鍜?`1/6`锛屽洜姝?Gate B 鏈€氳繃銆?
## 缁撹杈圭晫

鍦ㄥ綋鍓?P1 development validation 鑼冨洿鍐咃紝aligned dynamic mean prior 娌℃湁鏄剧ず鍑虹浉瀵逛簬 ZERO銆丟LOBAL 鎴?time-permuted controls 鐨勭ǔ瀹氬鐩娿€傜粨鏋滀笉鏀寔鎶?population prior 瀹ｇО涓哄凡纭鏈哄埗锛屼篃涓嶆敮鎸佺户缁墽琛?P2 Prior 脳 Anchor factorial銆丳3 profile semantics銆丳4/P5 fold expansion 鎴?architecture lock銆?
outer-test labels 浠嶄繚鎸佸皝瀛橈紱鏈粨鏋滀笉浜х敓 Li outer銆丯a-ion 鎴?Zn-ion 鐨勬祴璇曠粨璁恒€?
## 鍙拷婧枃浠?
- `configs/PCSA_POPULATION_PRIOR_HYPOTHESIS_LOCK_R3.json`
- `configs/pcsa_population_prior_specificity_r3.json`
- `results/pcsa_population_prior_specificity_r3/RUN_STATUS.json`
- `results/pcsa_population_prior_specificity_r3/P1_ANALYSIS.json`
- `results/pcsa_population_prior_specificity_r3/per_cell_k100.csv`

