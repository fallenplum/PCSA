# Calendar资源目录与静态名册：有限元数据核验

2026-10-21。一次OSF根目录GET返回7,785字节，4项、`next=null`；未追分页或下载数据成员。另从此前已锁定Git blob的ID CSV中只解码8个获准静态列；Lot/Comment内容仅按CSV语法跳过，不解码、显示或保存。未读取容量、未来标签或OSF观测，未执行作者代码、拟合、分配训练/留出角色或Git写入。以下是目录与名册，不是预测产品PASS。

## 当前OSF顶层

| 名称 | 角色 | 声明字节 | 已保存的related目录/版本位置 |
|---|---|---:|---|
| `joule_declass_sum.zip` | file | 2,269,469 | `https://api.osf.io/v2/files/6731b82a7520841f290de202/versions/` |
| `joule_declass_raw.zip` | file | 848,485,236 | `https://api.osf.io/v2/files/6731b93ccfc95f940e8ea847/versions/` |
| `joule_declass_sum` | folder | 未声明 | `https://api.osf.io/v2/nodes/ju325/files/osfstorage/6765df403234b86ea143397a/` |
| `joule_declass_raw` | folder | 未声明 | `https://api.osf.io/v2/nodes/ju325/files/osfstorage/6765e12ec9da41c63cc554c6/` |

这些位置仅登记，没有继续请求；ZIP声明大小不等于已下载、CRC通过或观测覆盖完整。不得将文件夹与同名ZIP当成两套独立电池。

## 静态名册实际不是232行

固定提交`0bc2d6393da223e6d850896b6501153630d393ca`的`Joule_cell_id.csv`为22,326字节，Git blob `c3cbed5afc1c719fe2c2a68c54cedffaba75b1b1`。本次复核身份后，按8个获准列保存**259行、259个唯一Cell_id，重复ID 0**；全部原行保留，没有筛选队列。

`Cell_type`有10个原字符串类别。其中两个以`_v2`结尾的类型共27行（12＋15），其余8类型恰232行。这解释**259=232+27的元数据算术关系**，但尚不能证明27行就是spare/extra，也不能仅据后缀认定哪232行与论文分析完全一致。8列内extra/spare/reserve字面标记行数为0；禁止读取的Comment/Lot不能被用来补出排除理由。尚未比对OSF文件覆盖，不能认证259或232个实际纵向观测已存在。

| 匿名聚合字段 | 当前原值计数 |
|---|---|
| chemistry | NCA 64；LCO 70；NMC 18；LFP 107 |
| form factor | 18650 189；prismatic 18；pouch 52 |
| SOC | 原值50：109；原值100：150 |
| Temperature | 原值24：101；45：26；60：66；85：66 |
| recording frequency | weekly 158；monthly 57；half yearly 20；bi-annual 12；yearly 6；two yearly 6 |
| 相同type/SOC/Temperature组合 | 47组；14组各6行、25组各5行、6组各3行、1组15行、1组17行 |
| 上述条件再加Test_id | 51组；16组各6行、29组各5行、6组各3行 |

计数中的“组”仅是白名单静态字符串相同，不认证独立实验重复、生产Lot或因果可交换性；没有公开Test_id或Cell_id映射。全部8个获准字段无空值。近似记录频率是元数据，不能代替真实测量时间或授权未来信息。

## 身份与后续边界

私有目录`calendar_resource_directory_v1`保存原始根目录JSON、scope和回执；`calendar_static_metadata_v1`保存scope、8列私有映射与匿名摘要。均在既有隔离cache内，未发布原始CSV或观测。字节SHA如下，不等于OSF数据成员checksum：

- 根目录`root.json`：`1a31eac636ea012f7c021f51dfcfbbae7261526834e9c5338d3806bca8eacdef`。
- 根目录`RECEIPT.json`：`ffe313b8b7b467a08d582861146b32edadbcfb4c0986f86ffe567d82fc7632c1`。
- 8列私有映射：`3b23f42e9fec7d8c3470588db1e429f07dcd29b376e7cb573f4b7562e42b5b0f`。
- 匿名`SUMMARY.json`：`6c2c729cbabe4c5ee9111f3695b37d855a0c8e2492cada4b9da2b5fc2c460d3c`。

优势是官方目录显示小型summary ZIP可独立定位，静态条件与重复数量已有具体依据；限制是尚无任何新summary/raw观测读取或source前缀产品，232与259的论文纳入映射仍待限定证据。对元数据计数和字节身份置信度高；对spare身份、纵向覆盖及可建预测合同，本阶段不作认证。下一步范围须由主代理按元数据单独冻结，不能把本报告当下载或训练授权。
