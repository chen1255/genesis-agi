# E012 固化公开真实世界多分类漂移数据集说明（第三全新领域：`INSECTS`）

本目录为 E012 离线固化**全新未见第三真实多分类概念漂移流** `insects_40k.csv.gz`（与 `data/e010/` 中的 `covtype_36k.csv.gz` 及 `rialto_30k.csv.gz` 共同构成三大跨领域多分类 1-bit 上下文老虎机基准），全部不含任何个人隐私信息（Zero PII），采用确定性 `gzip(compresslevel=9, mtime=0)` 压缩并实行压缩体与明文双 SHA-256 校验。

## 数据来源与清洗记录

- **原始数据集**：**INSECTS-abrupt_balanced**（USP Stream Data Repository / River 官方远程源）
  - 参考文献：Souza, V. M. A., dos Reis, D. M., Maletzke, A. G., & Batista, G. E. A. P. A. (2020). *Challenges in benchmarking stream learning algorithms with real-world data*. Data Mining and Knowledge Discovery, 34(6), 1805–1858.
  - 上游文件：`abrupt_balanced.csv`（`14,151,769 B`，`52,848` 行，SHA-256: `f368a6f4b7f28ce2e9aa0a9e542e1f6924999cae3e8607f0637549798cb7b94a`）
  - 物理含义：光学激光传感器采集的 **6 种真实飞行昆虫物种**的振翅频谱特征（`d = 33` 连续特征），在实验室受控温度切换下包含 **5 次已知真实突变概念漂移**（文档记录位置：第 `14,352`、`19,500`、`33,240`、`38,682`、`39,510` 行）。
- **无泄漏固化处理**：
  - 严格保留原始时间顺序的前 **`40,000`** 行（零重排、零打乱，完整横跨全部 5 次真实温度突变漂移）；
  - 将 6 个原始整数物种编号按升序确定性重映射为 `0..5`（`{2: 0, 3: 1, 4: 2, 5: 3, 11: 4, 12: 5}`）；
  - 添加规范表头 `f1..f33,y`；在隔离沙盒 `[0, 6000)` 核验连续同行标签率 `17.10%`（接近均匀随机 `16.67%`，无人工顺序泄漏）。

## 切分与双 SHA-256 校验和

| 文件 | 类别数 $C$ | 特征数 $d$ | 总行数 | SANDBOX（仅探索） | DEV（仅选参） | TEST（一次性保留集） |
|---|---:|---:|---:|---|---|---|
| `insects_40k.csv.gz` | 6 | 33 | 40,000 | `[0, 6000)` | `[6000, 12000)` | `[12000, 40000)`（`70 × 400 = 28,000` 步） |

- `gz_bytes`: `4,239,005`
- `gz_sha256`: `9a538fbec6cee0557ebc6754125d61ae8299581a321a9b84aa54da722228ca6b`
- `raw_bytes`: `10,697,702`
- `raw_sha256`: `45b9c658b5714ae4337c1a447cc291df009771b1bbad0cccb946c937da753fcb`
