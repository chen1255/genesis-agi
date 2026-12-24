# E010 冻结实验方案：8 KB 预算下的现实多分类概念漂移流与模块化多表示 Softmax 门控

> **状态**：冻结（本文件、`genesis/protocol10.py` 与 `data/e010/` 先于任何 E010 实现与测试代码独立提交）。
> **隔离纪律**：机制设计与对称网格仅在两条全新真实多分类流最前端的隔离沙盒分片（`covtype[0:6000)`、`rialto[0:5000)`）探索定型，严禁触碰 DEV 与 TEST。保留集共计 **44,000 步 / 110 块**（`covtype` 60×400 + `rialto` 50×400）一次性评测并如实归档正负结果。

---

## 1. 研究目标：从二分类（$C = 2$）迈向真实多分类（$C = 7, 10$）概念漂移

E001–E009 全部任务均处于二分类（$C = 2$）设定。E010 将 `Genesis` 架构原生推广至**多分类概念漂移现实流**（$C = 7$ 与 $C = 10$），检验在严格因果、零第三方依赖与 **$\le 8,192$ 字节（8 KB，折合每类仅 ~800 B）** 状态上限下，以下三大原生多分类核心机制能否在两类截然不同的真实领域上协同突破线性与非模块化非线性天花板：

1. **多分类 Softmax 对角牛顿更新（`SoftmaxDiagNewton`）**：
   - 对 $C$ 类耦合权重矩阵 $W \in \mathbb{R}^{C \times D}$ 与曲率矩阵 $H \in \mathbb{R}^{C \times D}_{\ge 0}$，交叉熵对数损失 $\ell(p, y) = -\log p_y$ 的精确对角 Hessian 为 $p_c(1 - p_c)\phi_j^2$：
     $$H_{c,j} \leftarrow \gamma H_{c,j} + p_c(1 - p_c)\phi_j^2, \qquad W_{c,j} \leftarrow \operatorname{clip}\!\left((1 - r(1-\gamma)) W_{c,j} + \frac{\eta\,(\mathbb{I}[c=y] - p_c)\phi_j}{H_{c,j} + \lambda}\right)$$
2. **多分类校准惊讶 CUSUM 影子重置**：
   - 将 E006/E009 的二元惊讶推广至 $C$ 类香农熵 $H(p) = -\sum_c p_c \log p_c$ 与惊讶方差 $V(p) = \sum_c p_c(-\log p_c - H(p))^2$：
     $$z_t = \frac{-\log p_{y_t} - H(p_t)}{\sqrt{V(p_t) + 0.25}}$$
     驱动线性快专家的影子工作区晋升与 $K = 2$ 槽多类情景技能归档。
3. **单层平面多分类模块化多表示 Fixed-Share 门控（`MultiClassGatedModRep`）**：
   - **模块 L（线性多类快/慢 + `K = 2` 情景技能）**：线性快（$\gamma_{lf} = 0.85$）、线性慢（$\gamma_{ls} = 0.992$）、影子重置与 $K = 2$ 槽 `int16` 量化多类线性技能；
   - **模块 C（连续非线性 `RFF12` 快/慢）**：零状态字节确定性 12 维随机傅里叶特征（6 对 SplitMix64 正余弦，尺度 $0.65 / \sqrt{d}$）拼接标准化线性特征（$D_c = 1 + d + 12$），配快（$\gamma_{cf} = 0.90$）与慢（$\gamma_{cs}$）双多类专家；
   - **模块 E（多类因果实体双哈希草图 `MultiClassEntitySketch`）**：领域无关地对满足整数判据的坐标 $(j, \operatorname{round}(x_j))$ 做双 SplitMix64 哈希至 $M = 64$ 个多类折扣计数桶（每桶 $C$ 类计数 + 桶总计数以对数 `uint8` 打包，总计仅 $64(C+1)$ 字节：7 类 `512 B`、10 类 `704 B`），以双哈希保守最小幅值输出每类 1 维中心化经验贝叶斯对数似然比 $s_c(x_t)$（经 $1/\sqrt{n_{\text{act}}}$ 缩放并截断至 $[-4, 4]$），驱动干净低维的多类实体慢专家（每类仅增 1 维特征 $D_e = 1 + d + 1$）。
4. **8 KB 严格可恢复二进制编码（`b"GA"`, 版本 `1`）**：
   - 所有专家权重以 `int16`（$Q = 1024$，覆盖 $[-31.999, +31.999] > w_{\text{clip}} = 8.0$）打包，对角曲率以对数 `uint8`（$\operatorname{round}(16 \log_2(1 + H))$）打包，多类实体草图计数以对数 `uint8`（$\operatorname{round}(16 \log_2(1 + c))$）打包。
   - 最坏峰值（含 `shadow_active = True` 与 `K = 2` 满槽）：`covtype (C=7, d=12) = 3,234 B`、`rialto (C=10, d=27) = 7,941 B`，严格 $\le 8,192\text{ B}$。

---

## 2. 两条全新未见的真实多分类数据流（双 SHA-256 固化于 `data/e010/`）

| 数据流 | 类别 $C$ / 维度 $d$ | SANDBOX（仅探索） | DEV（仅 `select()`） | HELD-OUT TEST（一次性） | 评估分块 |
|---|---|---:|---:|---:|---|
| `covtype` | `7` 类 / `d = 12`（10 连续地形 + 荒野 ID + 土壤 ID） | `[0, 6000)` | `[6000, 12000)` | `[12000, 36000)`（`24,000` 步，含第 15,120 行真实分布突变） | `60 × 400` |
| `rialto` | `10` 类 / `d = 27`（20 天威尼斯建筑 RGB 延时流，单帧内去序） | `[0, 5000)` | `[5000, 10000)` | `[10000, 30000)`（`20,000` 步） | `50 × 400` |

---

## 3. 12 模型三锚点对照与 4 项外科消融（对称 12 组 DEV 网格）

- **下界基线**：`majority`（拉普拉斯多类频次）、`persistence`（$C \times C$ 拉普拉斯 Markov-1 转移矩阵）。
- **线性强基线（对称 12 组两流 DEV 网格）**：
  - `online_linear_shared`（单时间尺度多类 `SoftmaxDiagNewton`，跨两流宏-2 选参）；
  - **`gated_linear`**（多类线性快/慢 + CUSUM 影子 + `K=2` 技能，12 组 DEV 公平调参）。
- **非线性单专家强基线（同等 12 组 DEV 网格，配备完全相同的 `RFF12 + MultiClassEntitySketch(M=64)` 特征）**：
  - **`online_nl_shared`**（跨两流单一配置的非模块化联合非线性多类模型）；
  - `online_nl_per_stream`（按两流分别独立选参的联合非线性特化专家）。
- **核心候选与 4 项外科消融（同等 12 组 DEV 网格，跨两流单一统一配置）**：
  - **`gated_modrep`**（完整三模块 8 KB 多类 Fixed-Share 门控模型）；
  - `gated_nocont`（关闭 `RFF12` 连续非线性模块）；
  - `gated_noent`（关闭 `MultiClassEntitySketch` 实体草图模块）；
  - `gated_nosk`（关闭 `K = 2` 多类情景技能库）；
  - `gated_off`（关闭门控，全保留集 **44,000 / 44,000 步** 逐比特等价于线性 `SoftmaxDiagNewton(lr_lin, gamma_lf)`）。
- **事后多类线性上限参照**：`oracle_linear_block`（每 400 步块内事后多类 L2 Softmax 批量拟合）。

---

## 4. 预注册通过判据（全部 5 项满足方判 `PASS`）

两真实多分类流物理独立，宏-2 配对差 $\hat{\Delta}_{\text{macro2}} = \frac{1}{2}(\hat{\Delta}_c + \hat{\Delta}_r)$，精确独立标准误 $\mathrm{SE}_{\text{macro2}} = \frac{1}{2}\sqrt{\mathrm{SE}_c^2 + \mathrm{SE}_r^2}$：

- **C0（多分类锚点与 8 KB 状态底线）**：所有在线模型全保留集每步状态 $\le 8,192\text{ B}$；`gated_modrep` 在 `covtype` 与 `rialto` 两流上交叉熵对数损失与 Top-1 准确率均严格优于 `majority`、`persistence` 与 `online_linear_shared`。
- **C1（突破多类线性门控天花板：`gated_modrep` vs `gated_linear`）**：宏-2 $\Delta\mathrm{LL}$ 的 95% CI 上界 `< 0.0`，且 `covtype` 与 `rialto` 两条流各自点估计均 `< 0.0`。
- **C2（多类模块化门控击败非模块化联合非线性：`gated_modrep` vs `online_nl_shared`）**：宏-2 $\Delta\mathrm{LL}$ 的 95% CI 上界 `< 0.0`，且任一单流退化不超过 `+0.005`。
- **C3（连续非线性 `RFF12` 模块因果价值：`gated_modrep` vs `gated_nocont`）**：宏-2 与 `covtype` 单流 95% CI 上界均 `< 0.0`。
- **C4（多类因果实体草图模块因果价值：`gated_modrep` vs `gated_noent`）**：宏-2 与 `rialto` 单流 95% CI 上界均 `< 0.0`。

同步如实报告多类 Brier 评分、相对 `gated_nosk` / `gated_off` / `online_nl_per_stream` / `oracle_linear_block` 的完整配对差与四路自动路由权重分布。
