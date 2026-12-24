# E009 冻结实验方案：2 KB 预算下的模块化多表示 Fixed-Share 门控与因果非线性表示学习

> **状态**：冻结（本文件与 `genesis/protocol9.py` 先于任何 E009 实现与测试代码独立提交）。
> **隔离纪律**：机制设计与对称网格仅在三条真实流最前端的隔离沙盒分片（`elec[0:5760)`、`weather[0:3159)`、`airlines[0:6000)`）探索定型，严禁触碰 DEV 与 TEST。全量即时三真实流（`elec` 33,792 + `weather` 12,000 + `airlines` 36,000 = **81,792 保留步 / 238 块**）一次性评测并如实归档正负结果。

---

## 1. 研究问题与沙盒揭示的“联合非线性坍塌”现象

E006–E008 系统地推进了多时间尺度门控记忆与情景技能库，但同时暴露出**线性特征天花板**：在 `airlines` 上，100% 即时标签线性 `GatedStream` 仅达 `0.6147`（仅微弱领先多数类 `0.6364`），因为航空公司、出发/到达机场与航班号是高基数整数编码离散实体，线性缩放完全丧失实体身份；而在 `elec` 与 `weather` 上，线性模型也无法表达日内非线性阈值与气象二次物理交互。

隔离沙盒探索揭示了一项关键现象：**若将连续非线性特征与离散实体特征简单拼接进单个联合非线性在线模型（`online_nl_shared`），在跨三域单一配置下反而劣于线性 `GatedStream`**（沙盒宏-3 `0.4142 vs 0.4096`），因为 `elec` 需要快遗忘低正则、`weather` 需要中遗忘高正则、`airlines` 需要慢遗忘与纯净离散特征（连续多项式交叉项在整数 ID 上纯属噪声）。

为此，E009 提出零领域标识、零第三方依赖、严格因果且总可恢复状态 **$\le 2,048$ 字节（2 KB）** 的**单层平面模块化多表示门控架构 `GatedModRep`**：

1. **共享因果标准化前端**：`CausalNormalizer`（仅使用步 $t$ 之前统计，预测严格只读）。
2. **三大正交表示模块并行接入同一平面 Fixed-Share 贝叶斯门控 $\pi_t$**：
   - **模块 L（线性多时间尺度 + 情景技能库）**：保留 E006 经验证的线性快专家（$\gamma_{lf} = 0.78$）、线性慢专家（$\gamma_{ls} = 0.985$）、校准惊讶 CUSUM 影子重置与 $K = 4$ 槽 `int16` 量化情景技能库，保障冷启动与局部线性切换零退化；
   - **模块 C（连续非线性表示：饱和二次项 + 16 维确定性随机傅里叶特征 `Quad+RFF16`）**：对标准化 $z$ 构造零状态字节开销的确定性非线性特征 $[1, z_1\dots z_d, \frac{z_j^2}{1+0.25 z_j^2} - 0.6, \cos(W z), \sin(W z)]$（8 对正余弦、SplitMix64 伪高斯投影矩阵 $W$、尺度 $0.65/\sqrt{d}$），配置快/慢双对角牛顿专家（$\gamma_{cf}, \gamma_{cs}$），专攻连续非线性物理与周期阈值；
   - **模块 E（因果实体身份双哈希保守目标编码草图 `EntitySketch`）**：完全领域无关地检查每列 $x_j$ 是否为整数值（$|x_j - \operatorname{round}(x_j)| < 10^{-9}$ 且 $|x_j| \le 10^6$），用两组独立 SplitMix64 哈希将 $(j, \operatorname{round}(x_j))$ 映射到 $M = 256$ 个折扣 Beta-Binomial 桶 $(b_n, b_s)$（`uint16` 定点 $Q_{\text{sk}} = 32$ 打包，精确占 `1,024 B`，折扣率 $\gamma_{\text{ent}} = 0.999$，经验贝叶斯先验 $m = 6.0$），仅使用步 $t$ 之前的统计以双哈希保守最小幅值融合输出 $d$ 维中心化对数几率，驱动干净的低维慢实体对角牛顿专家（维度 $1 + 2d$，零多项式噪声污染）。
3. **2 KB 严格可恢复二进制编码（`b"G9"`, 版本 `1`）**：
   - 线性主干与实体权重/曲率、连续非线性权重均存 `float32`，连续非线性对角曲率以对数 `uint16`（$\operatorname{round}(4096 \log_2(1+h))$）打包，4 槽线性技能以 `int16`（$Q=2048$）打包，256 桶实体草图以 `uint16`（$Q=32$）打包。
   - 最坏峰值状态字节数：`elec (d=6) = 1,835 B`、`airlines (d=7) = 1,915 B`、`weather (d=8) = 1,995 B`，全部严格 $\le 2,048\text{ B}$。

---

## 2. 三大真实领域数据流（复核 E006/E008 双 SHA-256 固化数据，全量即时反馈）

| 数据流 | 特征类型与维度 | SANDBOX（仅探索） | DEV（仅 `select()`） | HELD-OUT TEST（一次性） | 评估分块 |
|---|---|---:|---:|---:|---|
| `elec` | 连续电力市场特征（`d = 6`） | `[0, 5760)` | `[5760, 11520)` | `[11520, 45312)`（`33,792` 步） | `88 × 384` |
| `weather` | 原始未缩放物理气象特征（`d = 8`） | `[0, 3159)` | `[3159, 6159)` | `[6159, 18159)`（`12,000` 步） | `60 × 200` |
| `airlines` | 混合离散实体 ID + 连续航班特征（`d = 7`） | `[0, 6000)` | `[6000, 12000)` | `[12000, 48000)`（`36,000` 步） | `90 × 400` |

所有在线模型严格逐前预测（先 `predict_proba(x_t)` 计分，后 `observe(x_t, y_t)` 更新），每步强制校验 `len(dump_state()) <= 2048`。

---

## 3. 12 模型三锚点对照与 4 项外科消融（对称 24 组 DEV 网格）

- **下界基线**：`majority`、`persistence`（Markov-1）。
- **线性强基线（各自独立对称 24 组三流 DEV 网格）**：
  - `online_linear_shared`（单时间尺度线性对角牛顿，24 组）；
  - **`gated_linear`**（E006 线性多时间尺度 + `K=4` 技能库冠军，公平开放 24 组三流 DEV 网格重选参）。
- **非线性单专家强基线（同等 24 组三流 DEV 网格，配备完全相同的 `Quad+RFF16 + EntitySketch(M=256)` 特征）**：
  - **`online_nl_shared`**（跨三流统一配置的联合非线性对角牛顿，检验模块化门控的必要性）；
  - `online_nl_per_stream`（按三流分别独立调参的联合非线性特化专家，高难度参考锚点）。
- **核心候选与 4 项外科消融（同等 24 组三流 DEV 网格，跨三流单一统一配置）**：
  - **`gated_modrep`**（完整三模块 Fixed-Share 门控架构，$\le 2,048\text{ B}$）；
  - `gated_nocont`（仅设 `use_cont = False`，隔离 `Quad+RFF16` 连续非线性模块净收益）；
  - `gated_noent`（仅设 `use_ent = False`，隔离 `EntitySketch` 因果实体草图模块净收益）；
  - `gated_nosk`（仅设 `max_skills = 0`，隔离 `K=4` 情景线性技能库净收益）；
  - `gated_off`（仅设 `gate_enabled = False`，全 TEST 81,792 步逐比特等价于线性 `DiagNewtonOnline(lr_lin, gamma_lf)`）。
- **事后线性理论上限参照**：`oracle_linear_block`（每块内事后全量 L2 逻辑回归，检验非线性因果在线模型能否在部分真实流上突破事后分块线性上限）。

---

## 4. 预注册通过判据（全部 5 项满足方判 `PASS`）

三真实流物理独立，宏-3 配对差 $\hat{\Delta}_{\text{macro3}} = \frac{1}{3}(\hat{\Delta}_e + \hat{\Delta}_w + \hat{\Delta}_a)$，精确独立标准误 $\mathrm{SE}_{\text{macro3}} = \frac{1}{3}\sqrt{\mathrm{SE}_e^2 + \mathrm{SE}_w^2 + \mathrm{SE}_a^2}$：

- **C0（三流锚点与 2 KB 状态底线）**：所有在线模型全保留集每步状态 $\le 2,048\text{ B}$；`gated_modrep` 在 `elec`、`weather`、`airlines` 三流上对数损失与准确率均严格优于 `majority`、`persistence` 与 `online_linear_shared`。
- **C1（突破线性多时间尺度天花板：`gated_modrep` vs `gated_linear`）**：三流宏-3 $\Delta\mathrm{LL}$ 的 95% CI 上界 `< 0.0`，且任一单流退化不超过 `+0.002`。
- **C2（模块化门控击败非模块化联合非线性：`gated_modrep` vs `online_nl_shared`）**：三流宏-3 $\Delta\mathrm{LL}$ 的 95% CI 上界 `< 0.0`，且任一单流退化不超过 `+0.003`。
- **C3（连续非线性模块因果价值：`gated_modrep` vs `gated_nocont`）**：三流宏-3 $\Delta\mathrm{LL}$ 的 95% CI 上界 `< 0.0`，且 `elec` 单流 95% CI 上界 `< 0.0`。
- **C4（因果实体哈希草图模块因果价值：`gated_modrep` vs `gated_noent`）**：三流宏-3 $\Delta\mathrm{LL}$ 的 95% CI 上界 `< 0.0`，且 `airlines` 单流 95% CI 上界 `< 0.0`。

同步如实报告 `gated_modrep` 相对 `gated_nosk`、`gated_off`、`online_nl_per_stream` 与事后分块线性上限 `oracle_linear_block` 的完整配对差与三模块自动路由权重分布。
