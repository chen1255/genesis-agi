# E012 冻结实验方案：8 KB 三真实域多分类上下文老虎机修复验证（零偏实体草图 + `Quad+RFF12` + Page-Hinkley 自适应 UCB）

> **状态**：**FROZEN（在编写任何 E012 实现、测试代码或接触 DEV/TEST 切分之前独立提交冻结）**。  
> **隔离探索与反过拟合声明**：为避免在修复 E011 失败项（C1 与 C4）时对既有测试流过拟合，E012 引入**全新未见第三真实多分类概念漂移流 `insects_40k.csv.gz`**（Souza et al. 2020 `INSECTS-abrupt_balanced`，`C=6` 物种、`d=33` 激光振翅传感特征，含 5 次真实突变温度漂移）。本方案全部机制与固定超参仅在三流隔离 SANDBOX 前缀（`covtype [0,6000)`、`rialto [0,5000)`、`insects [0,6000)`）验证，冻结前零接触任何 DEV 或 TEST 切分。

---

## 1. 针对 E011 根因的三项精准假设

E011（DAY 012）在严格 1-bit 部分反馈下取得 3/5 PASS（C0、C2、C3）并诚实归档 FAIL（C1、C4），定位出两条精确机理根因。E012 一次性检验以下三项无领域特化的通用机制升级：

1. **零偏精确命中实体草图（`BanditEntitySketchPosOnly`）**：彻底移除 E011 在 $r_t = 0$ 时以 `0.5 × q_mix` 写入幻觉 EM 伪计数的逻辑，改为**仅在精确命中 $r_t = 1$（确知 $y_t = a_t$）时更新多分类哈希计数 `(bn[b] += 1, bc[b][a_t] += 1)`**。由贝叶斯恒等式 $\frac{P(k \mid b, r=1)}{P(k \mid r=1)} = \frac{P(b \mid k)}{P(b \mid r=1)}$，臂拉取频率偏差在对数提升率中自动抵消，同时彻底根除冷启动确认偏差；
2. **自校准 Page-Hinkley 漂移门控自适应 UCB**：仅凭观测 1-bit 事件对数损失 $\ell_t = \min(4, \ell_{\text{marg}}(q_{\text{mix}, a_t}, r_t))$ 维护流自身滑动基线 $\bar{\ell}_t = 0.992\,\bar{\ell}_{t-1} + 0.008\,\ell_t$ 与 Page-Hinkley 统计量 $C_t = \text{clip}(C_{t-1} + (\ell_t - \bar{\ell}_t - 0.12), 0, 10)$，仅当 $C_t > 3.5$ 时线性激活 UCB 探索 $c_{\text{eff}}(t) = c_{\text{ucb}}\cdot\min(1, \frac{C_t - 3.5}{3.5})$——平稳期 `c_eff = 0` 消除恒定高 UCB 的过探索税，真实突变期瞬时激活重探；
3. **连续非线性表示升级为 `Quad+RFF12`**：将 E009 的中心化对角二次特征 $\text{clip}((z_j^2 - 1)/\sqrt{2}, -4, 4)$ 与 6 对固定 RFF12 合并（`dim_c = 1 + 2d + 12`），适配 33 维光学频谱 `insects` 与连续地形 `covtype`，同时严守 **8 KB（`8,192 B`）** 可恢复二进制状态硬上限。

---

## 2. 三大跨领域真实流与切分（72,000 保留步 / 180 块）

| 数据集 | 领域 | 动作数 $C$ | 特征数 $d$ | SANDBOX（仅探索） | DEV（仅选参） | TEST（一次性评测） |
|---|---|---:|---:|---|---|---|
| `covtype` | 美国林务局森林生态 | 7 | 12 | `[0, 6000)` | `[6000, 12000)` | `[12000, 36000)`（`60 × 400 = 24,000` 步） |
| `rialto` | 威尼斯里亚托桥 20 日视觉 | 10 | 27 | `[0, 5000)` | `[5000, 10000)` | `[10000, 30000)`（`50 × 400 = 20,000` 步） |
| **`insects`** | **全新未见：激光昆虫振翅传感** | **6** | **33** | **`[0, 6000)`** | **`[6000, 12000)`** | **`[12000, 40000)`（`70 × 400 = 28,000` 步，含全部 5 次突变漂移）** |

全部 12 个老虎机模型严格遵守 E011 的 **1-bit 零隐藏标签泄漏契约**（`select_action` 只读，`observe_feedback` 仅接收 `(x_t, a_t, r_t)`），并在 `tests/test_e012.py` 逐类数学验证。

---

## 3. 8 KB 二进制状态规范（`b"GC"` v1）与对称公平对照

- **最坏理论状态峰值**（`rialto`, `C=10, d=27`, `gated_modrep_ph`）：`28 B` 头（含 `ell_bar`, `ph_cusum` 8 字节）+ `216 B` 归一化器 + `40 B` 草图基频 + `704 B` 64 桶草图表 + `1,680 B` 线性快慢 + `4,020 B` `Quad+RFF12` 快慢 + `870 B` 实体专家 + `20 B` 门控权重 = **`7,578 B ≤ 8,192 B`**（`insects` 约 `5,498 B`，`covtype` 约 `3,078 B`）；
- **完全对称公平升级**：
  - `gated_lin_bandit` 同步享有与 `gated_modrep_ph` 完全相同的 Page-Hinkley 自适应 UCB 与 12 配置 DEV 网格；
  - `nl_ucb_shared` 与 `nl_ucb_per_stream` 同步升级为完全相同的 `Quad+RFF12` + 零偏 `BanditEntitySketchPosOnly` 特征，且 `lin_ucb_shared`/`nl_ucb` 的探索网格均包含 `c_ucb = 0.0`（`{0.0, 0.3, 0.7}`）；
  - 全部 5 个可调家族均享有严格的 12 配置 DEV 网格（最大化三域宏-3 实得奖励率）。
- **13 模型阵容**：
  - 下界：`noncontextual_ucb`、`lin_eps_shared`；
  - 强简单基线：`lin_ucb_shared`、`gated_lin_bandit`（含 PH 门控）、`nl_ucb_shared`、`nl_ucb_per_stream`（均含 `Quad+RFF12 + PosOnly`）；
  - 统一候选与 5 项外科消融：`gated_modrep_ph`、`gated_off`（关闭门控，与 `SingleBanditSoftmax(lr=1.0, γ=0.95)` 含 PH 门控 BIT-EXACT）、`gated_greedy`（`c_ucb=0`）、`gated_const_ucb`（同 `c_ucb` 但关闭 PH 门控）、`gated_nocont`（移除 `Quad+RFF12`）、`gated_noent`（移除 `PosOnly EntitySketch`）；
  - 全反馈上界参照：`full_feedback_modrep`。

---

## 4. 预注册 5 项通过判据（三域宏-3，全部满足方为 `PASS`）

主指标为保留集逐块实得奖励率 $\bar{R}$（越高越好），配对差 $\Delta R = R(\text{gated\_modrep\_ph}) - R(\text{ref})$（`> 0` 胜），跨 `60 + 50 + 70 = 180` 保留块计算各流及宏-3 均值与独立三流合成 95% 置信区间（`z = 1.96`）：

- **C0（8 KB 硬帽与三流锚点底线）**：全部 12 个老虎机模型每步状态均 `≤ 8,192 B`；`gated_modrep_ph` 在 `covtype`、`rialto`、`insects` **全部三流**上均严格击败 `noncontextual_ucb`、`lin_eps_shared` 与 `lin_ucb_shared`；
- **C1（三域全面击败多时间尺度线性门控 `gated_lin_bandit`）**：宏-3 $\Delta R$ 的 95% CI 下界 `> 0.0`，且 `covtype`、`rialto`、`insects` **全部三流**点估计均 `> 0.0`；
- **C2（模块化并联击败同特征联合非线性 `nl_ucb_shared`）**：宏-3 $\Delta R$ 的 95% CI 下界 `> 0.0`，且任一单流退化不超过 `−0.010`（`−1.0 pp`）；
- **C3（`Quad+RFF12` 连续非线性外科消融 vs `gated_nocont`）**：宏-3 $\Delta R$ 与 `covtype` $\Delta R$ 的 95% CI 下界均 `> 0.0`；
- **C4（零偏 `PosOnly EntitySketch` 修复检验 vs `gated_noent`）**：宏-3 $\Delta R$ 与 `rialto` $\Delta R$ 的 95% CI 下界均 `> 0.0`。

另同步报告 `vs gated_const_ucb`（直接检验 Page-Hinkley 门控 vs 恒定 UCB）、`vs gated_greedy`、`vs nl_ucb_per_stream` 与 `vs full_feedback_modrep` 的完整配对统计与三项独立重算审计。
