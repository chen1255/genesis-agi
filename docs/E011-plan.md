# E011 冻结实验方案：6 KB 真实世界多分类上下文老虎机（真 1-bit 部分反馈 + 模块化多表示门控）

> **状态**：**FROZEN（在编写任何 E011 实现、测试代码或接触 DEV/TEST 切分之前独立提交冻结）**。  
> **隔离探索声明**：本方案全部机制选择与固定超参均基于严格隔离的 SANDBOX 前缀（`covtype [0, 6000)` 与 `rialto [0, 5000)`），在冻结提交前未以任何形式读取或评估 `DEV` 或 `TEST` 切分。

---

## 1. 核心科学问题

E005a（DAY 005）在合成 4 臂上下文老虎机上验证了部分反馈下的门控记忆，E010（DAY 011）在全反馈真实多分类概念漂移流（`covtype` `C=7`、`rialto` `C=10`）上验证了 8 KB 模块化多表示门控。E011 首次将两条主线在**非合成真实多分类概念漂移流**上合龙：

> **在每步仅能选择一个动作 $a_t \in \{0, \dots, C-1\}$、仅观测二元正确性回报 $r_t = \mathbb{I}[a_t = y_t] \in \{0, 1\}$（猜错时永不揭晓真实类别 $y_t$），且严守 6 KB（`6,144 B`）可恢复二进制状态硬上限下，单一跨流统一的模块化多表示门控老虎机（精确边际似然 Bandit Softmax + 维度归一化混合对数几率 UCB + EM-Marginal 实体草图）能否在两项异构真实流上同时显著击败线性老虎机、多时间尺度线性门控老虎机与单时间尺度联合非线性老虎机，并经受双表示模块外科消融检验？**

---

## 2. 数据集、切分与真部分反馈交互契约

复用 `data/e010/` 中已双 SHA-256 固化的两项公开真实多分类概念漂移流（见 [`data/e010/README.md`](../data/e010/README.md) 与 [`genesis/protocol10.py`](../genesis/protocol10.py)）：

| 数据集 | 动作数 $C$ | 特征维数 $d$ | SANDBOX（仅探索） | DEV（仅选参） | TEST（一次性评测） |
|---|---:|---:|---|---|---|
| `covtype` | 7 | 12 | `[0, 6000)` | `[6000, 12000)` | `[12000, 36000)`（`60 × 400 = 24,000` 步） |
| `rialto` | 10 | 27 | `[0, 5000)` | `[5000, 10000)` | `[10000, 30000)`（`50 × 400 = 20,000` 步） |

**严格 1-bit 部分反馈契约**（适用于全部 11 个老虎机模型，单测强校验）：
1. 观测上下文 $x_t \in \mathbb{R}^d$；
2. 模型以只读方式调用 `select_action(x_t) -> (a_t, q_{a_t})`（不得修改内部状态）；
3. 环境计算并仅返回标量二元回报 $r_t = \mathbb{I}[a_t = y_t] \in \{0, 1\}$；
4. 模型仅通过 `observe_feedback(x_t, a_t, r_t)` 更新状态——当 $r_t = 0$ 时，无论真实类别 $y_t$ 是其余 $C-1$ 个类中的哪一个，模型内部状态与后续一切动作必须**比特级完全一致**。

---

## 3. 精确算法与 6 KB 可恢复二进制状态规范

### 3.1 精确边际似然 Bandit Softmax（对角 Fisher 自然梯度）

隔离沙盒探索揭示：直接用独立 1-vs-rest 伯努利对数损失给多专家门控打分存在「悲观低估陷阱」（欠拟合专家对所有动作预测低概率从而在 $r_t=0$ 时赚取低对数损失）。改用严格归一化的分类单纯形模型 $q = \text{softmax}(z) \in \Delta^{C-1}$ 后，观测二元事件 $R_t = \mathbb{I}[Y_t = a_t]$ 的精确边际分布为 $R_t \sim \text{Bernoulli}(q_{a_t})$，其精确负对数似然与对角 Fisher 信息阵为：
$$\ell_{\text{marg}}(q, a_t, r_t) = -\bigl[r_t \ln q_{a_t} + (1 - r_t)\ln(1 - q_{a_t})\bigr]$$
- 当 $r_t = 1$：$\nabla_{z_k} = \mathbb{I}[k = a_t] - q_k$，对角 Fisher $I_k = q_k(1 - q_k)$；
- 当 $r_t = 0$：设 $\rho = \min\!\bigl(20, \frac{q_{a_t}}{\max(10^{-6}, 1 - q_{a_t})}\bigr)$，则 $\nabla_{z_{a_t}} = -q_{a_t}, I_{a_t} = q_{a_t}(1 - q_{a_t})$，且对所有 $k \neq a_t$ 有 $\nabla_{z_k} = +\rho q_k, I_k = \rho q_k^2 \ge 0$。

对角牛顿更新（固定 `NEWTON_L2_RATE = 0.05`，权重裁剪 `[-8, +8]`）：
$$H_{k,i} \leftarrow \gamma H_{k,i} + I_k \phi_i^2, \qquad W_{k,i} \leftarrow \text{clip}\!\left((1 - 0.05(1 - \gamma)) W_{k,i} + \frac{\eta \nabla_{z_k} \phi_i}{H_{k,i} + \lambda},\, -8,\, 8\right)$$

### 3.2 维度归一化混合对数几率 UCB 与 EM-Marginal 实体草图

- **单专家维度归一化后验标准差**：$s^{(j)}_k(x_t) = \sqrt{\frac{1}{D_j}\sum_{i=1}^{D_j} \frac{\phi_{j,i}(x_t)^2}{H^{(j)}_{k,i} + \lambda_j}}$（消除不同特征维数 `d=12/27` 与 `dim_l/dim_c/dim_e` 间的探索尺度失衡，确定性零种子方差）；
- **单层平面 Fixed-Share 5 专家池（`gated_modrep_bandit`）**：
  - 线性主干：快/慢 2 专家（`lr_lf=1.0, γ_lf=0.95`；`lr_ls=0.9, γ_ls=0.995`；`λ_lin=1.0`）；
  - 连续非线性 `RFF12`：快/慢 2 专家（`6` 对固定 `cos/sin`，`γ_cf=0.96, γ_cs=0.994`，`lr_cf=1.1·lr_nl, lr_cs=0.85·lr_nl`）；
  - 因果 `BanditEntitySketchEM` 专家（`M=64` 桶，每 `16` 步按 `0.998^16` 衰减，`prior_m=4.0`）：当 $r_t=1$ 时精确累加 `(bn[b] += 1, bc[b][a_t] += 1)`；当 $r_t=0$ 时仅利用更新前的因果混合后验 $q_{\text{mix}}$ 按权重 `0.5` 将质量按 $q_{\text{mix},k}/(1 - q_{\text{mix},a_t})$ 分配给 $k \neq a_t$（全程永不接触 $y_t$，且严格维持 $0 \le bc[b][k] \le bn[b]$）；
- **动作选择**：混合概率 $q_{\text{mix},k} = \sum_j w_j q^{(j)}_k$，混合不确定性 $s_{\text{mix},k} = \sum_j w_j s^{(j)}_k$，选择 $a_t = \arg\max_k \bigl[\ln q_{\text{mix},k} + c_{\text{ucb}} s_{\text{mix},k}\bigr]$（平票取最小下标）；
- **Fixed-Share 门控更新**：按各专家精确边际负对数似然 $\ell^{(j)}_t = \ell_{\text{marg}}(q^{(j)}, a_t, r_t)$ 贝叶斯更新后以 $\alpha_{\text{share}} = 0.015$ 均匀混合。
- **关闭门控比特精确等价性**：当 `gate_enabled = False`（`gated_off`）时，仅运行线性快专家，每步动作、概率与权重/曲率矩阵与 `SingleBanditSoftmax(c, d, use_nl=False, lr=1.0, gamma=0.95, lam=1.0, c_ucb=c_ucb)` **BIT-EXACT 逐比特一致**。

### 3.3 6 KB 可恢复二进制编解码（`b"GB"` v1）

全部 11 个在线老虎机模型实现 `dump_state()` / `restore_state()` / `state_size_bytes()`，每步强制验证 `len(state) <= 6,144 B`：
- 权重采用 `int16`（`×1024.0`），对角 Fisher 曲率与 `BanditEntitySketchEM` 桶计数采用 `uint8` 对数编码（`16·log2(1+v)`），`lin_eps_shared` 的 `SplitMix64` PRNG 仅占 8 字节；
- 最坏理论峰值（`rialto`, `C=10, d=27`, `gated_modrep_bandit`）：`24 B` 头 + `216 B` 归一化器 + `44 B` 草图先验 + `704 B` 草图表 + `1,680 B` 线性快慢 + `2,400 B` RFF12 快慢 + `870 B` 实体专家 + `20 B` 门控权重 = **`5,958 B ≤ 6,144 B`**（留有 `186 B` 安全余量）；`covtype` 峰值为 **`2,158 B`**。

---

## 4. 三锚点对照、对称 12 配置 DEV 选参与预注册判据

### 4.1 模型阵容（11 个真部分反馈老虎机 + 1 个全反馈参照上限）

1. **下界锚点**：`noncontextual_ucb`（忽略上下文的折扣 Beta-Bernoulli UCB）、`lin_eps_shared`（线性 Bandit-Softmax + $\varepsilon$-greedy，12 配置 DEV 网格）；
2. **强简单上下文老虎机基线**：`lin_ucb_shared`（单时间尺度线性 Fisher-UCB，12 配置）、`gated_lin_bandit`（线性快慢 Fixed-Share，12 配置）、`nl_ucb_shared`（单时间尺度联合 `RFF12+EntitySketchEM`，12 配置）与 `nl_ucb_per_stream`（按流单独选参的联合非线性老虎机）；
3. **统一候选与外科消融**：`gated_modrep_bandit`（跨双域单一 12 配置 DEV 选参）、`gated_off`（关闭门控）、`gated_greedy`（`c_ucb=0.0` 零 UCB 探索消融）、`gated_nocont`（移除 `RFF12`）、`gated_noent`（移除 `BanditEntitySketchEM`）；
4. **全反馈上界参照**：`full_feedback_modrep`（完全相同的 5 专家模块化架构，但每步获知真实标签 $y_t$ 用于度量 1-bit 部分反馈的信息回收率）。

DEV 选参目标：最大化双域宏平均实得奖励率 $\bar{R}_{\text{M2}} = \frac{1}{2}(\bar{R}_{\text{cov}} + \bar{R}_{\text{ria}})$（全部 5 个可调家族均严格享有 12 配置对称网格与相同的探索尺度网格 `c_ucb ∈ {0.2, 0.5, 0.9}`）。

### 4.2 预注册 5 项通过判据（全部满足方为 `PASS`，正负结果均如实归档）

主指标为保留集逐块实得奖励率 $\bar{R}$（越高越好；等价于遗憾率 $1 - \bar{R}$ 越低越好），配对差 $\Delta R = R(\text{gated\_modrep\_bandit}) - R(\text{ref})$（`> 0` 胜），跨 `60` 个 `covtype` 块与 `50` 个 `rialto` 块计算 95% 置信区间（`z = 1.96`）：

- **C0（锚点底线与 6 KB 硬上限）**：全部 11 个老虎机模型每步状态均 `≤ 6,144 B`；`gated_modrep_bandit` 在 `covtype` 与 `rialto` 上均严格高于 `noncontextual_ucb`、`lin_eps_shared` 与 `lin_ucb_shared`；
- **C1（突破多时间尺度线性门控 `gated_lin_bandit`）**：宏-2 $\Delta R$ 的 95% CI 下界 `> 0.0`，且 `covtype` 与 `rialto` 两流点估计均 `> 0.0`；
- **C2（模块化并联击败单时间尺度联合非线性 `nl_ucb_shared`）**：宏-2 $\Delta R$ 的 95% CI 下界 `> 0.0`，且任一单流退化不超过 `−0.010`（`−1.0 pp`）；
- **C3（`RFF12` 连续非线性外科消融 vs `gated_nocont`）**：宏-2 $\Delta R$ 与 `covtype` $\Delta R$ 的 95% CI 下界均 `> 0.0`；
- **C4（`BanditEntitySketchEM` 实体草图外科消融 vs `gated_noent`）**：宏-2 $\Delta R$ 与 `rialto` $\Delta R$ 的 95% CI 下界均 `> 0.0`。

另同步报告 `vs gated_greedy`（UCB 探索增益）、`vs nl_ucb_per_stream`（按流特调联合非线性）与 `vs full_feedback_modrep`（1-bit 信息回收率）的完整配对统计与独立三项重算审计。
