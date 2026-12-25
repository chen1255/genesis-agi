# E015 冻结实验方案：8 KB 四域预算受限与延迟人机复核的选择性拒识

> **方法论冻结声明**：本方案与 [genesis/protocol15.py](../genesis/protocol15.py) 在任何 E015 模型实现与测试编写之前作为独立提交冻结。全部机制设计与先验常数均仅基于四域隔离沙盒（`covtype [0:6000)`、`rialto [0:5000)`、`insects [0:6000)`、`gasdrift [0:1910)`）确定，**零触碰任何 DEV 或 TEST 样本**。评测后无论总判定为 PASS 还是 FAIL，均严格按本冻结方案如实归档、永不事后调参。

---

## 1. 科学问题：现实部署的三大约束统一

[E014（DAY 015）](DAY015.md) 证明了选择性拒识与 16 字节零偏差在线 Platt 校准可将总代价直降 `52.1%` 并追平免费全标签 Oracle，但留下两项现实缺口与一项架构瑕疵：
1. **无上限人工容量假设**：E014 在 `insects` 上平均升级 `54.7%` 流量、骤变期高达 `91.5%`，远超真实人工审核席位的吞吐上限；
2. **零审核延迟假设**：E014 假设人工标签 $y_t$ 在同一步瞬时返回，忽略了真实工单排队审核延迟；
3. **空键域实体草图混合物稀释税**：E014 仅因纯浮点流（`gasdrift`）中空整数键的第 5 专家仍保留 `18–20%` Fixed-Share 均摊权重，导致 C4 `noent` 宏-4 差 `+0.00045` 跨零。

E015 将 **E008（令牌桶硬预算 + 非零延迟）**、**E013（四域 8 KB 维度感知多分类主干）** 与 **E014（代价敏感选择性拒识 + 无偏 Platt 校准）** 统一到同一四域 81,600 步（204 块）严格因果框架下：

### 交互时间线（每步 $t$）
1. **成熟延迟人工工单回流（`HUMAN_DELAY = 10`）**：将步 `t - 10` 提交的 `ABSTAIN` 工单 `(x_{t-10}, y_{t-10})` 交付智能体。智能体从其**内置于 8 KB 状态的 10 槽循环队列**中取出步 `t - 10` 原始因果记录 `(a_star_old, q_max_old)` 无偏更新 16 B Platt 校准器，并用 `(x_{t-10}, y_{t-10})` 对 5 专家与 Fixed-Share 门控执行精确全标签更新（零未来泄漏，不重复更新 `CausalNormalizer`）。
2. **硬容量令牌桶充能（`B = 0.25`, `TOKEN_INIT = 8.0`, `TOKEN_CAP = 16.0`）**：`tokens = min(16.0, tokens + 0.25)`。物理保证全流总人工升级率严格不超过 `≤ int(8 + 0.25 × N) / N`（`≤ 25.08%`）。
3. **选择性决策**：智能体仅观测 $x_t$ 与 `can_abstain = (tokens >= 1.0)`：
   - 若执行 `ABSTAIN`（需 `tokens >= 1.0`）：扣减 `1.0` 令牌、立即支付复核代价 `c_rej = 0.25`、向外部工单队列压入 `(t + 10, x_t, y_t)`（**步 $t$ 绝不揭晓 $y_t$**），并将 `(due_delta=10, a_star, q_max)` 压入内置 8 KB 序列化队列；
   - 若自主执行 $a_t \in \{0,\dots,C-1\}$（含令牌耗尽时的强制自主执行）：命中付 `0.00`、误判付 `1.00`，即时获 1-bit 反馈 $r_t = \mathbb{I}[a_t=y_t]$（猜错绝不揭晓 $y_t$），立即更新 Platt、专家与门控。

### 两项核心第一性原理机制（零领域标识，总状态峰值 `7,651 B ≤ 8,192 B`）
1. **4 字节在线拉格朗日原-对偶影子价格（`lam_dual ∈ [0, 0.75]`）**：
   最小化 $\mathbb{E}[c_{\text{rej}} u_t + (1-u_t)(1-\hat{p}_t)]$ 受限于 $\mathbb{E}[u_t] \le B = 0.25$ 的最优决策规则为：
   $$\tau_t = \max(0.0,\; 1 - c_{\text{rej}} - \lambda_t) = \max(0.0,\; 0.75 - \lambda_t), \qquad \lambda_{t+1} = \operatorname{clip}\big(\lambda_t + \eta_\lambda (\mathbb{I}[\hat{p}_t < \tau_t] - B),\; 0.0,\; 0.75\big)$$
   在预算充裕域（`covtype`/`gasdrift` 平稳段）自动收敛至 $\lambda_t \to 0$（还原精确贝叶斯 Chow `0.75`）；在预算饱和域（`rialto`/`insects`）自动抬升影子价格，把稀缺 25% 人工名额精准留给最低置信度的灾难级误判，彻底根除贪心令牌桶饿死现象。
2. **零字节尺度不变键存在性门控（Key-Presence Gating）**：
   因每个整数特征在双哈希下产生 2 个键，当且仅当 `len(keys) >= max(4, d_raw // 2)`（即至少 25% 维度为精确离散整数）时激活第 5 专家 `EntitySketch`；纯浮点流（`insects`/`gasdrift`）上自动将其有效混合权重严格置零并保持其余活跃专家 Fixed-Share 归一化，彻底消除无键域混合物稀释税。

---

## 2. 对称 12 配置 DEV 选参网格与 14 模型评估套件

所有 4 个调参家族均严格拥有 **12 个 DEV 配置**（在四域 19,400 DEV 步、相同 `B=25%, D=10` 约束下最小化宏-4 平均代价），且公平将同款 16 B 延迟无偏 Platt + 4 B 拉格朗日对偶控制器授予全部线性与联合非线性基线（固定 `cal_gamma = 0.992`）：
1. `never_abstain_modrep`（下界锚点：0% 人工升级，纯 1-bit 老虎机）。
2. `periodic_25_modrep`（等预算被动下界：确定性每 4 步 1 次 = 25% 人工升级，同样延迟 10 步）。
3. `lin_dual_shared`（单线性 + Platt + Dual，12 配置）：`lr ∈ {0.6, 1.0, 1.4} × gamma ∈ {0.985, 0.995} × eta_lam ∈ {0.015, 0.025}`。
4. `gated_lin_dual`（公平升级：维度感知双线性门控 + Platt + Dual，12 配置）：`lr_lf ∈ {0.8, 1.2} × gamma_lf ∈ {0.92, 0.96} × eta_lam ∈ {0.010, 0.020, 0.030}`。
5. `nl_dual_shared` & `nl_dual_per_stream`（公平升级：联合 `Quad+RFF12 + 整数 PosOnly` + 维度岭 + Platt + Dual，12 配置）：`lr ∈ {1.0, 1.3} × lam0 ∈ {1.5, 2.5} × eta_lam ∈ {0.010, 0.020, 0.030}`。
6. **`gated_dual_abst`（核心候选，单一跨四域配置，12 配置）**：`lr_nl ∈ {1.0, 1.3} × lam0_nl ∈ {1.5, 2.0} × eta_lam ∈ {0.010, 0.020, 0.030}`。
7. **6 项外科消融 + 1 项预算受限全标签上限**（全部继承 `gated_dual_abst` 选出的 DEV 配置）：
   - `gated_off`（关闭门控，须在全部 81,600 步与 `SingleDualAbstain(use_nl=False, lr=1.0, gamma=0.95, lam0=1.0, dim_scaled=True, eta_lam=eta_lam, cal_gamma=0.992, use_cal=True)` 逐比特等价）；
   - `gated_fixed_chow`（移除拉格朗日对偶控制器 `use_dual=False`，保留 16 B Platt 的贪心令牌桶 Chow）；
   - `gated_raw_dual`（移除 16 B Platt `use_cal=False`，在原始 `q_max` 上直接运行对偶控制器）；
   - `gated_unmasked_ent`（关闭键存在性门控 `ent_key_min=0`，复现 E014 全时段第 5 专家行为）；
   - `gated_nocont`（移除 `Quad+RFF12`）；
   - `gated_noent`（移除 `EntitySketch`）；
   - `oracle_full_budgeted`（理论上限：同样受限 `B=25%, D=10`，但自主执行步骤亦免费即时获赠精确 $y_t$）。

---

## 3. 预注册 5 项通过判据（主指标：每步平均代价 Cost，越低越好）

基于 400 步块配对差值 $\Delta\text{Cost} = \text{Cost}(\text{gated\_dual\_abst}) - \text{Cost}(\text{ref})$（**负值有利于候选**，95% CI $z = 1.96$），须同时满足全部 5 项：
- **C0（8 KB 硬帽 + 硬 25% 预算守恒 + 四域全面超越三类下界锚点）**：全部 13 个因果模型每步峰值状态 `≤ 8,192 B`；所有受预算模型实际升级率严格不超过 `max_allowed_abstain_rate(N)`；`gated_dual_abst` 在**全部 4 条流**上平均代价均严格低于 `never_abstain_modrep`、`periodic_25_modrep` 与 `lin_dual_shared`。
- **C1（超越公平升级 `gated_lin_dual`）**：宏-4 配对 $\Delta\text{Cost}$ 95% CI 上界 `< 0`，至少 3 条流点估计 `< 0`，最大单流退化 `≤ +0.003`。
- **C2（模块化并联超越公平升级联合非线性 `nl_dual_shared`）**：宏-4 配对 $\Delta\text{Cost}$ 95% CI 上界 `< 0`，无任意单流退化超过 `+0.005`。
- **C3（4 字节在线拉格朗日对偶控制器超越贪心令牌桶 Chow `gated_fixed_chow`）**：宏-4 配对 $\Delta\text{Cost}$ 95% CI 上界 `< 0`，**且**宏-4 令牌饿死率严格降低（`starved_cand < starved_fixed`）。
- **C4（键存在性门控双非线性模块外科消融）**：相对 `gated_nocont` 的宏-4 与 `covtype` 95% CI 上界均 `< 0`，**且**相对 `gated_noent` 的宏-4 与 `rialto` 95% CI 上界均 `< 0`。

---

## 4. 独立审计与零依赖要求
- 纯 Python 3.12 标准库，零第三方依赖；
- 必须通过 3 部独立审计：(1) `runs.csv`（204 × 14 = `2,856` 行）独立重算 `summary.txt` 逐字节一致；(2) 全量 `81,600 / 81,600` 保留步 `gated_off` 逐比特等价；(3) `python3 -m genesis.e015 --check` 二次只读复现逐字节一致与 `--bench` 单步耗时基准。
