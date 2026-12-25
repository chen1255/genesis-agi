# E016 冻结实验方案：8 KB 四域非对称关键类风险（`5×`）与未知时变 SLA 容量突变（`30% ↔ 10%`）人机协同决策

> **方法论冻结声明**：本方案与 [genesis/protocol16.py](../genesis/protocol16.py) 在任何 E016 模型实现与测试编写之前作为独立提交冻结。全部机制设计与控制律常数均仅基于四域隔离沙盒（`covtype [0:6000)`、`rialto [0:5000)`、`insects [0:6000)`、`gasdrift [0:1910)`）验证，**零触碰任何 DEV 或 TEST 样本**。评测后无论总判定为 PASS 还是 FAIL，均严格按本冻结方案如实归档、永不事后调参。

---

## 1. 科学问题：真实高风险自主系统的两项终极挑战

[E015（DAY 016）](DAY016.md) 在恒定已知 `B = 25%` 预算与均等误判代价下实现了 `5/5 PASS`，但真实高风险部署同时面临两项更严峻的非平稳现实约束：
1. **类别非对称关键风险（`5×` Critical Miss Penalty）**：在有毒气体泄漏（`gasdrift`）、病媒昆虫爆发（`insects`）、珍稀生态监测（`covtype`）与关键视觉地标识别（`rialto`）中，漏判关键类（领域无关定义 $\mathcal{C}_{\text{crit}} = \{0, C-1\}$）造成的代价 **$c_{\text{crit}} = 5.0$** 远高于常规误判 **$c_{\text{routine}} = 1.0$** 与人工复核代价 **$c_{\text{rej}} = 0.25$**。
2. **未知时变人工容量突变（Non-Stationary Unannounced SLA Shifts）**：人工审核席位吞吐不再恒定且**不向智能体通报**——每 `1,600` 步（4 块）在**白班高配额 `B_high = 0.30`** 与**夜班紧缩/故障 `B_low = 0.10`**（3 倍骤降，长期均值 `0.20`）之间切换，叠加 `HUMAN_DELAY = 10` 步审核延迟与 `TOKEN_CAP = 16` 令牌桶硬上限。E015 的固定 `B` 对偶控制器在夜班会遭遇令牌饿死、在白班则白白浪费可用复核配额。

---

## 2. 三项零领域标识第一性原理机制（总峰值 `≤ 7,796 B ≤ 8,192 B`）

1. **Bayes 最小期望风险动作与风险优先升级**：
   给定校准多分类后验 $p(y \mid x)$ 与类惩罚向量 $w_y \in \{1.0, 5.0\}$，自主执行动作 $a$ 的期望风险为 $R(a \mid x) = \sum_{y \ne a} w_y p(y \mid x) = \sum_k w_k p_k - w_a p_a$，因此最优自主动作不再是 $\arg\max_a p_a$，而是：
   $$a_{\text{risk}}^* = \arg\max_a \big(w_a \cdot p(a \mid x)\big)$$
   且仅当期望风险盈余超过影子价格时申请人工复核：**$R(a_{\text{risk}}^* \mid x) > c_{\text{rej}} + \lambda_{\text{eff}, t}$**，自动将稀缺人工名额优先分配给关键类歧义样本而非普通误判。
2. **8 字节精确 1-Bit / 全标签在线多分类温度缩放器（`OnlineTempScaler`）**：
   维护仅 2 个 `float32`（`theta, h_theta`，$\beta = \exp(\theta) \in [0.247, 4.055]$），对混合对数概率 $z_k = \log\operatorname{clip}(q_{\text{mix}}[k])$ 执行全分布校准 $p_k = \operatorname{softmax}(\beta z)_k$：
   - 延迟人工复核返回 $y_t$（使用内置 8 KB 10 槽 `int16` 序列化队列保存的因果 $z_{t-10}$）：执行精确多分类交叉熵牛顿步 $g_\theta = \beta (z_{y_t} - \bar{z}_p)$；
   - 自主执行获得 1-bit 反馈 $r_t = \mathbb{I}[a_t = y_t]$：执行精确伯努利边际对数似然牛顿步 $g_\theta = \frac{r_t - p_{a_t}}{1 - p_{a_t}} \beta (z_{a_t} - \bar{z}_p)$（Fisher 信息截断因子 $\le 10$ 防单步跳变），实现 **100% 步数无选择偏差全分布校准**。
3. **4 字节预算盲临界阻尼 PI 队列长度对偶控制器（Budget-Blind PI Dual）**：
   完全不知晓 $B_t$，仅观测令牌桶物理水位 `tokens_t ∈ [0, 16]` 相对储备目标 $K_{\text{tgt}} = 8.0$ 的归一化误差 $e_t = (K_{\text{tgt}} - \text{tokens}_t) / K_{\text{tgt}} \in [-1, +1]$：
   $$\lambda_{\text{eff}, t} = \max\big(0,\; \lambda_t + k_P \cdot e_t\big), \qquad \lambda_{t+1} = \operatorname{clip}\big(\lambda_t + \eta_I \cdot e_t,\; 0,\; 4.75\big), \quad k_P = 15\,\eta_I$$
   无饿死积分饱和项（避免冷启动过冲）；在白班 `30%` 自动放松影子价格充分利用复核容量，在夜班 `10%` 骤降瞬间自动拉升影子价格并依托 `8` 令牌储备吸收冲击，将饿死率压至接近零。主干沿用 E015 验证成功的 8 KB 维度感知 5 专家 + 尺度不变键存在性门控 `EntitySketch`（`b"GG"` v1）。

---

## 3. 对称 12 配置 DEV 选参网格与 15 模型评估套件

所有 4 个调参家族均严格拥有 **12 个 DEV 配置**（在四域 19,400 DEV 步、相同 `5×` 关键风险与 `30% ↔ 10%` 未知 SLA + `D=10` 下最小化宏-4 代价），公平将同款 Bayes 风险决策 + 8 B 温度缩放 + 4 B PI 队列对偶授予全部线性与联合非线性基线：
1. `never_abstain_argmax`（0% 预算、风险盲下界）
2. `periodic_20_argmax`（20% 被动定期升级、风险盲下界）
3. `lin_risk_pi`（12 配置）：`lr ∈ {0.6, 1.0, 1.4} × gamma ∈ {0.985, 0.995} × eta_i ∈ {0.010, 0.018}`
4. `gated_lin_risk_pi`（12 配置）：`lr_lf ∈ {0.8, 1.2} × gamma_lf ∈ {0.92, 0.96} × eta_i ∈ {0.008, 0.014, 0.020}`
5. `nl_risk_pi_shared` & `nl_risk_pi_per_stream`（12 配置）：`lr ∈ {1.0, 1.3} × lam0 ∈ {1.5, 2.5} × eta_i ∈ {0.008, 0.014, 0.020}`
6. **`gated_risk_pi`（核心候选，单一跨四域配置，12 配置）**：`lr_nl ∈ {1.0, 1.3} × lam0_nl ∈ {1.5, 2.0} × eta_i ∈ {0.008, 0.014, 0.020}`
7. **7 项外科消融 + 1 项预算全标签上限**（继承 `gated_risk_pi` 的 DEV 配置）：
   - `gated_off`（关闭门控，全 81,600 步与 `SingleRiskPI(use_nl=False, lr=1.0, gamma=0.95, lam0=1.0, dim_scaled=True, eta_i=eta_i)` 逐比特等价）；
   - `gated_risk_blind_pi`（风险盲 `argmax p` 与 `1 - p_max` 升级，同 PI 对偶与温度缩放）；
   - `gated_fixed_chow`（贪心 `exp_risk > 0.25`，无对偶控制）；
   - `gated_fixed_b_dual`（E015 固定均值 `B = 0.20` 对偶控制器，`eta_fixed = 3 * eta_i`，同风险决策与温度缩放）；
   - `gated_uncal_risk_pi`（移除 8 B 多分类在线温度缩放）；
   - `gated_nocont`（移除 `Quad+RFF12`）；
   - `gated_noent`（移除键存在性门控 `EntitySketch`）；
   - `oracle_full_risk_pi`（理论上限：同样受限 `30% ↔ 10%` SLA 与 `D=10`，自主执行免费即时获赠精确 $y_t$）。

---

## 4. 预注册 5 项通过判据（主指标：非对称风险平均每步代价 Cost，越低越好）

基于 400 步块配对差值 $\Delta\text{Cost} = \text{Cost}(\text{gated\_risk\_pi}) - \text{Cost}(\text{ref})$（**负值有利于候选**，95% CI $z = 1.96$），须同时满足全部 5 项：
- **C0（8 KB 硬帽 + 动态 SLA 硬守恒 + 四域全面超越三类下界）**：全部 14 个因果模型峰值状态 `≤ 8,192 B`；所有模型实际升级率严格不超过 `max_allowed_abstain_rate(N)`；`gated_risk_pi` 在**全部 4 条流**上代价均严格低于 `never_abstain_argmax`、`periodic_20_argmax` 与 `lin_risk_pi`。
- **C1（模块化多表示超越公平升级 `gated_lin_risk_pi` 与联合非线性 `nl_risk_pi_shared`）**：相对 `gated_lin_risk_pi` 宏-4 上界 `< 0`、`≥ 3/4` 流点估计 `< 0` 且最大单流退化 `≤ +0.015`；**且**相对 `nl_risk_pi_shared` 宏-4 上界 `< 0` 且无单流退化 `> +0.010`。
- **C2（Bayes 非对称风险决策超越风险盲 `gated_risk_blind_pi`）**：宏-4 配对 $\Delta\text{Cost}$ 95% CI 上界 `< 0`，**且**宏-4 关键类漏判率严格降低（`crit_miss_cand < crit_miss_blind`）。
- **C3（4 字节预算盲 PI 队列对偶控制同时超越贪心 `gated_fixed_chow` 与 E015 固定预算对偶 `gated_fixed_b_dual`）**：相对两者的宏-4 配对 $\Delta\text{Cost}$ 95% CI 上界均 `< 0`，**且**宏-4 令牌饿死率严格低于两者。
- **C4（双非线性表示外科消融：`Quad+RFF12` 与键存在性门控 `EntitySketch`）**：相对 `gated_nocont` 的宏-4 与 `covtype` 95% CI 上界均 `< 0`，**且**相对 `gated_noent` 的宏-4 与 `rialto` 95% CI 上界均 `< 0`（同时在报告中如实独立审计 `gated_uncal_risk_pi` 8 B 温度缩放消融）。

---

## 5. 独立审计与零依赖要求
- 纯 Python 3.12 标准库，零第三方依赖；
- 3 部独立审计：(1) `runs.csv`（204 × 15 = `3,060` 行）重算 `summary.txt` 逐字节一致；(2) 全量 `81,600 / 81,600` 保留步 `gated_off` 逐比特等价；(3) `python3 -m genesis.e016 --check` 只读复现逐字节一致与 `--bench` 耗时基准。
