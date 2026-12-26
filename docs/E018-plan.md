# E018 冻结实验方案：8 KB 四域异构多人类专家路由与在线专长发现（Heterogeneous Multi-Human Specialist Learning-to-Defer）

> **方法论冻结声明**：本方案与 [genesis/protocol18.py](../genesis/protocol18.py) 在任何 E018 模型实现与测试编写之前作为独立提交冻结。全部机制设计与控制律常数均仅基于四域隔离沙盒（`covtype [0:6000)`、`rialto [0:5000)`、`insects [0:6000)`、`gasdrift [0:1910)`）验证，**零触碰任何 DEV 或 TEST 样本**。评测后无论总判定为 PASS 还是 FAIL，均严格按本冻结方案如实归档、永不事后调参。

---

## 1. 科学问题：从「是否转交」跃迁至「转交给谁（WHO to defer to）？」

[E017（DAY 018）](DAY018.md) 撤除了完美人类神谕假设，证明仅需 18 B 自验证人类监控器即可在 `η: 2% ↔ 50%` 非平稳单人类下实现连续第三代 `5/5 PASS`。然而真实世界的人机协同团队由**多名具有互补、未知且随轮班演化的专长的人类专家**构成（例如不同科室医生、不同物种/频段生态分析员、不同传感器阵列工程师）：
- **互补按类专长与未通报班次轮换（每 `1,600` 步 = 4 块）**：配置 **`M = 2`** 名可错人类专家（`H0`、`H1`），按领域无关奇偶类划分（偶数类 $k \bmod 2 = 0$ vs 奇数类 $k \bmod 2 = 1$，在四条真实流上天然均衡覆盖频率与 `5×` 关键类）：
  - 在各自专长类别上为专家水平 $\eta_{\text{spec}} = 2\%$（98% 准确）；
  - 在非专长类别上为弱项水平 $\eta_{\text{weak}} = 50\%$（按模型无关确定性 SplitMix64 哈希均匀翻转至其余 $C-1$ 类）；
  - 每 `1,600` 步（4 块）**未通报轮班互换专长**（`H0 ↔ H1` 角色反转）。
- **为何 E017 单标量监控器必然失效**：由于每位专家在全类上的长期全局平均错误率几乎相等（均约为 `~26%`），即使把 E017 冠军公平升级至双席位并分别维护标量 $\hat{\eta}_0, \hat{\eta}_1$（`e017_scalar_humans`），其仍完全无法分辨「哪位专家擅长当前样本的潜在类别」，陷入盲目路由或过度拒交！
- **独立双容量桶与严格因果信息流（`B_0 = 15%, B_1 = 15%`, `D = 10`, `5×` 关键风险）**：
  - 自主执行 $a_t \in \{0, \dots, C-1\}$：命中付 `0.00`，误判付 $w_{y_t} \in \{1.0, 5.0\}$（$\mathcal{C}_{\text{crit}} = \{0, C-1\}$），获 1-bit 物理现实反馈 $r_t = \mathbb{I}[a_t = y_t]$；
  - 转交专家 `m ∈ {0, 1}`：消耗席位 `m` 的 1 枚令牌（`B_m = 15%`, `init=6, cap=12, target=6`），付出复核费 $c_{\text{rev}} = 0.15$ **加上该专家误判的真实风险 $w_{y_t}\cdot\mathbb{I}[\tilde{y}_t \ne y_t]$**，并于 `D = 10` 步后仅返回该专家的含噪标签 $\tilde{y}_t$（永不提供任何干净人类标签）。

---

## 2. 统一多专家噪声信道生成模型与四项第一性原理机制（峰值 `7,974 B ≤ 8,192 B`）

在 E017 的 8 KB 维度感知 5 专家主干 + 8 B `OnlineTempScalerEM` 基础上（二进制状态魔数 `b"GI"` v1，峰值 **`7,974 B`**，余量 `218 B`），引入四项零领域标识第一性原理创新：

1. **自验证联合凹有界 Fisher 多专家能力矩阵监控器（`SpecialistCompetenceMonitor`）**：
   - 仅在自主步物理 1-bit 现实自检通过后（`n_aut ≥ 30` 且 `acc_ema ≥ 0.45`）启动审计，使用温和审计先验 $\beta_{\text{aud}} = \min(0.90, \beta)$ 与残差收缩 `eps_audit = 0.12`；
   - 维护精确 `float32` 的 $M \times C$ 能力矩阵 $(\hat{\eta}_{m,k}, h_{m,k})$，对观测边缘似然 $L(\eta_m) = p_{\text{aud}}[\tilde{y}](1-\eta_{m,\tilde{y}}) + \sum_{k \ne \tilde{y}} p_{\text{aud}}[k]\frac{\eta_{m,k}}{C-1}$ 执行**联合凹按类局部遗忘有界 Fisher 牛顿更新**：
     - 梯度 $g_k = -p_{\text{aud}}[k]/L$（$k = \tilde{y}$）或 $+p_{\text{aud}}[k]/((C-1)L)$（$k \ne \tilde{y}$）；
     - 按责任局部遗忘 $\gamma_{\text{loc},k} = 1 - (1 - 0.78)p_{\text{aud}}[k]$（未涉及类别零灾忘），期望 Fisher 曲率封顶 $g_{2,k} = p_{\text{aud}}[k]\min\big(2.5,\; [\max(0.05,\hat{\eta}_{m,k}(1-\hat{\eta}_{m,k}))]^{-1}\big)$，$h_{m,k} \leftarrow \min(4.5,\; \gamma_{\text{loc},k} h_{m,k} + g_{2,k})$，$\Delta\hat{\eta}_{m,k} = \operatorname{clip}\big(g_k / (h_{m,k} + 1.0),\; -0.22,\; +0.22\big)$；
   - **仅精度空闲松弛 + LCB 乐观重探（零额外探测超参）**：非转交步仅衰减精度 $h_{m,k} \leftarrow 0.996\,h_{m,k}$（不破坏已学均值 $\hat{\eta}_{m,k}$），路由决策使用下置信界乐观误差率：
     $$\hat{\eta}_{m,k}^{\text{route}} = \max\!\left(0.01,\; \hat{\eta}_{m,k} - \frac{0.18}{\sqrt{h_{m,k} + 0.5}}\right)$$
     当未通报轮班互换令原专家失准时，久未访问的另一专家因 $h_{m,k}$ 自然衰减、LCB 下降而自动获得重探机会，快速发现新专长归属！
2. **Bayes 联合多专家最优路由与双 4 B 预算盲 PI 队列对偶控制**：
   - 计算自主风险 $R_{\text{auto}}(x) = \bar{w}(x) - w_{a^*}p_{a^*}$ 与每位专家按类风险加权期望代价 $R_m(x) = c_{\text{rev}} + \sum_{k=0}^{C-1} w_k p_k \hat{\eta}_{m,k}^{\text{route}}$；
   - 各席位独立维护 4 B 预算盲 PI 队列影子价格 $\lambda_{\text{eff},m} = \max(0,\; \lambda_m + 15\eta_I (6.0 - \text{tokens}_m)/6.0)$，取盈余 $\Delta_m(x) = R_{\text{auto}}(x) - R_m(x) - \lambda_{\text{eff},m}$ 最高且 $\Delta_m > 0, \text{tokens}_m \ge 1$ 之席位转交，否则自主执行 $a^*$。
3. **置信收缩按专家条件噪声信道 EM 抗投毒**：
   - 以置信收缩误差向量 $\hat{\eta}_{m,k}^{\text{em}} = \hat{\eta}_{m,k}\cdot\frac{h_{m,k}}{h_{m,k} + 0.80}$ 计算精确按类条件后验 $q_k \propto p_k[(1-\hat{\eta}_{m,k}^{\text{em}})\mathbb{I}[k=\tilde{y}] + \frac{\hat{\eta}_{m,k}^{\text{em}}}{C-1}\mathbb{I}[k \ne \tilde{y}]]$，统一驱动全部 5 专家软目标牛顿步、Fixed-Share 精确噪声边缘似然、PosOnly `EntitySketch`（$q_{\tilde{y}} \ge 0.35$ 准入）与 8 B `OnlineTempScalerEM`。
4. **惰性零 ULP 键存在性门控（根除 E017 浮点末位分叉）**：
   - 实体专家权重初始化为 `0.0`（其余 4 专家各 `0.25`），仅在首次观测到 `len(keys) >= max(4, d // 2)` 时惰性激活至 `0.20`（其余 4 专家乘 `0.80`），保证纯连续浮点域（`insects`、`gasdrift`）与 `gated_noent` 执行**逐比特精确相同**的 IEEE-754 算术（`+0.00000000` 零稀释税）。

---

## 3. 对称 12 配置 DEV 选参网格与 18 模型评估套件

全部 4 个调参家族严格拥有 **12 个 DEV 配置**（四域 19,400 DEV 步，在完全相同的 `M = 2` 互补轮换专家、`B_m = 15%`、`D = 10`、`5×` 关键风险下最小化宏-4 总代价），公平将完整 `SpecialistCompetenceMonitor` + 双 PI 对偶 + Bayes 多专家路由 + 按类 EM 授予全部线性与联合非线性基线：
1. `never_abstain_argmax`（0% 预算、风险盲下界）
2. `periodic_30_rr`（30% 联合被动轮询 `H0/H1` 各 15% 下界）
3. `lin_multi_l2d_pi`（12 配置）：`lr ∈ {0.6, 1.0, 1.4} × gamma ∈ {0.985, 0.995} × eta_i ∈ {0.010, 0.018}`
4. `gated_lin_multi_l2d`（12 配置）：`lr_lin ∈ {0.8, 1.2} × gamma_lf ∈ {0.92, 0.96} × eta_i ∈ {0.008, 0.014, 0.020}`
5. `nl_multi_l2d_shared` & `nl_multi_l2d_per_stream`（12 配置）：`lr ∈ {1.0, 1.3} × lam0 ∈ {1.5, 2.5} × eta_i ∈ {0.008, 0.014, 0.020}`
6. **`gated_multi_l2d_pi`（核心候选，单一跨四域配置，12 配置）**：`lr_nl ∈ {1.0, 1.3} × lam0_nl ∈ {1.5, 2.0} × eta_i ∈ {0.008, 0.014, 0.020}`
7. **10 项外科消融 + 1 项作弊专长上限**（继承 `gated_multi_l2d_pi` 的 DEV 配置）：
   - `gated_off`（关闭门控，全 81,600 步与 `SingleMultiL2D(use_nl=False, lr=1.0, gamma=0.95, lam0=1.0, dim_scaled=True, eta_i=eta_i)` 逐比特等价）；
   - `e016_naive_humans`（E016 5/5 PASS 冠军：盲信双人类均永不错 $\hat{\eta}_{m,k} \equiv 0$）；
   - `e017_scalar_humans`（**E017 5/5 PASS 冠军公平升级至双席位**：按专家维护标量 $\hat{\eta}_m$ 而非按类能力矩阵）；
   - `gated_static_comp`（真静态不遗忘能力矩阵：`gamma=1.0, h_max=∞, idle_h_decay=1.0, lcb_c=0.0`）；
   - `gated_no_lcb`（移除 LCB 乐观重探：`lcb_c = 0.0`）；
   - `gated_defer_only`（仅按类专长路由，关闭按类 EM 抗投毒）；
   - `gated_denoise_only`（仅按类 EM 抗投毒，路由关闭按类专长认知）；
   - `gated_fixed_chow`（移除双 4 B PI 队列对偶：$\lambda_0 = \lambda_1 \equiv 0$）；
   - `gated_nocont`（移除 `Quad+RFF12`）；
   - `gated_noent`（移除键存在性门控 `EntitySketch`）；
   - `oracle_specialist_router`（作弊理论上限：每步预知真实 $\eta_{m,k}(t)$，但同样受限 `B_m = 15%`、`D = 10`、含噪标签与 `5×` 关键风险）。

---

## 4. 预注册 5 项通过判据（主指标：多专家联合总代价 Cost，越低越好）

基于 400 步块配对差值 $\Delta\text{Cost} = \text{Cost}(\text{gated\_multi\_l2d\_pi}) - \text{Cost}(\text{ref})$（**负值有利于候选**，95% CI $z = 1.96$），须同时满足全部 5 项：
- **C0（8 KB 硬帽 + 双席位 15% 硬守恒 + 四域全胜三下界）**：全部 17 个因果模型峰值状态 `≤ 8,192 B`；所有模型在 `H0` 与 `H1` 两席位上均严守 `max_allowed_per_human_rate(N)`；`gated_multi_l2d_pi` 在**全部 4 条流**上代价严格低于 `never_abstain_argmax`、`periodic_30_rr` 与 `lin_multi_l2d_pi`。
- **C1（模块化多表示超越公平升级 `gated_lin_multi_l2d` 与联合非线性 `nl_multi_l2d_shared`）**：相对 `gated_lin_multi_l2d` 宏-4 上界 `< 0`、`≥ 3/4` 流点估计 `< 0` 且最大单流退化 `≤ +0.015`；**且**相对 `nl_multi_l2d_shared` 宏-4 上界 `< 0` 且无单流退化 `> +0.010`。
- **C2（异构多专家专长发现四重突破：碾压 E016、碾压 E017 标量冠军，且路由与 EM 双机制独立显著）**：
  - 相对 `e016_naive_humans` 宏-4 上界 `< 0` 且 `≥ 3/4` 流点估计 `< 0`；
  - 相对 `e017_scalar_humans` 宏-4 上界 `< 0` 且 `≥ 3/4` 流点估计 `< 0`（核心证明：按类能力矩阵击败标量监控！）；
  - **且**同时显著击败 `gated_defer_only`（M4 上界 `< 0`，证明按类条件 EM 抗投毒独立显著）与 `gated_denoise_only`（M4 上界 `< 0`，证明 Bayes 专长路由独立显著）。
- **C3（非平稳轮班追踪 + 双席位 PI 队列控制 + 专长精准路由率）**：
  - 相对真静态不遗忘 `gated_static_comp` 宏-4 上界 `< 0`；
  - 相对贪心 `gated_fixed_chow` 宏-4 上界 `< 0` 且饿死率严格更低；
  - 零干净标签下班次后半段能力矩阵分离 `macro4_late_eta_weak - macro4_late_eta_spec >= 0.15`，且专长精准路由率较 `e017_scalar_humans` 净增 `≥ +5.0 pp`（并独立如实审计 `gated_no_lcb` 消融）。
- **C4（双非线性表示外科消融：`Quad+RFF12` 与惰性零 ULP `EntitySketch`）**：相对 `gated_nocont` 的宏-4 与 `covtype` 95% CI 上界均 `< 0`，**且**相对 `gated_noent` 的宏-4 与 `rialto` 95% CI 上界均 `< 0`。

---

## 5. 独立审计与零依赖要求
- 纯 Python 3.12 标准库，零第三方依赖；
- 3 部独立审计：(1) `runs.csv`（204 × 18 = `3,672` 行）重算 `summary.txt`（严格检查数值与判定一致）；(2) 全量 `81,600 / 81,600` 保留步 `gated_off` 逐比特等价；(3) `python3 -m genesis.e018 --check` 只读复现逐字节一致与 solo `--bench` 耗时基准。
