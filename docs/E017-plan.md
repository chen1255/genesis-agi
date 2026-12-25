# E017 冻结实验方案：8 KB 四域非平稳易错人类审查员在线 Learning-to-Defer 与防投毒 EM（`η: 2% ↔ 50%`）

> **方法论冻结声明**：本方案与 [genesis/protocol17.py](../genesis/protocol17.py) 在任何 E017 模型实现与测试编写之前作为独立提交冻结。全部机制设计与控制律常数均仅基于四域隔离沙盒（`covtype [0:6000)`、`rialto [0:5000)`、`insects [0:6000)`、`gasdrift [0:1910)`）验证，**零触碰任何 DEV 或 TEST 样本**。评测后无论总判定为 PASS 还是 FAIL，均严格按本冻结方案如实归档、永不事后调参。

---

## 1. 科学问题：解除 E014–E016 最后一项理想化假设（人类审查员永不出错）

[E014](DAY015.md)–[E016](DAY017.md) 依次解除了无限人工、零延迟、对称风险与恒定 SLA 假设，在四域 81,600 步上连续两代取得 `5/5 PASS`，但仍共同保留了一项核心理想化假设：**人类专家 100% 永不犯错（$\eta_t \equiv 0$）**。在真实 24 小时值守的工业、生态、视觉与化学监控系统中，人类审查员既会犯错、其可靠性亦随班次剧烈波动：
- **非平稳易错人类噪声信道（未通报，每 `1,600` 步切换）**：
  - **专家班次（Expert Shift）**：误判率 $\eta_{\text{exp}} = 2\%$（98% 准确）；
  - **疲劳/新手/受损班次（Fatigued Shift）**：误判率飙升至 $\eta_{\text{fat}} = 50\%$（按模型无关的确定性 SplitMix64 哈希均匀翻转至其余 $C-1$ 个错误类别）。
- **真实人机协同代价与严格因果信息流（`B = 25%`, `D = 10`, `5×` 关键风险）**：
  - 自主执行 $a_t$：命中付 `0.00`，误判付 $w_{y_t} \in \{1.0, 5.0\}$（$\mathcal{C}_{\text{crit}} = \{0, C-1\}$），并从物理现实获得精确 1-bit 反馈 $r_t = \mathbb{I}[a_t = y_t]$；
  - 移交人类 `ABSTAIN`：付出人工复核开销 $c_{\text{rev}} = 0.15$ **加上人类自身误判的真实后果 $w_{y_t} \cdot \mathbb{I}[\tilde{y}_t \ne y_t]$**，并在 `D = 10` 步后仅收到**含噪人类标签 $\tilde{y}_t$**（永不揭示干净 $y_t$）。
- **E016 冠军的双重崩塌**：盲信人类零错率的 E016 冠军（`e016_naive_human`）在疲劳班次下既会继续把自身胜率更高的样本交给 50% 错率的人类（在关键类上制造 `5×` 灾难），又会用 50% 受损标签直接投毒全部 5 个专家、`EntitySketch` 与温度缩放器。

---

## 2. 统一贝叶斯噪声信道生成模型与三项第一性原理机制（总峰值 `≤ 7,810 B ≤ 8,192 B`）

在 E016 的 8 KB 维度感知 5 专家 + 键存在性门控 `EntitySketch` + 8 B `OnlineTempScaler` + 4 B 临界阻尼 PI 队列对偶控制器基础上，仅新增 **18 字节**状态（`b"GH"` v1），将全部模块统一于单一噪声信道生成模型 $x_t \to p(y_t \mid x_t) \xrightarrow{T(\tilde{y}_t \mid y_t; \eta_t)} \tilde{y}_t$：

1. **18 字节自验证人类可靠性在线监控器（`SelfVerifiedHumanMonitor`）**：
   - **现实自验证审计门槛（根除冷启动不信任螺旋）**：仅靠自主步骤上来自物理现实的精确 1-bit 命中率 `acc_ema` 验证自身胜任后（`n_aut ≥ 30` 且 `acc_ema ≥ 0.45`）才启用人类审计；对保存的因果对数概率采用温和审计温度 $\beta_{\text{audit}} = \min(1.0, \beta)$（过自信时软化、绝不过度锐化边界）与残差惊讶收缩 $p_{\text{aud}} = (1 - 0.08) p + 0.08/C$；
   - **零干净标签精确 MLE 折扣牛顿追踪**：利用严格凹对数似然 $L(\eta) = (1-\eta)p_{\text{aud}}[\tilde{y}] + \frac{\eta}{C-1}(1 - p_{\text{aud}}[\tilde{y}])$，以 $\gamma = 0.88, h_0 = 2.0, |\Delta\eta| \le 0.12$ 在无需任何干净标签下约 15–25 次复核内精准追踪 `2% ↔ 50%` 班次切换；
   - **派发重置单次低代价恢复探针**：当高 $\hat{\eta}_t > 0.18$ 长期抑制移交达 `35` 步且令牌充裕（`tokens ≥ 4`）时，在低风险常规自信样本（$\bar{w} < 1.6, p_{a^*} \ge 0.70$）派发**单次**校验探针（派发即清零计数器，杜绝 `D=10` 飞行中连发），及时察觉专家班次回归。
2. **精确 Bayes 易错人类移交决策律（Online Learning-to-Defer）**：
   比较自主期望风险 $R_{\text{auto}}(x) = \bar{w}(x) - w_{a^*}p_{a^*}$ 与易错人类期望风险 $R_{\text{hum}}(x; \hat{\eta}_t) = c_{\text{rev}} + \hat{\eta}_t \bar{w}(x)$，仅当净移交收益超过 PI 队列影子价格时才移交人类：
   $$\Delta_{\text{defer}}(x; \hat{\eta}_t) = (1 - \hat{\eta}_t)\bar{w}(x) - w_{a^*}p_{a^*} - c_{\text{rev}} > \lambda_{\text{eff}, t}$$
   当人类陷入 50% 疲劳且智能体自身更可靠时，系统自动拒绝移交、稳握控制权。
3. **精确前向噪声信道 EM 防投毒更新（零额外内存）**：
   对延迟到达的含噪人类标签 $\tilde{y}_t$，计算精确贝叶斯干净后验分布 $q_k \propto p_k \big[(1-\hat{\eta}_t)\mathbb{I}[k=\tilde{y}] + \frac{\hat{\eta}_t}{C-1}\mathbb{I}[k \ne \tilde{y}]\big]$，统一驱动：
   - 全部 5 个 Softmax 专家的软目标牛顿梯度 `q_k - p_k`；
   - Fixed-Share 门控的精确边缘似然 $L_e = (1-\hat{\eta}_t)q_e[\tilde{y}] + \frac{\hat{\eta}_t}{C-1}(1-q_e[\tilde{y}])$；
   - `EntitySketch` 的干净后验门槛（仅当 $q_{\tilde{y}} \ge 0.50$ 时写入正计数桶）；
   - 8 B `OnlineTempScaler` 的 EM 温度梯度 $\beta \sum_k (q_k^{\text{saved}} - p_k^{\text{saved}}) z_k$。

---

## 3. 对称 12 配置 DEV 选参网格与 17 模型评估套件

全部 4 个调参家族均严格拥有 **12 个 DEV 配置**（四域 19,400 DEV 步、相同 `2% ↔ 50%` 易错人类、`5×` 关键风险、`B = 25%`、`D = 10` 下最小化宏-4 总代价），公平将同款 18 B 人类监控器 + Bayes L2D + EM 防投毒 + 8 B 温缩 + 4 B PI 对偶授予全部线性与联合非线性基线：
1. `never_abstain_argmax`（0% 预算、风险盲下界）
2. `periodic_25_argmax`（25% 被动盲移交下界）
3. `lin_l2d_pi`（12 配置）：`lr ∈ {0.6, 1.0, 1.4} × gamma ∈ {0.985, 0.995} × eta_i ∈ {0.010, 0.018}`
4. `gated_lin_l2d_pi`（12 配置）：`lr_lin ∈ {0.8, 1.2} × gamma_lf ∈ {0.92, 0.96} × eta_i ∈ {0.008, 0.014, 0.020}`
5. `nl_l2d_shared` & `nl_l2d_per_stream`（12 配置）：`lr ∈ {1.0, 1.3} × lam0 ∈ {1.5, 2.5} × eta_i ∈ {0.008, 0.014, 0.020}`
6. **`gated_l2d_pi`（核心候选，单一跨四域配置，12 配置）**：`lr_nl ∈ {1.0, 1.3} × lam0_nl ∈ {1.5, 2.0} × eta_i ∈ {0.008, 0.014, 0.020}`
7. **9 项外科消融 + 1 项无错人类理论上限**（继承 `gated_l2d_pi` 的 DEV 配置）：
   - `gated_off`（关闭门控，全 81,600 步与 `SingleL2D(use_nl=False, lr=1.0, gamma=0.95, lam0=1.0, dim_scaled=True, eta_i=eta_i)` 逐比特等价）；
   - `e016_naive_human`（E016 5/5 PASS 冠军，盲信人类 $\hat{\eta} \equiv 0$，既不做易错移交亦不做 EM 防投毒）；
   - `gated_defer_only`（仅启用 Bayes 易错移交，关闭 EM 防投毒）；
   - `gated_denoise_only`（仅启用 EM 防投毒，移交规则仍假定 $\hat{\eta} \equiv 0$）；
   - `gated_fixed_eta`（静态均值 Oracle 消融：偷知真实长期均值 $\bar{\eta} = 0.26$，关闭在线监控器追踪）；
   - `gated_fixed_chow`（贪心 `defer_gain > 0`，关闭 4 B PI 队列对偶）；
   - `gated_uncal_l2d`（移除 8 B EM 在线温度缩放）；
   - `gated_nocont`（移除 `Quad+RFF12`）；
   - `gated_noent`（移除键存在性门控 `EntitySketch`）；
   - `oracle_clean_human`（理论上限：人类 100% 无错 $\eta \equiv 0$，同样受限 `B = 25%`、`D = 10` 与 `5×` 关键风险）。

---

## 4. 预注册 5 项通过判据（主指标：含人类误差真实总代价 Cost，越低越好）

基于 400 步块配对差值 $\Delta\text{Cost} = \text{Cost}(\text{gated\_l2d\_pi}) - \text{Cost}(\text{ref})$（**负值有利于候选**，95% CI $z = 1.96$），须同时满足全部 5 项：
- **C0（8 KB 硬帽 + 25% 预算硬守恒 + 四域全胜三下界）**：全部 16 个因果模型峰值状态 `≤ 8,192 B`；所有模型升级率严格 `≤ max_allowed_abstain_rate(N)`；`gated_l2d_pi` 在**全部 4 条流**上代价严格低于 `never_abstain_argmax`、`periodic_25_argmax` 与 `lin_l2d_pi`。
- **C1（模块化多表示超越公平升级 `gated_lin_l2d_pi` 与联合非线性 `nl_l2d_shared`）**：相对 `gated_lin_l2d_pi` 宏-4 上界 `< 0`、`≥ 3/4` 流点估计 `< 0` 且最大单流退化 `≤ +0.015`；**且**相对 `nl_l2d_shared` 宏-4 上界 `< 0` 且无单流退化 `> +0.010`。
- **C2（易错人类 L2D 与 EM 防投毒双重核心突破）**：相对 E016 冠军 `e016_naive_human` 宏-4 上界 `< 0` 且 `≥ 3/4` 流点估计 `< 0`；**且**同时显著击败两项半消融——`gated_defer_only`（M4 上界 `< 0`，证明 EM 防投毒独立显著）与 `gated_denoise_only`（M4 上界 `< 0`，证明 Bayes 易错移交独立显著）。
- **C3（在线非平稳人类监控追踪与 4 B PI 队列控制）**：相对贪心 `gated_fixed_chow` 宏-4 上界 `< 0` 且饿死率严格更低；**且** 18 B 在线监控器零干净标签实现真实班次分离 `macro4_eta_fat - macro4_eta_exp >= 0.20`、疲劳班次自动压降移交率 `macro4_ab_fat < macro4_ab_exp`，并在宏-4 总代价上优于偷知长期均值的 `gated_fixed_eta`（`dCost < 0`，并如实报告完整 95% CI）。
- **C4（双非线性表示外科消融：`Quad+RFF12` 与键存在性门控 `EntitySketch`）**：相对 `gated_nocont` 的宏-4 与 `covtype` 95% CI 上界均 `< 0`，**且**相对 `gated_noent` 的宏-4 与 `rialto` 95% CI 上界均 `< 0`（并如实独立审计 `gated_uncal_l2d` 8 B EM 温度缩放消融）。

---

## 5. 独立审计与零依赖要求
- 纯 Python 3.12 标准库，零第三方依赖；
- 3 部独立审计：(1) `runs.csv`（204 × 17 = `3,468` 行）重算 `summary.txt` 逐字节一致；(2) 全量 `81,600 / 81,600` 保留步 `gated_off` 逐比特等价；(3) `python3 -m genesis.e017 --check` 只读复现逐字节一致与 `--bench` 耗时基准。
