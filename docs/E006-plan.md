# E006 冻结实验方案：非合成现实流式基准出口

> **状态**：冻结（本文件与 `genesis/protocol6.py`、`data/e006/` 先于任何 E006 模型与实验实现代码独立提交）。
> **隔离纪律**：方案定型仅基于各数据流最前端的隔离沙盒分片（`elec[0:5760)` 与 `weather[0:3159)`），严禁触碰 DEV 与 TEST 分片。正式评测在 DEV 一次性选参、在 HELD-OUT TEST 一次性评测，无论 `PASS` 或 `FAIL` 如实归档。

---

## 1. 研究问题

E001–E005b 在合成可控环境中验证了多时间尺度遗忘、情景技能库、影子缓冲与门控机制的价值与边界。E006 脱离纯合成序列，检验同一套**慢/快多时间尺度 + 情景技能库 + 校准惊讶 CUSUM 影子重置 + Fixed-Share 贝叶斯门控**在**真实非平稳分布漂移、非独立时间噪声、强特征相关性与未知漂移速度**下的表现：

1. 当两个真实流具有截然不同的漂移速度与信噪比时（高频突变/日内均值漂移的电力市场 `elec` vs 低信噪比、跨季节与跨年代漂移的 50 年气象记录 `weather`），**单一统一配置**的门控模型能否在 `512 B` 严格可恢复二进制状态上限内，同时显著优于跨流共享调参的强简单单时间尺度基线（`online_linear_shared`）？
2. 该单一统一配置的门控模型，能否在宏平均对数损失上追平甚至优于享有“按数据流单独调参”不对称优势的 `online_linear_per_stream`？
3. 在无人工 `revisit` 标签的真实世界流中，`K = 4` 情景技能库相对关闭技能库消融（`gated_nosk`，`K = 0`）是否仍带来统计显著的真实收益？

---

## 2. 固定公开数据与严格时间切分（零泄露）

数据固化于 `data/e006/`，由纯标准库 `gzip` + `csv` + `hashlib` 加载并在加载前强制校验 `.csv.gz` 与解压后原始 CSV 的双 SHA-256：

| 数据流 | 来源与特征 | 总步数 | SANDBOX（仅探索） | DEV（仅 `select()`） | HELD-OUT TEST（一次性） | 评估分块 |
|---|---|---:|---:|---:|---:|---|
| `elec` | 澳洲 NSW 电力市场（Harries 1999），6 维连续特征，二分类 `UP/DOWN` | `45,312` | `[0, 5760)`（15 块） | `[5760, 11520)`（15 块） | `[11520, 45312)`（`33,792` 步） | `88` × `384` 步（8 天/块） |
| `weather` | 美国 NOAA Offutt AFB 1949–1999 降雨（Elwell & Polikar 2011），8 维原始物理气象特征 | `18,159` | `[0, 3159)` | `[3159, 6159)`（15 块） | `[6159, 18159)`（`12,000` 步） | `60` × `200` 步（200 天/块） |

**因果与隔离规则**：
- **冷启动隔离**：所有模型在 DEV 起点与 TEST 起点均全新初始化，严禁跨分片携带任何状态。
- **逐前预测（Prequential Test-Then-Train）**：第 $t$ 步先以只读 `predict_proba(x_t)` 产出预测概率 $\hat{p}_t \in [10^{-6}, 1-10^{-6}]$ 并记录得分，再调用 `observe(x_t, y_t)` 更新模型与因果标准化器。
- **分块配对置信区间**：为消除真实时间序列自相关导致的逐点标准误低估，所有配对差值、95% CI（$z = 1.96$）与胜/平/负（`W/T/L`）均在连续无重叠评估块上计算（`elec` 88 块，`weather` 60 块）。
- **关于 `elec` 已知特性的预先披露**：上游 Harries (1999) 归档已对特征做过全局 `[0,1]` 缩放，且存在约 84% 滞后一阶标签自相关（Zliobaite 2013）及前期维多利亚互联特征恒定后突然激活的结构漂移。本协议不隐瞒上述特性，强制纳入因果 Markov-1 `persistence` 下界并在所有上下文模型内部执行严格因果在线标准化；特征向量仅使用当步特征 $x_t$（不含人工构造的滞后标签特征），保持与标准流式分类文献一致。

---

## 3. 精确模型定义与状态编解码

### 3.1 严格因果在线标准化器（`CausalNormalizer`）
特征维度 $D = 1 + d_{\text{raw}}$（`elec` 为 7，`weather` 为 9），$\phi_t = [1, z_{t,0}, \dots, z_{t,d_{\text{raw}}-1}]$：
- 当 $n_{\text{seen}} = 0$ 时，$z_{t,j} = 0$。
- 当 $n_{\text{seen}} \ge 1$ 时，若 $|x_{t,j} - \mu_j| \le 10^{-12}$ 则 $z_{t,j} = 0$，否则 $z_{t,j} = \mathrm{clip}\!\left(\frac{x_{t,j} - \mu_j}{\sqrt{v_j + 10^{-6}}}, -4, 4\right)$。
- 仅在 `observe(x_t, y_t)` 末尾更新：首步置 $\mu_j = x_{t,j}, v_j = 10^{-4}$；此后 $a_t = \max(0.005, 1/(n_{\text{seen}}+1))$，$\delta_j = x_{t,j}-\mu_j$，$\mu_j \leftarrow \mu_j + a_t \delta_j$，$v_j \leftarrow (1 - a_t)(v_j + a_t \delta_j^2)$，$n_{\text{seen}} \leftarrow n_{\text{seen}} + 1$。

### 3.2 折扣曲率对角在线牛顿逻辑回归（`DiagNewtonOnline`）
强简单基线不采用会引入零向收缩偏差的朴素权重衰减，而是对每个坐标的 Fisher 曲率 $h_i$ 做指数遗忘（与 E003–E005 的有效证据折扣完全同构）：
- 预测：$p_t = \sigma(w^\top \phi_t)$（logit 截断于 $[-35, 35]$，输出截断于 $[10^{-6}, 1-10^{-6}]$）；分类平票规则 $\hat{y}_t = \mathbb{I}[p_t \ge 0.5]$。
- 更新（$\lambda = 1.0$，$w_{\text{clip}} = 10.0$，$\rho(\gamma) = 1 - 0.002(1 - \gamma)$）：
  $$h_i \leftarrow \gamma h_i + p_t(1 - p_t)\phi_{t,i}^2, \qquad w_i \leftarrow \mathrm{clip}\!\left(\rho(\gamma) w_i + \frac{\eta (y_t - p_t)\phi_{t,i}}{h_i + \lambda},\, -10,\, 10\right)$$

### 3.3 核心候选：`GatedStream`（慢/快 + $K=4$ 情景技能库 + 校准惊讶 CUSUM 影子重置 + Fixed-Share 门控）
- **专家集合**：快专家 `(w_fast, h_fast)` 使用 `(lr_fast, gamma_fast)`；慢专家 `(w_slow, h_slow)` 使用 `(lr_slow=0.5, gamma_slow)`；情景技能库存储最多 $K=4$ 个冻结权重向量 `skills[0..m-1]` 及其最近活跃步号 `skill_recency`。
- **预测**：
  - 当 `gate_enabled = False`（`gated_off` 消融）时，直接输出快专家概率 $p_{\text{fast}}$，跳过一切慢专家/技能库/门控/影子逻辑，与 `DiagNewtonOnline(lr_fast, gamma_fast)` **逐比特完全等价**。
  - 当 `gate_enabled = True` 时，输出 Fixed-Share 贝叶斯混合概率 $\hat{p}_t = \pi_0 p_{\text{fast}} + \pi_1 p_{\text{slow}} + \sum_{k=0}^{m-1} \pi_{2+k} p_{\text{skill},k}$。
- **Fixed-Share 贝叶斯门控更新**（精确 1-exp-concave 对数损失混合 $\eta_{\text{mix}} = 1.0$，共享切换率 $\alpha_{\text{share}}$）：
  $$\tilde{\pi}_c \propto \pi_c \exp(-\ell_c(y_t)), \qquad \pi_c' = (1 - \alpha_{\text{share}})\tilde{\pi}_c + \frac{\alpha_{\text{share}}}{M}$$
  若某技能 $k$ 更新后权重 $\pi_{2+k}' > 0.25$，刷新其 `skill_recency[k] = step_count`。
- **尺度无关校准惊讶 CUSUM 与影子重置**：
  - 对集成预测 $\hat{p}_t$ 计算精确条件熵 $H(\hat{p}_t)$ 与条件方差 $V(\hat{p}_t) = \hat{p}_t(1-\hat{p}_t)\left(\ln\frac{\hat{p}_t}{1-\hat{p}_t}\right)^2$，定义零均值标准化惊讶：
    $$z_t = \frac{\ell(\hat{p}_t, y_t) - H(\hat{p}_t)}{\sqrt{V(\hat{p}_t) + 0.25}}, \qquad C_t = \max(0,\, C_{t-1} + z_t - 0.35)$$
  - 当 $C_t \ge 5.0$ 且影子未激活时，激活影子缓冲 `w_shadow = w_slow[:]`, `h_shadow = 0`（以 `(lr_fast, shadow_gamma=0.78)` 独立学习新样本），累积带负漂移安全边际的影子对数似然比 $S_t = \max(0, S_{t-1} + \ell_{\text{fast}} - \ell_{\text{shadow}} - 0.02)$。
  - 当影子观测满 `16` 步且 $S_t \ge 3.5$ 时，若距离上次归档满 `64` 步且快专家权重 $\pi_0 \ge 0.30$ 则先将 `w_fast` 归档进技能库，再将影子晋升覆盖 `(w_fast, h_fast)` 并复位 CUSUM/影子；若超过 `64` 步仍未达标则撤除影子并复位 CUSUM。
- **情景技能库归档与 LRU+活跃保护淘汰**：
  - 每 `192` 步将当前后验共识权重 $\bar{w}_t = \sum_c \pi_c w_c$ 尝试归档：若与最近已有技能欧氏距离 $< 1.0$，则以 `0.5/0.5` 滑动刷新并更新时间戳；否则未满 $K=4$ 时追加并分配初始共享权重 $\alpha_{\text{share}}/(2+m)$（其余权重等比缩放）；已满时保护当前权重最高的技能，淘汰其余技能中 `(weight, recency)` 最小者。

### 3.4 统一 512 字节可恢复二进制状态格式
每步强制校验 `len(dump_state()) <= 512`：
- 魔数 `b"G6"` + 版本 `1` + flags + `d_raw` + `n_skills` + `n_seen` + `step_count` + `steps_since_archive` + `shadow_n`（`14 B`），随后以 IEEE-754 little-endian `float32` 打包标准化器 `mu/var` 与各活跃向量及门控标量。
- 峰值字节数：`elec`（$d_{\text{raw}}=6, D=7, K=4$）`394 B <= 512 B`；`weather`（$d_{\text{raw}}=8, D=9, K=4$）`490 B <= 512 B`；`gated_off` / `online_linear` 仅 `122 B / 154 B`。
- `restore_state` 强制校验魔数、版本、精确长度、所有浮点 `math.isfinite`、方差/曲率非负、权重单纯形合法性（非负且和为 `1`）及 `n_skills <= max_skills`。

---

## 4. 三锚点对照与对称 DEV 选参规则

共 11 个模型，所有在线模型使用完全相同的因果输入流与 512 B 状态上限：
1. **下界锚点**：`majority`（累积拉普拉斯多数类）、`persistence`（因果拉普拉斯 Markov-1 $P(y_t=1 \mid y_{t-1})$）、`nocontext`（无特征折扣 Beta-Bernoulli，$\gamma=0.92$）。
2. **强简单基线**：
   - `static_linear`：`DiagNewtonOnline(lr=1.0, gamma=1.0)`（无遗忘）。
   - `online_linear_shared`：在 24 组网格 `lr ∈ {0.5, 1.0, 1.5}` × `gamma ∈ {0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.995, 1.0}` 中，选出最小化 DEV 宏平均对数损失 $\frac{1}{2}(\mathrm{LL}_{\text{elec}}^{\text{DEV}} + \mathrm{LL}_{\text{weather}}^{\text{DEV}})$ 的**单一跨流共享配置**（平票优先小 `lr`、大 `gamma`）。
   - `online_linear_per_stream`：在同一 24 组网格中，分别在 `elec` DEV 与 `weather` DEV 上各自独立选出最优配置（赋予单时间尺度基线额外领域先验优势的严苛参照）。
3. **核心候选与消融**：
   - `gated_stream`：在**同等 24 组网格** `lr_fast ∈ {1.0, 1.5}` × `gamma_fast ∈ {0.78, 0.84}` × `gamma_slow ∈ {0.985, 0.995}` × `alpha_share ∈ {0.002, 0.005, 0.01}` 中，选出最小化 DEV 宏平均对数损失的**单一跨流统一配置**（平票优先小 `alpha_share`、大 `gamma_slow`、大 `gamma_fast`、小 `lr_fast`）。
   - `gated_nosk`：与 `gated_stream` 完全同参，仅设 `max_skills = 0`。
   - `gated_off`：与 `gated_stream` 完全同参，仅设 `gate_enabled = False`（审计强制核对全 TEST 45,792 步与 `DiagNewtonOnline(lr_fast, gamma_fast)` 逐比特一致）。
4. **理论上限锚点（Oracle）**：
   - `oracle_static`：在完整 TEST 分片的因果标准化特征上事后拟合全局 L2 逻辑回归（$\lambda_2 = 2.0$，30 步 IRLS）。
   - `oracle_block`：在 TEST 每个评估分块内部事后独立拟合分块 L2 逻辑回归（$\lambda_2 = 1.0$，30 步 IRLS）。（注：若流内漂移速度快于单块长度，在线快遗忘模型可能超越固定块长 `oracle_block`，如实记录。）

---

## 5. 预注册通过判据（全部满足方判 `PASS`）

以严格恰当评分规则**逐前对数损失（Log-Loss / NLL，越低越好）**为主指标，同步完整报告准确率（Accuracy）与 Brier 分数及逐块 `W/T/L`：

- **C0（锚点底线）**：在 `elec` TEST 与 `weather` TEST 两个真实流上，`gated_stream` 在**对数损失（更低）与准确率（更高）**两项上均严格优于 `majority`、`persistence`、`nocontext` 与 `static_linear`。
- **C1（高频漂移流 `elec` vs `online_linear_shared`）**：在 `elec` TEST（88 块）上，分块配对差值 $\mathrm{LL}(\text{gated\_stream}) - \mathrm{LL}(\text{online\_linear\_shared})$ 的 95% 置信区间上界 `< 0.0`。
- **C2（低噪慢漂流 `weather` vs `online_linear_shared`）**：在 `weather` TEST（60 块）上，分块配对差值 $\mathrm{LL}(\text{gated\_stream}) - \mathrm{LL}(\text{online\_linear\_shared})$ 的 95% 置信区间上界 `< 0.0`。
- **C3（对标按流单独调参 `online_linear_per_stream` 的帕累托非劣）**：单一统一配置 `gated_stream` 的宏平均对数损失 $\le$ `online_linear_per_stream`（$\Delta_{\text{macro}} \le 0.0$），且在任一单流上相对 `online_linear_per_stream` 退化不超过 `+0.005`（$\Delta_{\text{elec}} \le +0.005$ 且 $\Delta_{\text{weather}} \le +0.005$）。
- **C4（真实情景技能库消融 `gated_stream` vs `gated_nosk`）**：由于两真实流物理独立，宏平均配对差值 $\hat{\Delta}_{\text{macro}} = \frac{1}{2}(\hat{\Delta}_e + \hat{\Delta}_w)$ 结合精确独立标准误 $\mathrm{SE}_{\text{macro}} = \frac{1}{2}\sqrt{\mathrm{SE}_e^2 + \mathrm{SE}_w^2}$ 满足 95% 上界 $\hat{\Delta}_{\text{macro}} + 1.96\,\mathrm{SE}_{\text{macro}} < 0.0$，且任一单流退化不超过 `+0.002`（$\hat{\Delta}_e \le +0.002$ 且 $\hat{\Delta}_w \le +0.002$）。

任何一项未通过均按预注册规则如实判 `FAIL`，严禁事后修改判据或回改参数。
