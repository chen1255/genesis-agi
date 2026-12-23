# E005a · 部分反馈上下文决策与门控记忆评测方案（冻结版）

在任何 E005a 实现代码编写前独立冻结并提交。所有机制验证仅在隔离沙盒种子 `9000–9049` 上完成，**本方案冻结前从未触碰任何 E005a DEV（`6000–6049`）或 TEST（`7000–7199`）种子**。参数见 `genesis/protocol5a.py`。

## 1. 真正的部分反馈环境与正单纯形对称几何

为避免「二臂二元回报老虎机在数学上等价于全反馈」的退化问题，E005a 采用 **4 臂 × 6 维二元上下文老虎机**（`K_ARMS = 4, DIM = 6`，每任务 24 个权重参数），并严格执行 `choose_action(context)`（只读无状态修改）→ `observe_feedback(context, action, reward)`（仅揭示所选单臂的伯努利回报 $r_t \in \{0, 1\}$，绝不揭示未选臂回报或最优臂标签）：

- **正单纯形基础臂结构**：规范 4 臂基矩阵 `ARM_BASE` 为 $\mathbb{R}^6$ 中的正四面体（单纯形）：
  - `B_0 = (+1,+1,+1,+1,+1,+1)`，`B_1 = (+1,+1,-1,-1,-1,-1)`
  - `B_2 = (-1,-1,+1,+1,-1,-1)`，`B_3 = (-1,-1,-1,-1,+1,+1)`
  - 任意不同两臂内积精确为 `-2`（余弦 `-1/3`），四臂逐维之和精确为 `0`。给定均匀上下文 $x_t \in \{-1, +1\}^6$，臂 $a$ 的期望回报为 $\mu_t(a) = \sigma\!\left(\frac{\beta}{\sqrt{6}}\, w_{t,a}^\top x_t\right)$（$\beta = 2.4$）。由此在任意任务下，随机策略与最优固定单臂的理论期望回报均精确为 `50.00%`，理论上限 Oracle 期望回报均精确为 `87.60%`（单步最大上下文遗憾空间 `37.60%`，40 步随机累计遗憾约 `15.04`）。
- **四源任务对称曝光与零均值红利**：源阶段依次连续运行 4 个等长源任务 $S_1 \to S_2 \to S_3 \to S_4$（每任务 `SRC_LEN = 200` 步，共 800 步；边界对所有非 Oracle 模型隐藏），随后进入 `TGT_LEN = 120` 步目标阶段（主窗口 `EARLY = 40` 步）。各任务通过按列符号掩码 $W_T[a][j] = B_a[j]\cdot m_T[j]$（正交等距变换，严格保持正单纯形几何）构造，并经由逐种子独立 `"task"` 随机流施加特征置换 `f_perm`、臂置换 `a_perm` 与奇偶平衡符号 `f_signs`：
  - 源掩码：`S1 = (+1,+1,+1,-1,-1,-1)`，`S2 = (-1,+1,+1,+1,+1,+1)`，`S3 = (+1,-1,+1,+1,+1,+1)`，`S4 = (+1,+1,-1,+1,+1,+1)`。
  - **曝光对称性**：24 个 `(arm, feature)` 分量在 4 个源任务中曝光次数均为精确 `4/4`，按任务求和的绝对值均为精确 `+2`。
  - **4 种目标场景**：
    - `related`（掩码全 `+1`，未见）：与源均值余弦 `+1.0`，与 `S1..S4` 矩阵内积 `[0, +16, +16, +16]`；
    - `unrelated`（由 `UNREL_PERM=(2,3,0,1,4,5)` 与 `UNREL_SIGNS=(-1,-1,-1,-1,-1,+1)` 构造，严格保持正单纯形）：与 4 个源任务及源均值矩阵内积均为精确 `[0, 0, 0, 0]`；
    - `inverted`（掩码全 `-1`，未见）：与源均值余弦 `-1.0`，与 `S1..S4` 内积 `[0, -16, -16, -16]`，且与 `S1` 内积为精确 `0`（零 `S1` 捷径）；
    - `revisit = S1`（旧任务重现）：与源均值内积为精确 **`0`**（完全消除特征均值红利），与后续任务 `S2, S3, S4` 内积均为 `-8`（余弦 `-1/3`）。
- **独立派生随机流与 `shuffled` 打乱粒度**：对 `(seed, tag)`（`tag ∈ {"task", "source", "shuffle", "target"}`）使用 `sha256(f"e005a:{seed}:{tag}")[:8]` 独立初始化局部生成器。源阶段预先为每步 4 个臂生成配对伯努利实现表 `src_r[t][a]`（策略仅能读取 `src_r[t][chosen_a]`）；`shuffled` 对照在源阶段每步使用 `"shuffle"` 独立随机流对 4 个臂的回报映射做均匀置换 `src_shuf_r[t][a] = src_r[t][perm_t[a]]`，严格保持源上下文流与边际回报分布（0.50），彻底破坏上下文–臂回报映射且绝不污染 `"source"` / `"target"` 随机流。

## 2. 精确模型、无 RNG 只读探索与 E004 两项改进

所有上下文策略采用确定性、无 RNG、只读的 **折扣 UCB（Discounted UCB）** 探索，平票一律取最小臂索引 `0, 1, 2, 3`。所有上下文权重更新后统一量化裁剪：`quantize(v) = round(clip(v, -4.0, 4.0) * 1024) / 1024`（精确 `int16`）。

### 三锚点基线与核心候选

1. **下界 1 · `random`**：确定性轮询 `choose_action(x) = step % 4`，均匀覆盖 4 臂、完全忽略上下文。
2. **下界 2 · `nocontext`（钉死 Garivier–Moulines D-UCB）**：完全忽略上下文 $x_t$，维护各臂折扣计数 $n_a$ 与折扣回报和 $r_a$（`decay = 0.95, c_ucb = 0.50`），选择 $\arg\max_a \left(\frac{r_a+0.5}{n_a+1} + c\sqrt{\frac{\ln\max(2,\sum_b n_b)}{n_a+1}}\right)$。
3. **下界 3 · `scratch`**：跳过源阶段（知晓目标边界从零开始），目标期运行 `OnlineLinearBandit(lr, decay=1.0, c_ucb)`，`(lr, c_ucb)` 在 DEV 上调参。
4. **下界 4 · `shuffled`**：与 `naive_transfer` 共享相同的 DEV 选定 `(lr, decay, c_ucb)`，源期仅接收 `"shuffle"` 置换回报，目标期正常续训。
5. **强简单基线 · `naive_transfer`**：单个折扣线性逻辑 UCB 策略 `OnlineLinearBandit(lr, decay, c_ucb)` 跨源期与目标期连续运行（不知边界），每步所有臂计数与权重乘以 `decay`、仅对所选臂 $a_t$ 施加梯度更新 $w_{a_t,j} \leftarrow \text{quantize}(\text{decay}\cdot w_{a_t,j} + \text{lr}\cdot (r_t - \sigma(w_{a_t}^\top x_t)) x_{t,j})$ 并加 1 计数。`(lr, decay, c_ucb)` 在 DEV 30 组网格上调参。
6. **理论上限 · `oracle`**：知晓目标真实矩阵 $W_{\text{true}}$，选择 $\arg\max_a (W_{\text{true}}[a]^\top x_t, -a)$，期望遗憾恒为 `0.000`。
7. **核心候选 · `gated_memory`（`GatedBandit`，融合 E004 诊断的两项核心改进）**：
   - 状态包含：快工作记忆 `W_fast`、影子工作区 `W_shadow`、平稳情景原型 `W_ep`、连续慢共识 `W_slow`、`K = 4` 槽技能库 `skills[0..3]`、快工作区折扣臂计数 `n_fast[0..3]`、离策略 Wald SPRT 评分 `llr_fast`/`llr_mem[0..4]`、对称 CUSUM 证据 `ev_fast`/`ev_ep` 及步龄 `age_fast`/`age_ep`/`steps`。
   - **离策略部分反馈 SPRT 门控（仅用所选臂反馈 `(x_t, a_t, r_t)`）**：对任意慢记忆 $M$，仅在观测到的所选臂 $a_t$ 上检验其二元回报预测 `int(dot(W_M[a_t], x_t) > 0) == r_t`，命中加 `ln(0.80/0.50)`、失误加 `ln(0.20/0.50)`，裁剪至 `[0, l_cap]`（`l_cap = l_gate + 0.8 + 0.6 * ln(K+1)`）。
   - **E004 改进 1（技能库多重检验校正）**：慢共识 `W_slow` 使用基础门槛 `l_gate`；情景技能库中第 $k$ 个技能须超过带 Bonferroni 惩罚的门槛 **`l_gate + 0.6 * ln(n_skills + 1)`** 且严格大于 `llr_fast` 方可激活，在 `inverted`/`unrelated` 上压制多槽随机误触发。当门控激活慢记忆时直接贪心利用最优臂；否则由 `W_fast` 配合 `n_fast` 执行 UCB 探索。
   - **E004 改进 2（平稳保护重置 + 探索计数重启）**：快重置触发条件为 `age_fast >= 25` 且 `ev_fast >= tau_fast`；触发时不仅将 `W_shadow` 晋升为 `W_fast`，同时将 **`n_fast <- [0, 0, 0, 0]`** 清零以立刻重启 UCB 探索，打破部分反馈下旧权重对次优臂的锁定。情景巩固条件为 `age_ep >= 80` 且 `ev_ep >= 6`（余弦 `> 0.72` 融合去重，归一化范数 `4.0`）。
   - **消融对照**：
     - `gated_off`（`gate_enabled=False`，使用 `naive_transfer` 选出的 `(lr, decay, c_ucb)`）：与 `naive_transfer` 逐位完全等价（在单元测试与独立审计 800/800 序列中强制核验）；
     - `gated_nosk`（`max_skills=0`）：关闭技能库，分离部分反馈下技能库对 `revisit` 的净贡献。

## 3. 每步 512 字节可恢复二进制状态编解码（硬约束）

所有模型在源阶段与目标阶段**每步 `observe_feedback` 后**执行 `dump_state(model)`，强制校验 `len(blob) <= 512` 字节，且 `restore_state(blob)` 严格无损往返并拒绝畸形/越界/非有限输入：

- Tag 1（`RandomBandit`）：`>BH` = **3 字节**
- Tag 2（`NoContextBandit`）：`>B8d` = **65 字节**
- Tag 3（`OracleBandit`）：`>B24b` = **25 字节**
- Tag 4（`OnlineLinearBandit`）：`>B4d24h` = **81 字节**
- Tag 5（`GatedBandit` / `gated_nosk`）：
  `>BBBBBBHHH`（12 字节头）+ `>4d`（32 字节 `n_fast`）+ `>(2+max_skills)d`（`K=4` 时 48 字节，`K=0` 时 16 字节）+ `(4+n_skills) × 24h`（每个 4×6 矩阵 48 字节：`K=4, n_skills=4` 时 384 字节）。
  - `gated_memory` 峰值：**`12 + 32 + 48 + 384 = 476` 字节 ≤ 512 字节**；
  - `gated_nosk` 峰值：**`12 + 32 + 16 + 192 = 252` 字节 ≤ 512 字节**。

## 4. 开发集选参、保留集一次性评测与多维帕累托判据

- **开发集选参（`DEV = 6000–6049`，50 种子）**：
  所有待调参模型使用完全对称的目标——**最小化 4 种目标场景前 40 步期望累计遗憾之和**（`sum_{seed, sc} sum_{t<40} (max_a mu_t(a) - mu_t(a_t))`）：
  - `scratch`：`4 × 3 = 12` 组，同分选较小 `lr`、较小 `c_ucb`；
  - `naive_transfer`：`3 × 5 × 2 = 30` 组，同分依次选较大 `decay`、较小 `lr`、较小 `c_ucb`；
  - `gated_memory`：`3 × 3 × 2 = 18` 组，同分依次选较大 `decay_fast`、较大 `l_gate`、较大 `tau_fast`。
  落盘 `results/e005a/selection.json` 后一次性运行保留集 `TEST = 7000–7199`（200 种子 × 4 场景 × 8 模型 = 6,400 条记录）。
- **多维帕累托主判据**（主指标为前 40 步期望累计遗憾，**越低越好**，故配对差 `gated_memory − ref` 的近似 95% 区间上界须 **`< 0`**）：
  - **C1（正迁移 vs `scratch`）**：`related` 40 步遗憾 `gated_memory − scratch` 95% 区间上界 `< 0`；
  - **C2（正迁移 vs `shuffled`）**：`related` 40 步遗憾 `gated_memory − shuffled` 95% 区间上界 `< 0`；
  - **C3（负迁移控制 vs `naive_transfer`）**：`inverted` 40 步遗憾 `gated_memory − naive_transfer` 95% 区间上界 `< 0`；
  - **C4（旧任务情景复现 vs `naive_transfer`）**：`revisit` 40 步遗憾 `gated_memory − naive_transfer` 95% 区间上界 `< 0`。
  - **总判定**：当且仅当 **C1–C4 全部满足** 时记为 `PASS`，否则记为 `FAIL` 并如实归档全部维度与局限。
- **必报统计项**：各场景前 40 步与全 120 步期望累计遗憾、实测平均回报率（`reward40%` / `reward120%`）、`revisit` 前 15 步快速复现遗憾（`reg15`）、峰值状态字节 `peak_B`、重置次数 `resets`、慢记忆路由步数 `slow_steps`、逐种子 `W/T/L`、确定性单步算术操作数 `ops/step`（归档保障 SHA-256 复现）及 `--bench` 实测 `µs/step`。
