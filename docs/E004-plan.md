# E004 · 上下文跨任务迁移与门控记忆评测方案（冻结版）

在任何 E004 实现代码编写前独立冻结并提交。所有机制探索仅在隔离沙盒种子 `9000–9049` 上完成，**本方案冻结前从未触碰任何 DEV（`4000–4049`）或 TEST（`5000–5199`）种子**。参数见 `genesis/protocol4.py`。

## 1. 数据生成与特征对称性（消除特征曝光不对称）

- **上下文与标签模型**：每步独立均匀采样 12 维二元上下文 $x_t \in \{-1, +1\}^{12}$。给定当前任务权重 $w_t \in \{-1, +1\}^{12}$，标签概率为
  $$P(y_t = 1 \mid x_t, w_t) = \sigma\!\left(\frac{\beta}{\sqrt{12}}\, w_t^\top x_t\right), \quad \sigma(z) = \frac{1}{1+e^{-z}},\quad \beta = 2.8$$
- **源阶段与目标阶段**：源阶段依次连续运行 4 个等长源任务 $S_1 \to S_2 \to S_3 \to S_4$，每个 160 步（共 640 步），**任务切换边界对所有非 Oracle 模型完全隐藏**；随后进入 120 步目标阶段，主评测窗口为目标阶段前 40 步（`EARLY = 40`），辅助报告全 120 步（`TGT_LEN = 120`）。
- **逐种子坐标对称与标签平衡**：对每个种子 `seed`，使用独立派生随机流 `"task"` 抽取坐标置换 `perm`（`0..11` 的均匀排列）与基础符号向量 `signs`（其中 `signs[0] = +1` 若 `seed % 2 == 0` 否则 `-1`，其余 11 位均匀取 `±1`），将规范模板映射为 $w_{\text{perm}[i]} = \text{signs}[i] \cdot \text{tmpl}[i]$。跨种子任意特征均值与标签期望均为 0 / 0.5。
- **消除特征曝光不对称与 `revisit` 均值红利**：规范模板定义如下（所有 12 维在 4 个源任务中的曝光次数均为精确 `4/4`，且 4 个源任务按列求和均为精确 `(+2, ..., +2)`）：
  - `S1 = (+1,+1,+1,+1,+1,+1,-1,-1,-1,-1,-1,-1)`（将在 `revisit` 中重现）
  - `S2 = (-1,-1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1)`
  - `S3 = (+1,+1,-1,-1,+1,+1,+1,+1,+1,+1,+1,+1)`
  - `S4 = (+1,+1,+1,+1,-1,-1,+1,+1,+1,+1,+1,+1)`
  - 4 种目标场景的内积结构：
    - `related = (+1)*12`（未见任务）：与源均值余弦 `+1.0`，与 `S1..S4` 内积 `[0, +8, +8, +8]`，检验正迁移；
    - `unrelated = (+1,-1)*6`（未见任务）：与 `S1..S4` 内积均为精确 `[0, 0, 0, 0]`、与源均值内积 `0`，检验无关切换下的稳健性；
    - `inverted = (-1)*12`（未见任务）：与源均值余弦 `-1.0`，与 `S1..S4` 内积 `[0, -8, -8, -8]`，且与 `S1` 内积为精确 `0`（不存在通过记忆 `S1` 偷跑的捷径），纯粹检验抗负迁移；
    - `revisit = S1`（旧任务重现）：与源均值内积为精确 **`0`**（完全消除特征均值红利），与后续干扰任务 `S2, S3, S4` 内积均为 `-4`（余弦 `-1/3`），单时间尺度连续学习必然发生灾难性遗忘，纯粹检验旧任务情景复现。
- **独立派生随机流与 `shuffled` 粒度**：对任意 `seed` 与 `tag ∈ {"task", "source", "shuffle", "target"}`，独立构造局部生成器：
  `seed_64 = int.from_bytes(sha256(f"e004:{seed}:{tag}").digest()[:8], "big")` -> `random.Random(seed_64)`。
  - 同一种子下 4 种目标场景共用完全相同的源阶段序列 `(src_x, src_y)`、相同的目标上下文 `tgt_x` 与相同的均匀噪声序列 `tgt_u`，保证严格逐种子配对。
  - `shuffled` 对照的打乱粒度固定为：**在整段源阶段（全部 640 步）内仅对标签列表 `src_y` 做均匀全排列，保持 `src_x` 序列不变**。此操作严格保持源阶段特征分布与标签边际计数不变（`sum(src_y_shuf) == sum(src_y)`），仅破坏上下文–标签映射，且独立派生自 `"shuffle"` 随机流，**绝不触碰或污染 `"source"` 或 `"target"` 随机流**。

## 2. 精确模型定义、更新公式与平票规则

- **统一平票规则**：所有模型均按标量得分 `score` 输出预测 `1 if score > 0.0 else 0`；精确平票（`score == 0.0`）一律预测 `0`，与 E001–E003 一致。
- **权重定点量化与裁剪**：为确保在线计算与紧凑二进制状态编解码逐位无损往返，所有上下文权重更新后统一执行：
  `quantize(v) = round(min(4.0, max(-4.0, v)) * 1024) / 1024`（对应精确 `int16` 整数 `[-4096, +4096]`）。
- **基础在线逻辑回归更新**（`OnlineLinear(lr, decay)`）：
  $$p_t = \sigma(\operatorname{clip}(w^\top x_t, -20, 20)), \quad e_t = y_t - p_t, \quad w_j \leftarrow \operatorname{quantize}(\text{decay}\cdot w_j + \text{lr}\cdot e_t x_{t,j})$$

### 三锚点基线与核心候选

1. **下界锚点 1 · `nocontext`（明确钉死）**：完全忽略上下文 $x_t$，采用与 E002/E003 `Discounted` 一致的指数衰减边际跟踪器：初始 `balance = 0.0`，`predict(x) = int(balance > 0.0)`，`observe(x, bit)` 更新 `balance = 0.95 * balance + (2 * bit - 1)`。
2. **下界锚点 2 · `scratch`**：跳过源阶段（目标阶段从零权重初始化），在目标阶段运行 `OnlineLinear(lr_scratch, decay=1.0)`。`lr_scratch` 在 DEV 上从 `(0.04, 0.08, 0.12, 0.16)` 中选择。
3. **下界锚点 3 · `shuffled`**：与 `naive_transfer` 共享完全相同的 `(lr_naive, decay_naive)`，在源阶段仅接收打乱标签后的 `(src_x, src_y_shuf)`，随后在目标阶段正常续训。
4. **强简单基线 · `naive_transfer`**：单个 `OnlineLinear(lr_naive, decay_naive)` 跨越源阶段并直接续训目标阶段（不知晓边界），`(lr_naive, decay_naive)` 在 DEV 上从 `4 × 5 = 20` 组网格中调参选出。
5. **理论上限 · `oracle`**：知晓目标任务真实权重 $w_{\text{true}}$ 与任务边界，`predict(x) = int(w_true · x > 0.0)`，无估计误差。
6. **核心候选 · `gated_memory`（慢共识先验 + 情景技能库 + 快工作记忆 + 预测误差门控）**：
   - 状态包含：快工作记忆 `w_fast`、影子缓冲区 `w_shadow`（E003 `retain-k` 的连续权重推广）、平稳情景原型 `w_ep`、连续慢共识先验 `w_slow`、`K = 4` 槽情景技能库 `skills[0..3]`、Wald SPRT 截断对数似然比评分 `llr_mem[0..4]` 与 `llr_fast`、对称 `+1/−1` 误差证据计数 `ev_fast`/`ev_ep` 及步龄计数 `age_fast`/`age_ep`/`steps`。
   - **预测门控（因果只读）**：活跃慢记忆集合为 `{w_slow (steps >= 60 且 ||w_slow|| > 0.25)} ∪ {skills[k] (||skills[k]|| > 0.25)}`。取最高分慢记忆 `m* = argmax_m (llr_mem[m], -m)`；当且仅当 `llr_mem[m*] >= l_gate` 且 `llr_mem[m*] > llr_fast` 时输出 `dot(vec[m*], x) > 0`，否则输出 `dot(w_fast, x) > 0`。门控仅做非负检索或静默，严禁对旧技能取反。
   - **在线更新严格顺序**（先于权重更新完成全部因果评分）：
     1. **Wald SPRT 对数似然比评分**（检验 $H_1: \text{acc}=0.78$ 对 $H_0: \text{acc}=0.50$）：命中加 `ln(0.78/0.50)`、失误加 `ln(0.22/0.50)`、精确平票（`z == 0`）不变，裁剪到 `[0.0, l_gate + 0.8]`；对 `w_slow`、各有效 `skills[k]` 与 `w_fast` 分别更新。
     2. **对称 CUSUM 误差证据**：当 `age_fast >= 25` 时，若 `w_fast` 预测错则 `ev_fast += 1` 否则 `max(0, ev_fast - 1)`；当 `age_ep >= 60` 时对 `w_ep` 同理更新 `ev_ep`。
     3. **影子缓冲区更新**：若 `ev_fast > 0`，用 `(lr_fast, decay=1.0)` 在 `w_shadow` 上累积当前异常样本；若 `ev_fast == 0` 则清零 `w_shadow`。
     4. **三套权重更新**：`w_fast` 用 `(lr_fast, decay_fast)` 独立更新（不受慢先验梯度污染）；仅当 `ev_ep == 0` 时用 `(lr_fast, decay=1.0)` 更新 `w_ep`（突变突发期冻结以防污染旧技能）；`w_slow` 始终以 `(lr_slow=0.015, decay_slow=1.0)` 慢速积分跨任务共识。随后 `age_fast += 1`, `age_ep += 1`, `steps += 1`。
     5. **快重置晋升与慢巩固**：若 `age_fast >= 25` 且 `ev_fast >= tau_fast`，则 `w_fast <- w_shadow`，清零 `w_shadow`、`llr_fast`、`ev_fast`、`age_fast`。若 `age_ep >= 60` 且 `ev_ep >= 5`，若 `||w_ep|| >= 0.40` 则将其归一化至范数 `2.0` 后存入技能库（与已有技能余弦 `> 0.72` 时 `0.5/0.5` 就地融合，否则写入空槽或环形覆盖 `next_slot` 并置该槽 `llr_mem = 0`），随后 `w_ep <- w_fast` 并清零 `ev_ep`、`age_ep`。
   - **消融对照**：
     - `gated_off`（`gate_enabled=False`，使用 `naive_transfer` 选出的 `(lr_naive, decay_naive)`）：关闭门控与重置后与 `naive_transfer` 逐位完全等价（在单元测试与独立审计中强制核验，主表不重复单列）。
     - `gated_nosk`（`max_skills=0`）：关闭情景技能库、仅保留慢共识 + 快影子晋升 + SPRT 门控，独立分离技能库对 `revisit` 的贡献。

## 3. 每步 256 字节可恢复二进制状态编解码（硬约束）

所有策略在源阶段与目标阶段**每一步 `observe` 后**执行 `dump_state(model)`，强制校验 `len(blob) <= 256` 字节（超限立即抛出异常终止），且 `restore_state(blob)` 必须实现完全无损往返并严格拒绝越界、截断、未知标签、非有限浮点（`NaN`/`±Inf`）、越界定点权重与非法槽位计数：

- Tag 1（`NoContext`）：`>Bd` = **9 字节**
- Tag 2（`Oracle`）：`>B12b` = **13 字节**
- Tag 3（`OnlineLinear`：`scratch`/`shuffled`/`naive_transfer`）：`>B12h` = **25 字节**
- Tag 4（`GatedMemory` / `gated_nosk`）：
  `>BBBBBBHHH`（12 字节头：`tag, max_skills, n_skills, next_slot, ev_fast, ev_ep, age_fast, age_ep, steps`）
  + `(2 + max_skills)` 个双精度浮点 `>d`（`llr_fast` 与 `llr_mem[0..max_skills]`：`K=4` 时 48 字节，`K=0` 时 16 字节）
  + `(4 + n_skills) × 12` 个 `int16`（`w_fast, w_shadow, w_ep, w_slow` 及活跃 `skills[0..n_skills-1]`，每个向量 24 字节：`K=4, n_skills=4` 时 192 字节）。
  - `gated_memory` 峰值字节：**`12 + 48 + 192 = 252` 字节 ≤ 256 字节**；
  - `gated_nosk` 峰值字节：**`12 + 16 + 96 = 124` 字节 ≤ 256 字节**。

## 4. 开发集选参、保留集一次性评测与多维帕累托判据

- **开发集选参（`DEV = 4000–4049`，50 种子）**：
  所有待调参模型使用**完全对称的目标函数**——最大化 4 种目标场景前 40 步（`EARLY = 40`）总命中数（满分 8,000）：
  - `scratch`：`lr ∈ (0.04, 0.08, 0.12, 0.16)`，同分选较小 `lr`；
  - `naive_transfer`：`(lr, decay) ∈ (0.04, 0.08, 0.12, 0.16) × (0.94, 0.96, 0.98, 0.995, 1.0)`（20 组），同分依次选较大 `decay`、较小 `lr`；
  - `gated_memory`：固定 `lr_fast = 0.10`，搜索 `(decay_fast, l_gate, tau_fast) ∈ (0.94, 0.96, 0.98) × (2.0, 2.4, 2.8) × (3, 4)`（18 组），同分依次选较大 `decay_fast`、较大 `l_gate`、较大 `tau_fast`。
  选参结果完整落盘 `results/e004/selection.json` 后，方可运行保留集。
- **保留集一次性评测（`TEST = 5000–5199`，200 种子）**：
  每种子 × 4 场景 × 7 个主模型（`nocontext`, `scratch`, `shuffled`, `naive_transfer`, `gated_nosk`, `gated_memory`, `oracle`），一次性评测并归档 `results/e004/runs.csv` 与 `results/e004/summary.txt`（支持 `--check` 只读逐字节校验）。
- **多维帕累托主判据**（基于 200 种子配对差均值 ± 1.96 × 样本标准差 / √200，不作多重比较外推）：
  - **C1（正迁移 vs `scratch`）**：`related` 前 40 步 `gated_memory − scratch` 近似 95% 区间下界 `> 0`；
  - **C2（正迁移 vs `shuffled`）**：`related` 前 40 步 `gated_memory − shuffled` 近似 95% 区间下界 `> 0`；
  - **C3（负迁移缓解 vs `naive_transfer`）**：`inverted` 前 40 步 `gated_memory − naive_transfer` 近似 95% 区间下界 `> 0`；
  - **C4（旧任务情景复现 vs `naive_transfer`）**：`revisit` 前 40 步 `gated_memory − naive_transfer` 近似 95% 区间下界 `> 0`。
  - **总判定**：当且仅当 **C1、C2、C3、C4 全部满足** 时记为 `PASS`；否则记为 `FAIL`，并如实逐项报告通过/未通过维度与帕累托权衡，严禁事后修改判据或基于保留集重新调参。
- **必报统计项**：
  1. 4 种场景的前 40 步准确率、全 120 步准确率、峰值二进制状态字节 `peak_B`、目标期重置次数 `resets`、慢记忆路由步数 `slow_steps`；
  2. `gated_memory` 相对 `scratch`、`shuffled`、`naive_transfer`、`gated_nosk`、`oracle` 的逐场景配对差、近似 95% 区间及**逐种子胜/平/负（`W/T/L`）计数**；
  3. 单步确定性算术操作计数（`ops_per_step`，归档于 CSV/summary 保障 SHA-256 逐字节可复现）与标准库实测单步壁钟耗时（`µs/step`，经 `--bench` 测量并记入 `docs/DAY004.md`）。
