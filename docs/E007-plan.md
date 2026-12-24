# E007 冻结实验方案：现实流延迟部分反馈与预算受限主动查询

> **状态**：冻结（本文件与 `genesis/protocol7.py` 先于任何 E007 模型、实验与测试代码独立提交）。
> **隔离纪律**：机制设计与参数网格仅在最前端隔离沙盒分片（`elec[0:5760)` 与 `weather[0:3159)`）探索定型，严禁触碰 DEV 与 TEST 分片。正式评测在 DEV 一次性选参、在 HELD-OUT TEST 一次性评测，无论 `PASS` 或 `FAIL` 如实归档。

---

## 1. 研究问题

E006 在真实电力市场（`elec`）与 50 年气象（`weather`）流上验证了 100% 即时标签下门控慢/快记忆与情景技能库的有效性。但在现实部署中，真实标签往往同时受限于**稀缺标注预算**与**到达延迟**。E007 将 E005a（部分反馈主动探索）与 E006（非合成现实流）合并，提出三个可证伪问题：

1. 当每条真实流仅允许查询 **20% 标签预算**（严格因果令牌桶约束）且所查标签延迟到达（`elec` 延迟 **12 步 = 6 小时**，`weather` 延迟 **7 步 = 7 天**）时，**单一跨流统一配置**的门控主动学习模型（`gated_active`，状态上限仍保持 `≤ 512 B`）能否显著优于被动定期采样基线（`online_periodic_shared`）与经典不确定性主动学习基线（`online_uncert_shared`，Žliobaitė 2014 范式）？
2. 在已具备慢/快多时间尺度与技能库的 `GatedStream` 上，**结合闭式贝叶斯认知分歧（BALD 互信息）+ 边界不确定性 + 漂移影子突发的主动查询策略**（`gated_active`），相对同参被动定期采样（`gated_passive`）是否仍带来统计显著收益？
3. 在仅 20% 延迟稀缺标签下，**`K = 4` 情景技能库**相对关闭技能库消融（`gated_nosk`，`K = 0`）是否因减少重复周期冷启动代价而继续保持显著正收益？

---

## 2. 环境与硬约束协议（零泄露、零预算作弊）

复用 `data/e006/` 双 SHA-256 校验固化数据与 E006 严格无重叠时间切分（`elec` TEST `88×384 = 33,792` 步；`weather` TEST `60×200 = 12,000` 步），所有模型在 DEV 起点与 TEST 起点全新冷启动：

### 2.1 严格因果延迟反馈与令牌桶机制（由环境 Harness 强制执行）
- **预算与令牌桶**：标注率 $B = 0.20$，初始令牌 `tokens = 1.0`，最大突发容量 `BURST = 8.0`。每步（$t > 0$）在预测后补充 `tokens = min(8.0, tokens + 0.20)`；仅当模型提出查询且 `tokens >= 1.0` 时批准 `granted = True` 并扣除 `1.0` 令牌。
- **硬性预算不变量**：全流总查询数严格 $\le \lfloor 0.20 N \rfloor + 1$，任意评估块查询数严格 $\le \lfloor 0.20 L \rfloor + 8$，杜绝跨块囤积或透支预算。
- **单步严格因果顺序**（第 $t$ 步）：
  1. **延迟标签到达**：将 Harness 延迟队列中满足 $s + \Delta \le t$ 的已成熟查询样本 `(x_s, y_s, is_probe_s)` 按先进先出顺序交由 `model.observe_labeled(...)` 更新（未查询步的标签永不揭示）。
  2. **只读逐前预测**：调用只读 `predict_proba(x_t)` 产出 $\hat{p}_t \in [10^{-6}, 1-10^{-6}]$，以真实 $y_t$ 记分（不向模型泄露 $y_t$）。
  3. **只读主动查询决策**：补充令牌后调用只读 `propose_query(t, x_t, tokens)`；由 Harness 裁决 `granted` 并将获批查询入队 `(t + delay, x_t, y_t, is_probe)`；随后调用 `after_query(is_probe, granted)` 更新自适应阈值。
  4. **无监督特征标准化**：调用 `observe_unlabeled(x_t)` 仅更新 [`CausalNormalizer`](../genesis/realstream.py) 的特征统计（零标签信息）。
  5. **硬状态校验**：每步校验 `len(dump_state()) <= 512` 字节。

---

## 3. 核心机制与 512 字节状态格式

### 3.1 零随机噪声令牌感知阈值控制器（`TokenAwareThreshold`）
- 每 `25` 步（`t % 25 == 0`，精确 `4%` 预算）强制执行确定性防盲探针（避免概念漂移下模型过度自信导致的永久失明，Žliobaitė 2014）。
- 其余 `96%` 步若影子漂移缓冲激活且 `tokens >= 1.5` 则突发优先查询；否则当查询得分 $S(x_t) \ge \tau_t - 0.04 \max(0, \text{tokens} - 3.0)$ 时申请查询。
- 仅在非探针步依据**实际获批结果** `granted` 调整阈值：$\tau_{t+1} = \mathrm{clip}(\tau_t + 0.04 \cdot (\mathbb{I}[\text{granted}] - r_{\text{act}}),\, 0,\, 3.0)$，其中 $r_{\text{act}} = (0.20 - 0.04) / 0.96 = 1/6$。

### 3.2 闭式 BALD 认知分歧 + 不确定性查询得分（`DetActiveGatedStream`）
在已有慢/快双折扣牛顿专家与 `K = 4` 情景技能库构成的 Fixed-Share 贝叶斯后验 $\pi_t$ 上，直接以闭式精确计算两个互补信号：
- **边界不确定性**：$U(x_t) = H(\hat{p}_t) / \ln 2 \in [0, 1]$；
- **闭式 BALD 认知互信息**（Houlsby et al. 2011，衡量观测 $y_t$ 对识别当前应由快专家、慢专家还是哪条历史技能主导的期望信息增益）：
  $$I_{\text{BALD}}(x_t) = \frac{H(\hat{p}_t) - \sum_{c=0}^{M-1} \pi_{t,c} H(p_c(x_t))}{\ln 2} \in [0, 1]$$
- **综合查询得分**：$S(x_t) = U(x_t) + w_{\text{bald}} \cdot I_{\text{BALD}}(x_t)$。
- **低采样率适配常数**：归档周期 `archive_period = 48` 标记更新步（约合 240 原始步），影子最小晋升步 `8`、上限 `32`、阈值 `3.0`，CUSUM 阈值 `4.5`，`lr_slow = 0.5`，`alpha_share = 0.005`。
- **消融等价性**：当 `gate_enabled = False`（`gated_off`）时，仅使用快专家计算 $U(x_t)$ 与更新 `(w_fast, h_fast)`，与同参 `DetActiveDiagNewton(policy="uncert")` 在每步预测、查询决策、延迟更新上**逐比特完全等价**。

### 3.3 统一 512 字节可恢复二进制状态（`b"G7"`, 版本 `1`）
在 E006 的 IEEE-754 `float32` 紧凑格式基础上增加 `tau`（4 B `float32`）与 `total_steps`（4 B `uint32`），最坏情形（`weather`, $d_{\text{raw}}=8, K=4$）精确为 **`499 B ≤ 512 B`**（`elec` 峰值 `403 B ≤ 512 B`），`restore_state` 对魔数、版本、类型、长度、有限性、非负性、单纯形和 `tau ∈ [0, 3]` 全量校验。

---

## 4. 11 模型三锚点与对称 DEV 选参

1. **下界（20% 延迟定期）**：`majority_20`、`persistence_20`（仅见已到达的 20% 延迟标签）。
2. **强简单基线（20% 延迟，24 组网格 `lr ∈ {0.5, 1.0, 1.5}` × `gamma ∈ {0.70, 0.78, 0.85, 0.92, 0.96, 0.98, 0.992, 0.998}`）**：
   - `online_periodic_shared`：被动 1/5 定期采样，跨两流 DEV 宏平均 LL 选单一 `(lr, gamma)`；
   - `online_uncert_shared`：不确定性主动采样 + 1/25 防盲探针，跨两流 DEV 宏平均 LL 选单一 `(lr, gamma)`；
   - `online_uncert_per_stream`：同上，但分别在 `elec` DEV 与 `weather` DEV 独立选最优 `(lr, gamma)`。
3. **核心候选与 4 项外科手术式消融（20% 延迟，同等 24 组网格 `lr_fast ∈ {1.0, 1.5}` × `gamma_fast ∈ {0.76, 0.82}` × `gamma_slow ∈ {0.990, 0.995}` × `w_bald ∈ {1.5, 3.0, 4.5}`）**：
   - `gated_active`：跨两流 DEV 宏平均 LL 选单一统一配置（平票优先小 `w_bald`、大 `gamma_slow`、大 `gamma_fast`、小 `lr_fast`）；
   - `gated_passive`：同参，改为被动 1/5 定期查询（隔离主动查询净增益）；
   - `gated_uncert`：同参，改为 `w_bald = 0` 且关闭影子突发（隔离闭式 BALD 认知分歧净增益）；
   - `gated_nosk`：同参，设 `max_skills = 0`（隔离稀缺延迟下技能库净增益）；
   - `gated_off`：同参，设 `gate_enabled = False`（逐比特等价审计）。
4. **全量即时上限锚点**：`oracle_full_100`（E006 选定 `GatedStream`，100% 即时标签 $\Delta = 0$，量化 5× 标签削减与延迟后的恢复比例）。

---

## 5. 预注册通过判据（全部满足方判 `PASS`）

以逐前对数损失（Log-Loss / NLL，越低越好）为主指标，在独立两流无重叠块（`elec` 88 块 + `weather` 60 块）上计算精确分块配对 95% CI（独立两流宏标准误 $\mathrm{SE}_{\text{macro}} = \frac{1}{2}\sqrt{\mathrm{SE}_e^2 + \mathrm{SE}_w^2}$）：

- **C0（锚点与预算底线）**：严格满足全流 `≤ 20.0%` 与单块令牌桶上限，且在 `elec` 与 `weather` 两流上对数损失与准确率均严格优于 `majority_20` 和 `persistence_20`。
- **C1（击败被动跨流强基线 `online_periodic_shared`）**：宏平均 $\Delta\mathrm{LL}$ 的 95% CI 上界 `< 0.0`，且 `elec` 与 `weather` 两流点估计均 `< 0.0`。
- **C2（击败主动不确定性跨流强基线 `online_uncert_shared`）**：宏平均 $\Delta\mathrm{LL}$ 的 95% CI 上界 `< 0.0`，且任一单流退化不超过 `+0.002`。
- **C3（门控架构上的主动查询净收益：`gated_active` vs `gated_passive`）**：宏平均 $\Delta\mathrm{LL}$ 的 95% CI 上界 `< 0.0`，且任一单流退化不超过 `+0.002`。
- **C4（稀缺延迟下情景技能库净收益：`gated_active` vs `gated_nosk`）**：宏平均 $\Delta\mathrm{LL}$ 的 95% CI 上界 `< 0.0`，且任一单流退化不超过 `+0.002`。

同时如实报告 `gated_active` 相对 `gated_uncert`（纯 BALD 增量）与 `online_uncert_per_stream`（按流特调主动基线）的精确配对区间、准确率与 Brier 权衡，无论正负如实归档。
