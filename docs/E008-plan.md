# E008 冻结实验方案：双通道解耦无偏路由、在线 Platt 校准与三真实流延迟主动学习

> **状态**：冻结（本文件与 `genesis/protocol8.py`、`data/e008/` 先于任何 E008 实现与测试代码独立提交）。
> **隔离纪律**：机制设计与参数网格仅在三条真实流最前端的隔离沙盒分片（`elec[0:5760)`、`weather[0:3159)`、`airlines[0:6000)`）探索定型，严禁触碰 DEV 与 TEST。其中 `airlines` 为 E001–E007 从未接触的全新真实领域，与 `elec`/`weather` 的 E007 确认性验证共同构成三域 **81,792 保留步（238 块）** 一次性评测。

---

## 1. 针对 E007 负结果双根因的精确理论修复

E007（DAY 008，总判定 FAIL）定位出延迟 20% 主动学习失败的两项根因：(1) 延迟下快遗忘网格 `gamma_fast ≤ 0.82` 过拟合过期相位；(2) 未加权主动边界采样造成类不平衡截距偏移并污染 Fixed-Share 贝叶斯门控路由。E008 提出两项零额外假设、仍严守 `≤ 512 B` 状态上限的修复：

1. **延迟适配中慢时间尺度谱**：将 `gamma_fast` 网格上移至延迟稳健区间 `{0.88, 0.94}`（配套 `gamma_slow ∈ {0.992, 0.997}`，`lr_fast ∈ {0.8, 1.2}`，`lr_slow = 0.5`）。
2. **双通道解耦主动学习与 2 参数无偏探针 Platt 校准（`DecoupledCalibratedGated`）**：
   - **通道 A（确定性无偏探针通道，`probe_period = 10`，占总流 10% = 一半预算）**：严格按 `t % 10 == 0` 无偏采样，**独占负责更新**：
     - Fixed-Share 贝叶斯门控权重 $\pi_t$（彻底杜绝选择偏差污染专家路由）；
     - 校准惊讶 CUSUM 漂移监控；
     - **2 参数在线 Platt 逻辑回归校准器** $\hat{p}_t^{\text{cal}} = \sigma(a_{\text{cal}} \operatorname{logit}(\hat{p}_t) + b_{\text{cal}})$（以 `cal_gamma = 0.985, lr = 0.5, pull = 0.005` 温和锚向恒等变换 $(1, 0)$，以极低方差消除不平衡流上主动边界采样导致的截距与温度偏差）；
     - 同时更新 `(w_fast, w_slow)`。
   - **通道 B（主动 BALD + 不确定性通道，占剩余 10% 预算）**：按 $S(x_t) = U(\hat{p}_t^{\text{cal}}) + w_{\text{bald}} I_{\text{BALD}}(x_t)$ 经确定性令牌感知阈值控制器筛选高认知分歧样本，**仅用于更新专家权重 `(w_fast, w_slow)`，绝不触碰门控后验 $\pi_t$ 与校准器 $(a_{\text{cal}}, b_{\text{cal}})$**。
3. **512 B 紧凑状态编码（`b"G8"`, 版本 `1`）**：将 4 槽冻结技能库权重以 `int16`（`Q = 2048`，分辨率 `4.88×10⁻⁴`）量化打包，使包含校准器 `(a, b, h_a, h_b)` 在内的最坏情形状态字节数为 `weather = 443 B`、`airlines = 403 B`、`elec = 363 B`，全部严格 `≤ 512 B`。

---

## 2. 三大真实领域数据流（双 SHA-256 固化）

| 数据流 | 领域与特征 | 延迟 $\Delta$ | SANDBOX（仅探索） | DEV（仅 `select()`） | HELD-OUT TEST（一次性） | 评估分块 |
|---|---|---:|---:|---:|---:|---|
| `elec` | 澳洲 NSW 电力市场（6 维，E007 确认验证） | `12`（6h） | `[0, 5760)` | `[5760, 11520)` | `[11520, 45312)`（`33,792` 步） | `88 × 384` |
| `weather` | 美国 NOAA 50 年降雨（8 维，E007 确认验证） | `7`（7d） | `[0, 3159)` | `[3159, 6159)` | `[6159, 18159)`（`12,000` 步） | `60 × 200` |
| `airlines` | **全新未见**美国商业航班延误（7 维，`data/e008/airlines_48k.csv.gz`） | `30` 航班 | `[0, 6000)` | `[6000, 12000)` | `[12000, 48000)`（`36,000` 步） | `90 × 400` |

所有 12 个预算受限模型共用严格令牌桶（$B = 0.20$，`init = 1.0`，`burst = 8.0`），单块查询数 $\le \lfloor 0.20 L \rfloor + 8$、全流总查询数 $\le \lfloor 0.20 N \rfloor + 1$。

---

## 3. 13 模型三锚点、公平校准对照与外科消融

- **下界（20% 延迟定期）**：`majority_20`、`persistence_20`。
- **强简单基线（同等 24 组 DEV 网格 `lr ∈ {0.5, 1.0, 1.5}` × `gamma ∈ {0.78, 0.86, 0.92, 0.96, 0.98, 0.992, 0.996, 0.999}`）**：
  - `online_periodic_shared`（被动 1/5，跨三流 DEV 宏平均选参）；
  - `online_uncert_shared`（经典未校准不确定性主动基线，`probe_period = 10`）；
  - **`online_cal_uncert_shared`**（**公平校准强基线**：赋予单时间尺度不确定性模型完全相同的 2 参数无偏探针 Platt 校准器，杜绝“仅因校准器获胜”的混杂因素）；
  - `online_periodic_per_stream`（按三流分别独立调参的被动基线）。
- **核心候选与 5 项外科消融（同等 24 组 DEV 网格 `lr_fast ∈ {0.8, 1.2}` × `gamma_fast ∈ {0.88, 0.94}` × `gamma_slow ∈ {0.992, 0.997}` × `w_bald ∈ {1.5, 3.0, 4.5}`）**：
  - `gated_decoupled`（完整机制，跨三流 DEV 宏平均选单一统一配置）；
  - `gated_nocal`（仅设 `use_cal = False`，隔离无偏 Platt 校准器净收益）；
  - `gated_passive`（同参改被动 1/5 定期采样，隔离主动查询净收益）；
  - `gated_uncert`（同参设 `w_bald = 0` 关闭 BALD，隔离闭式 BALD 净收益）；
  - `gated_nosk`（同参设 `max_skills = 0`，隔离 `K=4` 情景技能库净收益）；
  - `gated_off`（同参设 `gate_enabled = False`，全 TEST 81,792 步逐比特等价于未校准 `DetActiveDiagNewton(uncert)`）。
- **全量即时上限参照**：`oracle_full_100`（E006 `GatedStream`，100% 即时标签 $\Delta = 0$）。

---

## 4. 预注册通过判据（全部满足方判 `PASS`）

三真实流物理独立，宏平均配对差 $\hat{\Delta}_{\text{macro3}} = \frac{1}{3}(\hat{\Delta}_e + \hat{\Delta}_w + \hat{\Delta}_a)$，精确独立标准误 $\mathrm{SE}_{\text{macro3}} = \frac{1}{3}\sqrt{\mathrm{SE}_e^2 + \mathrm{SE}_w^2 + \mathrm{SE}_a^2}$：

- **C0（锚点与预算底线）**：三流严格满足 `≤ 20.0%` 与单块令牌桶上限，且在 `elec`、`weather`、`airlines` 三流上对数损失与准确率均严格优于 `majority_20` 和 `persistence_20`。
- **C1（修复 E007 C1：击败被动跨流强基线 `online_periodic_shared`）**：三流宏平均 $\Delta\mathrm{LL}$ 的 95% CI 上界 `< 0.0`，且任一单流退化不超过 `+0.005`。
- **C2（修复 E007 C2：击败经典与校准双主动基线）**：三流宏平均 $\Delta\mathrm{LL}$ 相对未校准 `online_uncert_shared` 95% CI 上界 `< 0.0`，且相对公平校准 `online_cal_uncert_shared` 宏平均点估计 $\le 0.0$。
- **C3（无偏探针 Platt 校准器因果价值：`gated_decoupled` vs `gated_nocal`）**：三流宏平均 $\Delta\mathrm{LL}$ 的 95% CI 上界 `< 0.0`。
- **C4（三域稀缺延迟情景技能库价值：`gated_decoupled` vs `gated_nosk`）**：三流宏平均 $\Delta\mathrm{LL}$ 的 95% CI 上界 `< 0.0`，且任一单流退化不超过 `+0.002`。

同步如实报告 `gated_decoupled` 相对 `gated_passive`、`gated_uncert`、`online_cal_uncert_shared` 完整 CI 与 `online_periodic_per_stream` 的精确结果，正负均如实归档。
