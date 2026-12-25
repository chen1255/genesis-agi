# E013 冻结实验方案：8 KB 四域真实世界多分类 1-Bit 上下文老虎机（维度不变快/慢岭精度 + 通用零偏草图 + 自退火 UCB 与漂移 ε 脉冲）

> **方法论冻结声明**：本方案与 [genesis/protocol13.py](../genesis/protocol13.py) 及 [data/e013/gasdrift_13910.csv.gz](../data/e013/gasdrift_13910.csv.gz) 在任何 E013 模型实现与测试编写之前作为独立提交冻结。所有架构与常数均仅基于四域隔离沙盒（`covtype [0:6000)`、`rialto [0:5000)`、`insects [0:6000)`、`gasdrift [0:1910)`）与纯合成死臂锁定流 `make_synth_lockout` 推导，**零触碰任何真实 DEV 或 TEST 样本**。评测后无论总判定为 PASS 还是 FAIL，均严格按本冻结方案如实归档、永不事后调参。

---

## 1. 科学问题与从 E012 推导出的第一性原理修复

[DAY 013（E012）](DAY013.md) 在三域 72,000 步 1-bit 评测上暴露了两项可精确建模的物理缺陷：
1. **高维固定岭先验导致的初始步长过冲与高噪平台方差**：在无尺度缩放的对角 Fisher-Newton 更新 $\Delta W_{kj} \propto \text{lr} \cdot g_k / (H_{kj} + \lambda)$ 中，固定 $\lambda = 1$ 在低维 `covtype`（$D=13$）表现尚可，但在高维 `insects`（$D=34$，`Quad+RFF12` 高达 $D=79$）与 `gasdrift`（$D=33$）上使首步对数几率跃迁 $\Delta z \propto \|\phi\|^2 / \lambda \approx 34\text{--}79$ 剧烈过冲并诱发饱和死臂；且原 `LinSlow`（`lr=0.9, lam=1.0`）在高贝叶斯重叠平台方差过大。
2. **突变后死臂锁定与 `PH-UCB` 过度静音**：E012 中 `PH-UCB (τ=3.5)` 使 `rialto` 89% 时间完全关闭探索而落后恒定 UCB（`59.50% vs 60.02%`）；同时纯确定性/纯 Hessian UCB 在 `INSECTS` 骤变后无法复活概率已压至 $10^{-4}$ 的锁死臂。
3. **纯连续特征流上的实体草图空键浪费**：E012 的整数哈希 `BanditEntitySketchPosOnly` 在纯连续浮点流（`insects`、`gasdrift`）上键集为空，使 `EntSlow` 退化为额外线性专家而非真正的非参数直方图表示。

E013 在保持完全相同的 **8,192 B（8 KB）可恢复二进制状态硬帽（`b"GD"` v1，峰值 `7,586 B`）** 下，提出三项正交、零领域标识的第一性原理升级：
1. **对称维度感知快/慢岭精度（Dimension-Aware Fast/Slow Ridge Precision）**：
   - **快跟踪对（`LinFast`, `ContFast`）**：采用亚线性 $\sqrt{D/16}$ 岭精度（$\lambda_{\text{lf}} = 1.0\sqrt{D_L/16}$，$\lambda_{\text{cf}} = \lambda_0\sqrt{D_C/16}$，$\gamma = 0.95 / 0.96$），兼顾 10 臂 `rialto` 的敏捷跟踪与维度平稳性；
   - **保守慢锚点对（`LinSlow`, `ContSlow`）**：采用全线性 $(D/16)$ 岭精度与低方差步长（`lr_ls = 0.60, g_ls = 0.996, lam_ls = 1.25 * (D_L/16)`；`lr_cs = 0.65 * lr_nl, g_cs = 0.995, lam_cs = lam0_nl * (D_C/16)`），在高维高噪平台自动兜底并消除首步过冲。
2. **通用零偏仅命中草图（`UniversalPosOnlySketch`, `M = 64` 桶）**：严格仅在验证命中 `r_t == 1` 时写入计数（零 `r_t = 0` EM 幻觉偏差）；若输入含离散整数特征（`covtype`, `rialto`）则执行精确双哈希；若输入全为连续浮点特征（`insects`, `gasdrift`），则自动回退到因果标准化特征的 9 档分箱 `round(1.5 * z_j) ∈ [-4, 4]` 非参数对数提升（Naive-Bayes density-ratio）草图，零额外字节。
3. **自退火恒定 Hessian UCB + Page-Hinkley 漂移触发 ε 脉冲（`UCB + PH-ε`）**：
   - 恒定保持自退火对角 Fisher UCB（`c_ucb > 0`，不再因 PH 静音而饿死 `rialto` 稳态探索）；
   - 仅当自居中 Page-Hinkley 检测到真实漂移损失突增（`ph_cusum > PH_TAU_ON = 2.5`）时，平滑叠加极小均匀随机探针 $\varepsilon_t = \varepsilon_{\text{drift}} \cdot \text{clip}\big(\frac{\text{ph} - 2.5}{3.5}, 0, 1\big)$（平稳段严格 `0%`，突变期最高 `3%`）以破除死臂锁定；并由 DEV 在 `eps_drift ∈ {0.0, 0.03}` 中诚实选择。

---

## 2. 四域真实世界多分类流（81,600 保留步 / 204 块，含全新未见第 4 域 `gasdrift`）

| 数据集 | 物理领域 | `C` | `d` | SANDBOX | DEV | HELD-OUT TEST（块 × 400） |
|---|---|---:|---:|---:|---:|---:|
| `covtype` | 美国林务局森林植被生态（跨行 15,120 区划突变） | 7 | 12 | `[0, 6000)` | `[6000, 12000)` | `[12000, 36000)` = **60 × 400 = 24,000** |
| `rialto` | 威尼斯里亚托桥 20 日视觉 RGB 漂移（帧内置乱） | 10 | 27 | `[0, 5000)` | `[5000, 10000)` | `[10000, 30000)` = **50 × 400 = 20,000** |
| `insects` | 光学激光昆虫振翅（跨 5 次真实温度骤变） | 6 | 33 | `[0, 6000)` | `[6000, 12000)` | `[12000, 40000)` = **70 × 400 = 28,000** |
| **`gasdrift`（全新未见）** | **UCI 36 个月金属氧化物化学传感器中毒漂移（跨 Batch 10 断电老化）** | **6** | **32** | **`[0, 1910)`** | **`[1910, 4310)`** | **`[4310, 13910)` = 24 × 400 = 9,600** |
| **合计** | **生态 + 视觉 + 声学昆虫 + 分析化学（4 异构物理域）** | **6–10** | **12–33** | **18,910** | **19,400** | **204 块 = 81,600 步（严格 1-bit）** |

---

## 3. 对称 12 配置 DEV 网格与公平对照模型（14 个模型）

所有 5 个调参上下文老虎机家族均严格拥有 **12 个 DEV 候选配置**（优化四域宏-4 平均回报），且所有公平升级同步授予对应基线：
1. `noncontextual_ucb`（下界）：无上下文 Beta-Bernoulli UCB。
2. `lin_eps_shared`（经典线性 ε-greedy，12 配置）：`lr ∈ {0.6, 1.0, 1.4} × gamma ∈ {0.985, 0.995} × eps ∈ {0.02, 0.05}`，`lam = 1.0`。
3. `lin_ucb_shared`（经典线性 UCB，12 配置）：`lr ∈ {0.8, 1.2} × gamma ∈ {0.985, 0.995} × c_ucb ∈ {0.0, 0.4, 0.8}`，`lam = 1.0`。
4. `gated_lin_bandit`（公平升级：双时间尺度维度感知线性门控 + 同款 `UCB + PH-ε`，12 配置）：`lr_lf ∈ {0.8, 1.2} × gamma_lf ∈ {0.92, 0.96} × (c_ucb, eps_drift) ∈ {(1.2, 0.0), (1.2, 0.03), (0.8, 0.03)}`（内置完全相同的保守 `LinSlow`）。
5. `nl_ucb_shared` & `nl_ucb_per_stream`（公平升级：联合 `Quad+RFF12 + UniversalPosOnlySketch` + 维度缩放岭 $\lambda_0\sqrt{D/16}$，12 配置）：`lr ∈ {1.0, 1.3} × lam0 ∈ {1.5, 2.5} × c_ucb ∈ {0.0, 0.5, 1.0}`。
6. **`gated_modrep_dim`（核心候选，单一跨四域配置，12 配置）**：`lr_nl ∈ {1.0, 1.3} × lam0_nl ∈ {1.5, 2.0} × (c_ucb, eps_drift) ∈ {(1.2, 0.0), (1.2, 0.03), (0.8, 0.03)}`。
7. **6 项外科消融 + 1 项全反馈理论上限**（全部继承 `gated_modrep_dim` 选出的 DEV 配置）：
   - `gated_off`（关闭门控，须在全部 81,600 步与 `SingleBanditSoftmaxDim(lr=1.0, gamma=0.95, lam=sqrt(D_L/16), c_ucb, eps_drift)` 逐比特等价）；
   - `gated_greedy`（`c_ucb = 0.0, eps_drift = 0.0`）；
   - `gated_no_eps`（`eps_drift = 0.0`，纯恒定 UCB，隔离 PH 漂移 ε 脉冲效应）；
   - `gated_int_sketch`（`univ_sketch = False`，仅整数哈希 `PosOnly`，隔离连续 z-分箱回退在 `insects`/`gasdrift` 上的效应）；
   - `gated_nocont`（移除 `Quad+RFF12`）；
   - `gated_noent`（移除 `UniversalPosOnlySketch`）；
   - `full_feedback_modrep`（每步观测真实 $y_t$ 的全反馈参照上限）。

---

## 4. 预注册通过判据（全部 5 项须同时满足，零事后修改）

所有统计检验基于 400 步块配对差值（`gated_modrep_dim − baseline`，正值有利于 `gated_modrep_dim`，95% 区间 $z = 1.96$）；四域宏-4 标准误采用独立域合成 $\text{SE}_{\text{M4}} = \frac{1}{4}\sqrt{\sum_{i=1}^4 \text{SE}_i^2}$：
- **C0（8 KB 状态硬帽 + 四域全面领先下界与经典线性基线）**：全部 13 个老虎机模型在 4 域每步峰值状态 `≤ 8,192 B`；且 `gated_modrep_dim` 在**全部 4 条流**上均高于 `noncontextual_ucb`、`lin_eps_shared` 与 `lin_ucb_shared`。
- **C1（多表示模块化超越公平升级后的 `gated_lin_bandit`）**：宏-4 配对 ΔReward 的 95% CI 下界 `> 0`，在至少 3 条流上点估计 `> 0`（其中全新未见 `gasdrift` 须独立 `> 0`），且**无任意单流退化超过 `0.5 pp`**。
- **C2（模块化并联超越公平升级后的联合非线性 `nl_ucb_shared`）**：宏-4 配对 ΔReward 的 95% CI 下界 `> 0`，且无任意单流退化超过 `1.0 pp`。
- **C3（`Quad+RFF12` 连续非线性外科消融 vs `gated_nocont`）**：宏-4 与 `covtype` 配对 ΔReward 的 95% CI 下界均 `> 0`。
- **C4（`UniversalPosOnlySketch` 通用零偏草图外科消融 vs `gated_noent`）**：宏-4 配对 ΔReward 的 95% CI 下界 `> 0`，且 `rialto` 点估计 `> 0`。

---

## 5. 独立审计与零依赖要求
- 纯 Python 3.12 标准库，零第三方依赖；
- 必须通过 3 部独立审计：(1) `runs.csv`（204 × 14 = `2,856` 行）独立重算 `summary.txt` 逐字节一致；(2) 全量 `81,600 / 81,600` 保留步 `gated_off` 逐比特等价；(3) `python3 -m genesis.e013 --check` 二次只读复现逐字节一致与 `--bench` 单步耗时报告。
