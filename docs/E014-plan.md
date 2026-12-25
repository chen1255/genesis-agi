# E014 冻结实验方案：8 KB 四域真实多分类漂移流上的代价敏感选择性拒识与人机协同升级

> **方法论冻结声明**：本方案与 [genesis/protocol14.py](../genesis/protocol14.py) 在任何 E014 模型实现与测试编写之前作为独立提交冻结。所有架构选择与先验常数均仅基于四域隔离沙盒（`covtype [0:6000)`、`rialto [0:5000)`、`insects [0:6000)`、`gasdrift [0:1910)`）确定，**零触碰任何 DEV 或 TEST 样本**。评测后无论总判定为 PASS 还是 FAIL，均严格按本冻结方案如实归档、永不事后调参。

---

## 1. 科学问题与非对称代价 / 反馈交互协议

真实世界的非平稳多分类自主决策系统面临**非对称代价与混合反馈**：盲目自主执行在概念漂移期会导致高昂误判损失，而全部交由人工复核虽安全却成本高企。E014 在四域异构真实物理漂移流（`covtype`、`rialto`、`insects`、`gasdrift`，共 **81,600 保留步 / 204 块**）上建立严格因果的**选择性拒识与人机协同升级（Selective Abstention & Human-in-the-Loop Escalation）**协议：

每步 $t$，智能体观测特征 $x_t$ 后从扩展动作集 $\{0, \dots, C-1\} \cup \{\text{ABSTAIN}\}$ 中择一决策：
1. **自主执行 $a_t \in \{0, \dots, C-1\}$**：
   - 若命中（$a_t = y_t$）：**代价 = `0.00`**，获得 1-bit 命中反馈 `r_t = 1`（等价验证 $y_t = a_t$）；
   - 若误判（$a_t \ne y_t$）：**高额误判代价 = `1.00`**，且**仅获得 1-bit 失败反馈 `r_t = 0`**（绝不揭晓真实标签 $y_t$）。
2. **主动拒识 / 交由人工复核（`a_t = ABSTAIN`）**：
   - 支付温和**复核代价 $c_{\text{rej}} = 0.25$**（仅为误判代价的 `1/4`，对应 Chow 贝叶斯最优置信门槛 $\tau_{\text{Bayes}} = 1 - c_{\text{rej}} = 0.75$）；
   - 人工复核后返回**精确真实标签 $y_t$**，使全部专家与实体草图得以执行全标签精确更新，在概念漂移期实现「止损 + 主动加速修复」双赢。

**核心机制：16 字节零选择偏差在线 Platt 元校准器（`OnlinePlattCalibrator`）**：
无论智能体选择自主执行（直接观测 $r_t = \mathbb{I}[a_t^* = y_t]$）还是主动拒识（通过人工返回的 $y_t$ 计算 $\mathbb{I}[a_t^* = y_t]$），候选最优动作的精确二元正确性 $r_t^* \in \{0, 1\}$ 在 **100% 的步数上均被无偏观测**。因此，仅占 16 字节（`w0, w1, h0, h1` 四个 `float32`）的在线折扣对角牛顿逻辑元校准器：
$$\hat{p}_t = \sigma\big(w_0 + w_1 \cdot \operatorname{clip}(\operatorname{logit}(q_{\text{mix}}[a_t^*]), -6, 6)\big)$$
可在**零选择偏差**下实时追踪概念漂移导致的模型过自信/欠自信，并应用精确 Chow 贝叶斯规则：$\hat{p}_t \ge 0.75$ 则自主执行 $a_t^*$，否则 `ABSTAIN`。主干沿用 E013 验证成功的 **8 KB 维度感知 5 专家模块化架构**（`LinFast`/`LinSlow` + `Quad+RFF12` `ContFast`/`ContSlow` + 纯整数 `BanditEntitySketchPosOnly`，吸取 E013 `M=64` 碰撞诊断，避免在 32–33 维连续特征上强行全维哈希），硬状态上限仍为 `8,192 B`（`b"GE"` v1，峰值 `7,594 B`）。

---

## 2. 对称 12 配置 DEV 选参网格与三锚点对照（13 个模型）

所有 4 个调参家族均严格拥有 **12 个 DEV 配置**（在四域 19,400 DEV 步上最小化宏-4 平均每步代价），且公平将同款 16 字节在线无偏 Platt 元校准器授予所有线性与联合非线性基线：
1. `always_abstain`（下界锚点）：永远拒识，恒定代价 **`0.25000`**（0% 覆盖）。
2. `never_abstain_modrep`（无拒识对照）：同参数 `gated_modrep_abst` 永不拒识（100% 覆盖，纯 1-bit 老虎机，每错付 `1.0`）。
3. `lin_abst_shared`（单时间尺度线性 + 在线 Platt，12 配置）：`lr ∈ {0.6, 1.0, 1.4} × gamma ∈ {0.985, 0.995} × cal_gamma ∈ {0.985, 0.995}`。
4. `gated_lin_abst`（公平升级：维度感知双时间尺度线性门控 + 在线 Platt，12 配置）：`lr_lf ∈ {0.8, 1.2} × gamma_lf ∈ {0.92, 0.96} × cal_gamma ∈ {0.985, 0.992, 0.996}`。
5. `nl_abst_shared` & `nl_abst_per_stream`（公平升级：联合 `Quad+RFF12 + 整数 PosOnly` + 维度缩放岭 + 在线 Platt，12 配置）：`lr ∈ {1.0, 1.3} × lam0 ∈ {1.5, 2.5} × cal_gamma ∈ {0.985, 0.992, 0.996}`。
6. **`gated_modrep_abst`（核心候选，单一跨四域配置，12 配置）**：`lr_nl ∈ {1.0, 1.3} × lam0_nl ∈ {1.5, 2.0} × cal_gamma ∈ {0.985, 0.992, 0.996}`。
7. **5 项外科消融 + 1 项全标签理论上限**（全部继承 `gated_modrep_abst` 选出的 DEV 配置）：
   - `gated_off`（关闭门控，须在全部 81,600 步与 `SingleAbstainSoftmax(lr=1.0, gamma=0.95, lam0=1.0, dim_scaled=True, cal_gamma=cal_gamma)` 逐比特等价）；
   - `gated_chow_raw`（移除在线 Platt 元校准，使用原始未校准 `q_mix[a*] >= 0.75`）；
   - `gated_epi_js`（3 参数元校准器，额外加入归一化专家间 Jensen-Shannon 认知分歧 $I_{\text{JS}} = (H(q_{\text{mix}}) - \sum w_i H(q_i)) / \ln C$）；
   - `gated_nocont`（移除 `Quad+RFF12`）；
   - `gated_noent`（移除纯整数 `BanditEntitySketchPosOnly`）；
   - `oracle_full_abst`（理论上限：即使自主执行也免费观测每步精确 $y_t$）。

---

## 3. 预注册 5 项通过判据（主指标：每步平均代价 Cost，越低越好）

所有统计检验基于 400 步块配对差值 $\Delta\text{Cost} = \text{Cost}(\text{gated\_modrep\_abst}) - \text{Cost}(\text{ref})$（**负值有利于候选**，95% 置信区间 $z = 1.96$，独立域合成 $\text{SE}_{\text{M4}} = \frac{1}{4}\sqrt{\sum_{i=1}^4 \text{SE}_i^2}$），须同时满足全部 5 项：
- **C0（8 KB 硬帽 + 四域全面超越三类下界锚点）**：全部 12 个因果模型在四域每步峰值状态 `≤ 8,192 B`；且 `gated_modrep_abst` 在**全部 4 条流**上的平均代价均严格低于 `always_abstain (0.25)`、`never_abstain_modrep` 与 `lin_abst_shared`。
- **C1（超越公平升级 `gated_lin_abst`）**：宏-4 配对 $\Delta\text{Cost}$ 的 95% CI 上界 `< 0`，在至少 3 条流上点估计 `< 0`，且无任意单流退化超过 `+0.003`。
- **C2（模块化并联超越公平升级联合非线性 `nl_abst_shared`）**：宏-4 配对 $\Delta\text{Cost}$ 的 95% CI 上界 `< 0`，且无任意单流退化超过 `+0.005`。
- **C3（在线无偏 Platt 元校准超越原始 Chow `gated_chow_raw`）**：宏-4 配对 $\Delta\text{Cost}$ 的 95% CI 上界 `< 0`，且宏-4 校准 Brier 分数严格降低（`brier_cand < brier_raw`）。
- **C4（双非线性表示外科消融：连续 `Quad+RFF12` 与纯整数 `PosOnly EntitySketch` 均显著降低代价）**：相对 `gated_nocont` 的宏-4 与 `covtype` 95% CI 上界均 `< 0`，**且**相对 `gated_noent` 的宏-4 与 `rialto` 95% CI 上界均 `< 0`。

---

## 4. 独立审计与零依赖要求
- 纯 Python 3.12 标准库，零第三方依赖；
- 必须通过 3 部独立审计：(1) `runs.csv`（204 × 13 = `2,652` 行）独立重算 `summary.txt` 逐字节一致；(2) 全量 `81,600 / 81,600` 保留步 `gated_off` 逐比特等价；(3) `python3 -m genesis.e014 --check` 二次只读复现逐字节一致与 `--bench` 单步耗时基准。
