# 研究路线图

## 方法论硬性要求

1. **两阶段隔离**：新实验均先在隔离沙盒（种子 `9000–9049`）验证机制与边界，再单独提交冻结协议与参数模块，最后在全新未接触的 DEV/TEST 种子上一次性评测并如实归档正负结果。
2. **三锚点对照**：从 E004 起，所有实验均须同步报告三类锚点——**下界基线**（无上下文/从零开始/随机打乱经验）、**开发集调参的强简单基线**（如直接续训 `naive_transfer` 或滑动/衰减基线），以及**理论上限 Oracle**（知晓真实规则或任务边界），以帕累托前沿而非单一指标评估机制价值。
3. **只读可复现性与零依赖**：仅使用 Python 3.12 标准库；已归档实验（E001 起）须保持逐字节可复现，由 `--check` 只读模式与 CI 持续守护。

## 阶段规划

| 阶段 | 工作与三锚点对照 | 通过条件 / 结果 |
|---|---|---|
| DAY 001 · [E001](docs/DAY001.md) 已完成 | 恒定预测、全历史、长度 21 的滑动窗口 | 两种条件逐种子可复现，测试覆盖时间顺序与重放 |
| DAY 002 · [E002](docs/DAY002.md) 已完成（负结果归档） | 在稳定、突变、渐变、A→B→A 流上比较窗口 5/21/51、指数衰减、全历史与动态选择器 | 突变早起 +8.825 pp，稳定损失 1.919 pp 超过 1.0 pp 上限，初筛未通过 |
| DAY 003 · [E003](docs/DAY003.md) 已完成（通过主判据，帕累托权衡） | 统一 80 字节状态预算下对比第二代证据重置（`v2`）、未压缩 ADWIN、固定 5/21/51、指数衰减、E002 动态模型与取消门槛消融 | 通过主判据（突变后 40 步相对固定 51 为 +4.675 pp，95% 下界 +3.752 > 0；稳定损失 0.248 pp ≤ 1.0 pp）；突变早期未优于固定 21，不声称全面领先 |
| DAY 004 · [E004](docs/DAY004.md) 已完成（4 项主判据通过 3 项，总判定 FAIL） | 消除 12 维 4 源任务特征曝光不对称与 `revisit` 均值红利，统一 256 字节可恢复二进制状态上限，三锚点对照：下界（`nocontext`、`scratch`、`shuffled`）、DEV 调参强简单基线（`naive_transfer`）、理论上限（`oracle`）、无技能库消融（`gated_nosk`）与核心候选（`gated_memory`） | C1 `related vs scratch`（+3.34 pp，下界 +2.31）PASS；C2 `related vs shuffled`（+5.40 pp，下界 +4.29）PASS；C4 `revisit vs naive_transfer`（+2.13 pp，下界 +1.14；vs `gated_nosk` +2.89 pp）PASS；C3 `inverted vs naive_transfer` 点估计 +0.41 pp 但 95% 下界 −0.25 < 0，按冻结规则总判定 FAIL，如实归档 |
| DAY 005 · [E005a](docs/DAY005.md) 已完成（4 项主判据全通过，PASS，附 `unrelated` 权衡） | 4 臂 × 6 维正单纯形真部分反馈上下文老虎机（每步仅观测所选臂回报），统一 512 字节可恢复二进制状态上限，融入 E004 诊断两项改进（技能库 `ln(K+1)` 多重检验校正 + 切换晋升清零 `n_fast` 重启 UCB 探索），三锚点对照：`random`/`nocontext`/`shuffled`/`scratch`、DEV 调参 `naive_transfer`、`oracle`、`gated_nosk` 与 `gated_memory` | 4/4 主判据 PASS（前 40 步期望遗憾越低越好）：C1 `related vs scratch`（−3.43，上界 −3.07）、C2 `related vs shuffled`（−4.44，上界 −4.07）、C3 `inverted vs naive_transfer`（−0.84，上界 −0.41）、C4 `revisit vs naive_transfer`（−2.31，上界 −1.87；vs `gated_nosk` −2.98）；同时如实归档 `unrelated` 相对 `naive_transfer` 退化 `+1.44` 与全 120 步落后边界已知 `scratch` 的权衡 |
| DAY 006 · [E005b](docs/DAY006.md) 已完成（4 项三指标主判据全通过，PASS） | 3 × 6 环面三区域非平稳网格（动作改变状态、模拟内 6 步值迭代规划），统一 640 字节可恢复二进制状态上限，三锚点对照：`random`/`model_free`/`scratch`/`shuffled`、强简单基线（`static_table` 与 DEV 调参 `decay_table`）、`oracle`、`gated_nosk` 与按区域模块化门控世界模型 `gated_world`（峰值 546 B） | 4/4 主判据 PASS：C1 `related` 回报超 `scratch`（+0.90）与 `shuffled`（+1.73）；C2 `inverted` 超 `decay_table`（+0.41，下界 +0.031）；C3 `revisit` 超 `decay_table`（+1.21；vs `gated_nosk` +0.82）；C4 宏平均未见 1 步 NLL −0.181（194/0/6）、5 步 rollout TV −0.096（198/0/2）；`unrelated` 亦全面正收益（+0.79）。同时如实记录全程 120 步落后于边界已知 `scratch` 及主动规划覆盖偏差 |
| DAY 007 · [E006](docs/DAY007.md) 已完成（非合成现实任务出口，5/5 判据 PASS，附校准权衡） | 脱离纯合成序列，固化两项公开无隐私真实流（澳洲 NSW 电力 `elec` 33,792 保留步 + 美国 NOAA 50 年气象 `weather` 12,000 保留步，双 SHA-256 校验），严格时间切分 + 512 B 状态上限，三锚点对照：`majority`/`persistence`/`nocontext`、`static_linear`/跨流共享 `online_linear_shared`/按流特调 `online_linear_per_stream`、`oracle_static`/`oracle_block`、`gated_nosk`、`gated_off` 与单一统一配置 `gated_stream`（峰值 491 B） | 5/5 主判据 PASS（逐前对数损失越低越好）：C0 全面优于下界与静态线性；C1 `elec vs shared`（−0.03135，76/0/12，准确率 +1.31 pp）；C2 `weather vs shared`（−0.01491，49/0/11）；C3 宏平均优于按流特调 `online_linear_per_stream`（0.33273 vs 0.34686，−0.01413；`weather` +0.00147 统计无差）；C4 情景技能库 `K=4 vs K=0` 宏平均净降 −0.00436（`elec` −0.00545 57/0/31、`weather` −0.00327 37/0/23 两流独立显著）。如实记录相对按流特调基线约 −0.40 pp 准确率权衡、`weather` 距分块 Oracle 差距与 3.5× 耗时代价 |
| DAY 008 · [E007](docs/DAY008.md) 已完成（现实流延迟部分反馈与 20% 主动查询，负结果归档，2/5 PASS，总判定 FAIL） | 在 E006 真实流上叠加 20% 令牌桶标注预算与到达延迟（`elec` 12 步 = 6h，`weather` 7 步 = 7d），保持 ≤ 512 B 状态上限，对照被动定期 `online_periodic_shared`、不确定性主动 `online_uncert_shared`/`per_stream`、4 项消融（`gated_passive`/`gated_uncert`/`gated_nosk`/`gated_off`）与 100% 即时参照 `oracle_full_100` | 按冻结规则如实判 FAIL（C0 & C4 PASS；C1 `+0.0108`、C2 `+0.0089`、C3 `+0.0053` FAIL）。同时获得两项高价值正证据与双根因诊断：稀缺延迟下 `K=4` 技能库增益放大 4.2×（C4 宏平均 −0.01828，`elec` −0.03322，61/0/27），闭式 BALD 显著优于纯不确定性（宏平均 −0.01389，`weather` −0.01430）；根因系 6h 延迟令 `gamma_fast ≤ 0.82` 过拟合过期相位，且无重要度加权的主动查询污染 Fixed-Share 门控路由 |
| E008 · 延迟适配与解耦无偏路由 / 现实流非线性表示 | 基于 E007 诊断：一方面验证「延迟自适应时间尺度 + 无偏探针/截断 IWAL 门控路由解耦」能否修复延迟主动学习负结果；另一方面探索有限字节预算下的因果非线性特征与现实多分类漂移流 | 坚持隔离沙盒 → 独立冻结 → 一次性评测与如实归档原则 |

每阶段保留失败记录。优先使用免费 CPU 与标准库，只有已记录的真实瓶颈才触发资源评估；付费运行前单独确认预算。
