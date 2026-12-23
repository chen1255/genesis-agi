# Genesis AGI · 哥本哈根

开源自适应认知引擎研究项目。当前版本 v0.3.0 包含在线二元预测基准与两代自适应记忆实验（E001–E003），尚未实现通用智能、知识迁移或自主规划。

**当环境变化时，保留多少旧经验才有用？** 假设你在猜下一次抛硬币的结果。硬币开始时偏向一面，中途可能换成偏向另一面的硬币。模型不知道有没有换，只能在每次猜完后看答案。

## DAY 003 · 第二代自适应记忆与等预算对照

在统一 80 字节可恢复二进制状态上限下，带误差证据门槛的第二代策略（`v2`，开发集选出门槛 8）相对最佳固定窗口 51，突变后 40 步提高 4.6750 个百分点（`[+3.7519, +5.5981]`），稳定全程仅损失 0.2475 个百分点（≤ 1.0 上限），**通过主判据**。但其突变早期仍低于固定 21（−5.2000 个百分点），处于帕累托前沿而非全面支配。

[实验记录与复现](docs/DAY003.md) · [冻结方案](docs/E003-plan.md) · [逐种子结果](results/e003/runs.csv)

在项目根目录运行 `python3 -m genesis.e003`。仅使用 Python 标准库。

## DAY 002 · 自适应记忆初筛

模型根据过去的预测错误在 5、21、51 次经验之间切换。相对开发集选出的固定 51 窗口，突变后 40 步准确率提高 8.825 个百分点，稳定期损失 1.919 个百分点，超过预设上限。**初筛未通过**。固定 21 在这两项上都略高于动态模型。

[实验记录与复现](docs/DAY002.md) · [冻结方案](docs/E002-plan.md) · [逐种子结果](results/e002/runs.csv)

在项目根目录运行 `python3 -m genesis.e002`。仅使用 Python 标准库。

## DAY 001 · 手机上复现

1. 用 Safari 打开 [在 Colab 中运行](https://colab.research.google.com/github/chen1255/genesis-agi/blob/main/Genesis_DAY001.ipynb)，登录 Google。如无法直接打开，下载仓库里的 [笔记本](Genesis_DAY001.ipynb)，在 [Colab](https://colab.research.google.com/) 选择 File → Upload notebook 并选取文件。
2. 查看代码，使用默认 CPU。选择 Runtime → Run all，或按顺序点四个 ▶。无需密钥、GPU、云盘挂载或额外安装。
3. 确认输出含 6 项测试、OK 和「与 DAY 001 基准一致」。首先比较 stable early 和 switch early。

## 第一次实验

每个条件 100 条序列，每条 400 步，规则可能在第 201 步反转。下表仅统计第 201 至 240 步。每行每种策略有 4,000 次预测。

| 条件 | 固定猜 0 | 全部历史 | 最近 21 次 | 短记忆减全历史 |
|---|---:|---:|---:|---:|
| 规则保持 | 49.425% | 64.225% | 62.925% | −1.300 个百分点 |
| 规则反转 | 50.575% | 35.775% | 55.800% | +20.025 个百分点 |

短记忆在这次突变后更快摆脱旧规律，但在稳定条件下损失了精度。窗口大小由人指定。模型尚不能自行判断何时遗忘。详见 [实验记录](docs/DAY001.md)、[逐次运行数据](results/runs.csv) 和 [汇总](results/summary.txt)。

## DAY 001 · 本地复现

在项目根目录用 Python 3.12 运行，无第三方依赖。

```sh
python3 -m unittest discover -v
python3 -m genesis.experiment > results/summary.txt
python3 make_notebook.py
git diff --exit-code -- results Genesis_DAY001.ipynb
```

重新运行会覆盖基准输出。探索新参数请先建分支。最后一条命令无差异且退出码为 0，表示输出与提交版本一致。

## 项目文档

- [研究依据与实验日志](docs/DAY001.md)
- [架构、贡献规范与回滚](CONTRIBUTING.md)
- [研究路线图](ROADMAP.md)
- [MIT 许可证](LICENSE)
