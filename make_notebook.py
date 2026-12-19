"""Build an offline notebook from the same source as the CLI."""
import json
from pathlib import Path

cells = []


def cell(kind, text):
    item = dict(cell_type=kind, metadata={}, source=text.strip().splitlines(True))
    if kind == "code":
        item.update(outputs=[], execution_count=None)
    cells.append(item)


def inline(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.startswith("from genesis."))


cell("markdown", """# Genesis AGI · DAY 001
**问题**　当规律变了，旧经验还值得保留吗？

选择「运行时 / Runtime」→「全部运行 / Run all」。也可以从上到下点每个代码框左侧的 ▶。使用默认 CPU，无需安装、挂载云盘或填写密钥。

每一步先猜 0 或 1，再揭晓答案。前 200 步中某个数字出现的概率为 65%。后 200 步，stable 保持原样，switch 交换两个数字的概率。模型看不到交换时间。""")
cell("markdown", "## 1　建立预测器\nfixed 永远猜 0。all 统计所有历史。recent 只统计最近 21 次。")
cell("code", inline("genesis/model.py"))
cell("markdown", "## 2　生成相同的考题并定义计分方法\nearly 是第 201 至 240 步，second 是后 200 步，total 是全部 400 步。")
cell("code", inline("genesis/experiment.py").split('if __name__')[0])
cell("markdown", "## 3　运行六项检查\n看到 OK 再读结果。")
cell("code", inline("tests/test_genesis.py") + """
suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestGenesis)
result = unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful() and result.testsRun == 6""")
cell("markdown", "## 4　读取结果\n最后两列是 recent 减 all 的准确率差值（百分点）及近似 95% 区间。正数表示短记忆更好。")
cell("code", """data = list(rows())
summary = report(data)
print(summary)
expected = """ + repr(Path("results/summary.txt").read_text().strip()) + """
print("与 DAY 001 基准一致" if summary == expected else "与基准不同，请检查参数与运行顺序")""")
cell("markdown", """**怎么理解**　对比两行 early。规律反转后，长历史会让模型继续相信旧规律。规律没变时，少量观测更容易受随机波动影响。这里没有测量知识迁移，也没有实现 AGI。

**可选探索**　把第 2 部分的 WINDOW 从 21 改成 51，再从第 2 部分开始运行。此时提示与基准不同是正常的。记录两行 early 的变化，再把参数改回去。""")
nb = dict(nbformat=4, nbformat_minor=4, cells=cells,
          metadata={"kernelspec": dict(name="python3", display_name="Python 3", language="python")})
Path("Genesis_DAY001.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
